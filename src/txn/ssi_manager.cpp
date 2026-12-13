// =============================================================================
// txn/ssi_manager.cpp — Table-Sharded Serializable Snapshot Isolation Manager
// =============================================================================

#include "txn/ssi_manager.hpp"

#include <algorithm>
#include <chrono>
#include <tuple>
#include <utility>

#include "runtime/observability/blocking_wait_scope.hpp"
#include "runtime/observability/logging.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

constexpr const char* kSerializationFailureMsg =
    "could not serialize access due to read/write dependencies among "
    "transactions";

Status SerializationFailureError() {
  return Status::Error(SqlState::SERIALIZATION_FAILURE,
                       kSerializationFailureMsg);
}

// Rewrites the 4-byte big-endian table/storage prefix at bytes `[1..4]` of a
// `0x01`/`0x02` `KeyCodec` key to `logical_table_id` so SIRead predicates
// recorded on a pre-`TRUNCATE` `storage_id` match committed writes on a newer
// post-`TRUNCATE` `storage_id` for the same logical table.
std::string NormalizeKeyPrefixTableId(std::string_view key,
                                      uint32_t logical_table_id) {
  std::string out(key);
  if (out.size() >= 5) {
    const uint8_t prefix = static_cast<uint8_t>(out[0]);
    if (prefix == KeyCodec::kTablePrefix || prefix == KeyCodec::kIndexPrefix) {
      out[1] = static_cast<char>((logical_table_id >> 24) & 0xFFu);
      out[2] = static_cast<char>((logical_table_id >> 16) & 0xFFu);
      out[3] = static_cast<char>((logical_table_id >> 8) & 0xFFu);
      out[4] = static_cast<char>(logical_table_id & 0xFFu);
    }
  }
  return out;
}

std::string NormalizeRangeEndTableId(std::string_view end_key, uint32_t raw_id,
                                     uint32_t logical_table_id) {
  if (end_key.size() < 5) {
    return std::string(end_key);
  }
  const uint32_t end_raw_id = SsiManager::DecodeKeyTableId(end_key);
  if (end_raw_id == raw_id) {
    return NormalizeKeyPrefixTableId(end_key, logical_table_id);
  }
  if (end_raw_id == raw_id + 1u &&
      logical_table_id < std::numeric_limits<uint32_t>::max()) {
    return NormalizeKeyPrefixTableId(end_key, logical_table_id + 1u);
  }
  return std::string(end_key);
}

// Tests whether an escalated or exact `TableWriteSet` overlaps a non-empty
// `TablePredLocks` entry (`table_lock`, exact `point_keys`, or half-open
// `ranges`).
bool TablePredMatchesWriteSet(const auto& pred, const auto& ws) {
  if (!ws.table_write_lock && ws.keys.empty()) {
    return false;
  }

  const bool pred_non_empty =
      pred.table_lock || !pred.point_keys.empty() || !pred.ranges.empty();
  if (!pred_non_empty) {
    return false;
  }

  if (pred.table_lock || ws.table_write_lock) {
    return true;
  }

  // Exact point intersection: probe the smaller hash set in O(min(|P|, |W|)).
  if (!pred.point_keys.empty()) {
    if (ws.keys.size() <= pred.point_keys.size()) {
      for (const std::string& wk : ws.keys) {
        if (pred.point_keys.contains(wk)) {
          return true;
        }
      }
    } else {
      for (const std::string& pk : pred.point_keys) {
        if (ws.keys.contains(pk)) {
          return true;
        }
      }
    }
  }

  // Half-open range intersection.
  if (!pred.ranges.empty()) {
    for (const std::string& wk : ws.keys) {
      for (const auto& range : pred.ranges) {
        if (range.Contains(wk)) {
          return true;
        }
      }
    }
  }

  return false;
}

}  // namespace

SsiManager::SsiManager(size_t max_pred_locks_per_table,
                       size_t max_write_locks_per_table)
    : max_pred_locks_per_table_(max_pred_locks_per_table),
      max_write_locks_per_table_(max_write_locks_per_table),
      state_(std::make_shared<State>()) {}

uint32_t SsiManager::DecodeKeyTableId(std::string_view logical_key) noexcept {
  if (logical_key.size() < 5) {
    return 0;
  }

  const uint8_t prefix = static_cast<uint8_t>(logical_key[0]);
  if (prefix != KeyCodec::kTablePrefix && prefix != KeyCodec::kIndexPrefix) {
    return 0;
  }

  return (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[1])) << 24) |
         (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[2])) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(logical_key[3])) << 8) |
         static_cast<uint32_t>(static_cast<uint8_t>(logical_key[4]));
}

bool SsiManager::IsFullTablePrefixRange(uint32_t table_id,
                                        std::string_view start_key,
                                        std::string_view end_key) {
  if (table_id == 0) {
    return false;
  }
  const std::string table_prefix = KeyCodec::EncodeTablePrefix(table_id);
  if (start_key != table_prefix) {
    return false;
  }
  return end_key == KeyCodec::PrefixUpperBound(table_prefix);
}

SsiManager::SsiTxn* SsiManager::FindTxnLocked(State& state,
                                              uint64_t txn_id) noexcept {
  if (const auto it = state.active_txns.find(txn_id);
      it != state.active_txns.end()) {
    return it->second.get();
  }
  if (const auto it = state.committed_txns.find(txn_id);
      it != state.committed_txns.end()) {
    return it->second.get();
  }
  return nullptr;
}

const SsiManager::SsiTxn* SsiManager::FindTxnLocked(const State& state,
                                                    uint64_t txn_id) noexcept {
  if (const auto it = state.active_txns.find(txn_id);
      it != state.active_txns.end()) {
    return it->second.get();
  }
  if (const auto it = state.committed_txns.find(txn_id);
      it != state.committed_txns.end()) {
    return it->second.get();
  }
  return nullptr;
}

void SsiManager::TrackActiveReadTsLocked(State& state, uint64_t read_ts) {
  ++state.active_read_ts_counts[read_ts];
}

void SsiManager::UntrackActiveReadTsLocked(State& state, uint64_t read_ts) {
  if (const auto it = state.active_read_ts_counts.find(read_ts);
      it != state.active_read_ts_counts.end()) {
    if (--it->second == 0) {
      state.active_read_ts_counts.erase(it);
    }
  }
}

std::vector<std::unique_lock<std::mutex>> SsiManager::LockTableShards(
    State& state, std::vector<size_t> shard_indices) {
  std::sort(shard_indices.begin(), shard_indices.end());
  shard_indices.erase(std::unique(shard_indices.begin(), shard_indices.end()),
                      shard_indices.end());

  std::vector<std::unique_lock<std::mutex>> locks;
  locks.reserve(shard_indices.size());
  for (size_t idx : shard_indices) {
    locks.emplace_back(state.table_shards[idx].mu);
  }
  return locks;
}

ankerl::unordered_dense::map<uint32_t, SsiManager::TableWriteSet>
SsiManager::BuildWriteSets(
    const std::unordered_map<uint32_t, std::vector<std::string>>&
        written_keys_by_table,
    const std::unordered_set<uint32_t>& escalated_write_tables) const {
  ankerl::unordered_dense::map<uint32_t, TableWriteSet> result;
  result.reserve(written_keys_by_table.size() + escalated_write_tables.size());

  // Seed caller-escalated tables directly as table-wide write locks without
  // materializing per-key hash sets.
  for (uint32_t table_id : escalated_write_tables) {
    TableWriteSet ws;
    ws.table_write_lock = true;
    result.emplace(table_id, std::move(ws));
  }

  for (const auto& [table_id, keys] : written_keys_by_table) {
    if (keys.empty() || result.contains(table_id)) {
      continue;
    }

    TableWriteSet ws;
    if (keys.size() >= max_write_locks_per_table_) {
      // Escalate large per-table write sets to a single table-wide write flag
      // (strictly conservative — bounds memory to O(1) per table during long
      // `SERIALIZABLE` OLAP scans while never missing a real anomaly).
      ws.table_write_lock = true;
    } else {
      ws.keys.reserve(keys.size());
      for (const std::string& k : keys) {
        ws.keys.insert(k);
        if (ws.keys.size() >= max_write_locks_per_table_) {
          ws.table_write_lock = true;
          ws.keys.clear();
          break;
        }
      }
    }
    result.emplace(table_id, std::move(ws));
  }

  return result;
}

bool SsiManager::HasPredicateOverlapShardedLocked(
    const State& state, uint64_t reader_id,
    const ankerl::unordered_dense::map<uint32_t, TableWriteSet>&
        written_by_table,
    const TableIdSet& dropped_table_ids) {
  for (const auto& [table_id, ws] : written_by_table) {
    const TableSsiShard& shard = state.table_shards[TableShardIndex(table_id)];
    const auto t_it = shard.readers_by_table.find(table_id);
    if (t_it == shard.readers_by_table.end()) {
      continue;
    }
    const auto r_it = t_it->second.find(reader_id);
    if (r_it != t_it->second.end() &&
        TablePredMatchesWriteSet(r_it->second, ws)) {
      return true;
    }
  }

  for (uint32_t dropped_tid : dropped_table_ids) {
    if (dropped_tid == 0) {
      continue;
    }
    const TableSsiShard& shard =
        state.table_shards[TableShardIndex(dropped_tid)];
    const auto t_it = shard.readers_by_table.find(dropped_tid);
    if (t_it == shard.readers_by_table.end()) {
      continue;
    }
    const auto r_it = t_it->second.find(reader_id);
    if (r_it != t_it->second.end()) {
      const TablePredLocks& pred = r_it->second;
      if (pred.table_lock || !pred.point_keys.empty() || !pred.ranges.empty()) {
        return true;
      }
    }
  }

  return false;
}

void SsiManager::ClearPendingFieldsLocked(State& state, SsiTxn& txn) noexcept {
  if (txn.committing) {
    state.committing_txn_ids.erase(txn.txn_id);
  }
  txn.committing = false;
  txn.pending_commit_ts = 0;
  txn.pending_written_by_table.clear();
  txn.pending_dropped_table_ids.clear();
  txn.pending_new_in_conflicts.clear();
  txn.pending_txns_to_doom.clear();
  txn.pending_min_committed_out_ts = std::numeric_limits<uint64_t>::max();
}

bool SsiManager::HasPendingEdgeToCommittingPeerLocked(
    const State& state, const SsiTxn& reader, const SsiTxn& committing_writer) {
  if (std::find(committing_writer.pending_new_in_conflicts.begin(),
                committing_writer.pending_new_in_conflicts.end(),
                reader.txn_id) !=
      committing_writer.pending_new_in_conflicts.end()) {
    return true;
  }

  return !reader.safe_snapshot_exempt && !reader.ro_safe &&
         reader.read_ts < committing_writer.pending_commit_ts &&
         HasPredicateOverlapShardedLocked(
             state, reader.txn_id, committing_writer.pending_written_by_table,
             committing_writer.pending_dropped_table_ids);
}

uint64_t SsiManager::EffectiveMinOutTsLocked(const State& state,
                                             const SsiTxn& target) {
  uint64_t eff_out = std::min(target.min_committed_out_ts,
                              target.pending_min_committed_out_ts);

  // Only inspect in-flight `committing_txn_ids` (typically 0..64 entries),
  // NEVER scanning all active or retained committed transactions.
  for (uint64_t q_id : state.committing_txn_ids) {
    if (q_id == target.txn_id) {
      continue;
    }
    const auto q_it = state.active_txns.find(q_id);
    if (q_it == state.active_txns.end() || !q_it->second->committing) {
      continue;
    }
    const SsiTxn& q = *q_it->second;
    if (HasPendingEdgeToCommittingPeerLocked(state, target, q)) {
      eff_out = std::min(eff_out, q.pending_commit_ts);
    }
  }

  return eff_out;
}

void SsiManager::ReleasePredLocksForTxnLocked(State& state, SsiTxn& txn) {
  std::vector<uint32_t> read_tables;
  std::vector<size_t> shard_indices;
  {
    std::lock_guard<std::mutex> tl_lock(txn.touched_tables_mu);
    if (txn.touched_read_tables.empty()) {
      return;
    }
    read_tables.reserve(txn.touched_read_tables.size());
    shard_indices.reserve(txn.touched_read_tables.size());
    for (uint32_t tid : txn.touched_read_tables) {
      read_tables.push_back(tid);
      shard_indices.push_back(TableShardIndex(tid));
    }
    txn.touched_read_tables.clear();
  }

  auto shard_locks = LockTableShards(state, std::move(shard_indices));
  for (uint32_t tid : read_tables) {
    TableSsiShard& shard = state.table_shards[TableShardIndex(tid)];
    if (const auto t_it = shard.readers_by_table.find(tid);
        t_it != shard.readers_by_table.end()) {
      t_it->second.erase(txn.txn_id);
      if (t_it->second.empty()) {
        shard.readers_by_table.erase(t_it);
      }
    }
  }
}

void SsiManager::PromoteReadOnlySafeLocked(State& state, SsiTxn& r) {
  if (r.ro_safe) {
    return;
  }

  r.ro_safe = true;
  ro_safe_promotions_.fetch_add(1, std::memory_order_relaxed);

  // Immediately drop all `SIRead` predicate locks across touched table shards
  // so subsequent OLTP commits never probe this long-running reader.
  ReleasePredLocksForTxnLocked(state, r);

  // Clean any harmless `out_conflicts` recorded prior to promotion so no
  // residual graph edges remain pointing at `r`.
  for (uint64_t out_id : r.out_conflicts) {
    if (SsiTxn* peer = FindTxnLocked(state, out_id)) {
      peer->in_conflicts.erase(r.txn_id);
    }
  }
  r.out_conflicts.clear();
  r.min_committed_out_ts = std::numeric_limits<uint64_t>::max();

  // Unpin `r.read_ts` from `active_read_ts_counts` so an `RO_SAFE` OLAP query
  // no longer pins `committed_txns` memory (caller runs
  // `CleanupCommittedLocked` once the enclosing operation completes).
  if (r.pinned_in_active_read_ts) {
    UntrackActiveReadTsLocked(state, r.read_ts);
    r.pinned_in_active_read_ts = false;
  }
}

void SsiManager::DetachFromPossibleUnsafeRwLocked(State& state, SsiTxn& r) {
  if (r.possible_unsafe_rw_txns.empty()) {
    return;
  }
  for (uint64_t w_id : r.possible_unsafe_rw_txns) {
    if (const auto w_it = state.active_txns.find(w_id);
        w_it != state.active_txns.end()) {
      w_it->second->ro_dependents.erase(r.txn_id);
    }
  }
  r.possible_unsafe_rw_txns.clear();
}

void SsiManager::InitializeReadOnlySafetyLocked(State& state, SsiTxn& r) {
  r.ro_safe = false;
  r.ro_safe_eligible = true;
  r.has_unsafe_committed_rw = false;

  // Check whether any already-committed RW transaction `C` overlapping `r`'s
  // snapshot (`C.commit_ts > r.read_ts`) already carries an `out_conflict` to
  // a transaction committed `<= r.read_ts` (`C.min_committed_out_ts <=
  // r.read_ts`). If so, `r` can still hit a Fekete read-only anomaly against
  // `C` and can never be promoted to `RO_SAFE`.
  for (const auto& [c_id, c_ptr] : state.committed_txns) {
    (void)c_id;
    const SsiTxn& c = *c_ptr;
    if (!IsReadOnly(c) && c.commit_ts > r.read_ts &&
        c.min_committed_out_ts != std::numeric_limits<uint64_t>::max() &&
        c.min_committed_out_ts <= r.read_ts) {
      r.has_unsafe_committed_rw = true;
      return;
    }
  }

  // Track every currently active RW transaction (including any RW txn currently
  // in `committing_txn_ids`, which remains in `active_txns` until
  // `FinalizeCommitLocked`). Any RW transaction starting AFTER `r` samples a
  // monotonic `read_ts >= r.read_ts`, so it already sees every commit `<=
  // r.read_ts` and can never form an `out_conflict` to a transaction committed
  // `<= r.read_ts`.
  for (const auto& [w_id, w_ptr] : state.active_txns) {
    if (w_id == r.txn_id) {
      continue;
    }
    SsiTxn& w = *w_ptr;
    if (!w.declared_read_only && !w.safe_snapshot_exempt) {
      r.possible_unsafe_rw_txns.insert(w_id);
      w.ro_dependents.insert(r.txn_id);
    }
  }

  if (r.possible_unsafe_rw_txns.empty()) {
    PromoteReadOnlySafeLocked(state, r);
  }
}

bool SsiManager::NotifyRoDependentsHarmlessLocked(
    State& state, uint64_t w_id, std::vector<uint64_t> dependents) {
  bool promoted_any = false;
  for (uint64_t r_id : dependents) {
    const auto r_it = state.active_txns.find(r_id);
    if (r_it == state.active_txns.end()) {
      continue;
    }
    SsiTxn& r = *r_it->second;
    r.possible_unsafe_rw_txns.erase(w_id);
    if (r.ro_safe_eligible && !r.ro_safe && !r.has_unsafe_committed_rw &&
        r.possible_unsafe_rw_txns.empty()) {
      PromoteReadOnlySafeLocked(state, r);
      promoted_any = true;
    }
  }
  return promoted_any;
}

void SsiManager::RegisterTxnLocked(State& state, uint64_t txn_id,
                                   uint32_t session_pid, uint64_t read_ts,
                                   bool declared_read_only, bool deferrable) {
  if (state.active_txns.contains(txn_id)) {
    EraseTxnAndCleanEdgesLocked(state, txn_id);
  }

  auto txn = std::make_unique<SsiTxn>();
  txn->txn_id = txn_id;
  txn->session_pid = session_pid;
  txn->read_ts = read_ts;
  txn->declared_read_only = declared_read_only;
  txn->deferrable = deferrable;
  txn->pinned_in_active_read_ts = true;
  txn->state = SsiTxn::State::ACTIVE;

  SsiTxn* raw_txn = txn.get();
  state.active_txns.emplace(txn_id, std::move(txn));
  TrackActiveReadTsLocked(state, read_ts);

  if (declared_read_only) {
    InitializeReadOnlySafetyLocked(state, *raw_txn);
  }
}

void SsiManager::EraseTxnAndCleanEdgesLocked(State& state, uint64_t txn_id) {
  std::unique_ptr<SsiTxn> owned;
  std::vector<uint64_t> ro_dependents_to_notify;
  if (const auto a_it = state.active_txns.find(txn_id);
      a_it != state.active_txns.end()) {
    owned = std::move(a_it->second);
    state.active_txns.erase(a_it);
    if (owned->pinned_in_active_read_ts) {
      UntrackActiveReadTsLocked(state, owned->read_ts);
      owned->pinned_in_active_read_ts = false;
    }
    DetachFromPossibleUnsafeRwLocked(state, *owned);
    if (!owned->ro_dependents.empty()) {
      ro_dependents_to_notify.assign(owned->ro_dependents.begin(),
                                     owned->ro_dependents.end());
      owned->ro_dependents.clear();
    }
    ClearPendingFieldsLocked(state, *owned);
  } else if (const auto c_it = state.committed_txns.find(txn_id);
             c_it != state.committed_txns.end()) {
    owned = std::move(c_it->second);
    state.committed_txns.erase(c_it);
  } else {
    return;
  }

  for (uint64_t out_id : owned->out_conflicts) {
    if (SsiTxn* peer = FindTxnLocked(state, out_id)) {
      peer->in_conflicts.erase(txn_id);
    }
  }

  for (uint64_t in_id : owned->in_conflicts) {
    if (SsiTxn* peer = FindTxnLocked(state, in_id)) {
      peer->out_conflicts.erase(txn_id);
    }
  }

  // Remove this transaction's predicate/writer entries ONLY from the exact
  // `TableSsiShard`s it touched, locking shards in ascending deduplicated
  // order.
  std::vector<size_t> shard_indices;
  {
    std::lock_guard<std::mutex> tl_lock(owned->touched_tables_mu);
    shard_indices.reserve(owned->touched_read_tables.size() +
                          owned->touched_write_tables.size() +
                          owned->dropped_table_ids.size());
    for (uint32_t tid : owned->touched_read_tables) {
      shard_indices.push_back(TableShardIndex(tid));
    }
  }
  for (uint32_t tid : owned->touched_write_tables) {
    shard_indices.push_back(TableShardIndex(tid));
  }
  for (uint32_t tid : owned->dropped_table_ids) {
    if (tid != 0) {
      shard_indices.push_back(TableShardIndex(tid));
    }
  }

  if (!shard_indices.empty()) {
    auto shard_locks = LockTableShards(state, std::move(shard_indices));
    {
      std::lock_guard<std::mutex> tl_lock(owned->touched_tables_mu);
      for (uint32_t tid : owned->touched_read_tables) {
        TableSsiShard& shard = state.table_shards[TableShardIndex(tid)];
        if (const auto t_it = shard.readers_by_table.find(tid);
            t_it != shard.readers_by_table.end()) {
          t_it->second.erase(txn_id);
          if (t_it->second.empty()) {
            shard.readers_by_table.erase(t_it);
          }
        }
      }
    }

    for (uint32_t tid : owned->touched_write_tables) {
      TableSsiShard& shard = state.table_shards[TableShardIndex(tid)];
      if (const auto w_it = shard.writers_by_table.find(tid);
          w_it != shard.writers_by_table.end()) {
        auto& writers = w_it->second;
        for (const CommittedTableWrite& w : writers) {
          if (w.txn_id != txn_id) {
            continue;
          }
          if (w.writes.table_write_lock) {
            if (const auto tlw_it = shard.table_lock_writers_by_table.find(tid);
                tlw_it != shard.table_lock_writers_by_table.end()) {
              std::erase_if(tlw_it->second, [&](const CommittedKeyWriter& cw) {
                return cw.txn_id == txn_id;
              });
              if (tlw_it->second.empty()) {
                shard.table_lock_writers_by_table.erase(tlw_it);
              }
            }
          } else if (const auto km_it = shard.writers_by_key_by_table.find(tid);
                     km_it != shard.writers_by_key_by_table.end()) {
            for (const std::string& k : w.writes.keys) {
              if (const auto kv_it = km_it->second.find(k);
                  kv_it != km_it->second.end()) {
                std::erase_if(kv_it->second, [&](const CommittedKeyWriter& cw) {
                  return cw.txn_id == txn_id;
                });
                if (kv_it->second.empty()) {
                  km_it->second.erase(kv_it);
                }
              }
            }
            if (km_it->second.empty()) {
              shard.writers_by_key_by_table.erase(km_it);
            }
          }
        }

        std::erase_if(writers, [&](const CommittedTableWrite& w) {
          return w.txn_id == txn_id;
        });
        if (writers.empty()) {
          shard.writers_by_table.erase(w_it);
        }
      }
    }

    for (uint32_t tid : owned->dropped_table_ids) {
      if (tid == 0) {
        continue;
      }
      TableSsiShard& shard = state.table_shards[TableShardIndex(tid)];
      if (const auto d_it = shard.dropped_by_table.find(tid);
          d_it != shard.dropped_by_table.end()) {
        std::erase_if(d_it->second, [&](const DroppedTableWrite& d) {
          return d.txn_id == txn_id;
        });
        if (d_it->second.empty()) {
          shard.dropped_by_table.erase(d_it);
        }
      }
    }
  }

  // Notify any active `READ ONLY` transactions waiting on this aborted/erased
  // RW transaction AFTER releasing all `TableSsiShard` locks so promotion can
  // cleanly acquire the dependent's shards inside `ReleasePredLocksForTxnLocked`.
  if (!ro_dependents_to_notify.empty()) {
    NotifyRoDependentsHarmlessLocked(state, txn_id,
                                     std::move(ro_dependents_to_notify));
  }
}

void SsiManager::CleanupCommittedLocked(State& state) {
  if (state.cleanup_min_heap.empty()) {
    return;
  }

  // Compute the scoped pruning floor across BOTH active SSI transactions and
  // any sleeping `READ ONLY DEFERRABLE` safe-snapshot waiters, allowing older
  // unpinned committed transactions to be reclaimed continuously even while a
  // deferrable reader blocks.
  uint64_t prune_floor =
      state.active_read_ts_counts.empty()
          ? std::numeric_limits<uint64_t>::max()
          : state.active_read_ts_counts.begin()->first;
  if (!state.deferrable_waiter_read_ts_counts.empty()) {
    prune_floor = std::min(
        prune_floor, state.deferrable_waiter_read_ts_counts.begin()->first);
  }

  // Pop and prune strictly obsolete unpinned committed records in O(K log N).
  // Any committed transaction explicitly pinned in a sleeping waiter's
  // `wait_set` (`deferrable_wait_pinned_txns`) is re-queued onto the heap so
  // pipelined commits with `commit_ts <= candidate_s` remain visible to
  // `AcquireSafeSnapshot()` until the waiter wakes and unpins them.
  std::vector<CleanupHeapEntry> deferred_pinned;
  while (!state.cleanup_min_heap.empty()) {
    const CleanupHeapEntry top = state.cleanup_min_heap.top();
    if (prune_floor != std::numeric_limits<uint64_t>::max() &&
        top.finished_ts > prune_floor) {
      break;
    }
    state.cleanup_min_heap.pop();
    if (state.deferrable_wait_pinned_txns.contains(top.txn_id)) {
      if (state.committed_txns.contains(top.txn_id)) {
        deferred_pinned.push_back(top);
      }
      continue;
    }
    EraseTxnAndCleanEdgesLocked(state, top.txn_id);
  }

  for (const CleanupHeapEntry& entry : deferred_pinned) {
    state.cleanup_min_heap.push(entry);
  }
}

void SsiManager::RegisterTxn(uint64_t txn_id, uint32_t session_pid,
                             uint64_t read_ts, bool declared_read_only,
                             bool deferrable) {
  std::unique_lock<std::shared_mutex> lk(state_->graph_mu);
  RegisterTxnLocked(*state_, txn_id, session_pid, read_ts, declared_read_only,
                    deferrable);
}

void SsiManager::RegisterTxnWithSnapshot(
    uint64_t txn_id, uint32_t session_pid, bool declared_read_only,
    bool deferrable, const std::function<uint64_t()>& sample_read_ts_fn) {
  // Hold `unique_lock(graph_mu)` while invoking `sample_read_ts_fn`
  // (`SsiManager::graph_mu -> ActiveTxnRegistry::Shard::mu`) so `Begin` and
  // `FinalizeCommit` serialize cleanly against `visible_ts_` publication.
  std::unique_lock<std::shared_mutex> lk(state_->graph_mu);
  const uint64_t read_ts = sample_read_ts_fn ? sample_read_ts_fn() : 0;
  RegisterTxnLocked(*state_, txn_id, session_pid, read_ts, declared_read_only,
                    deferrable);
}

void SsiManager::UpdateTxnModes(
    uint64_t txn_id, bool declared_read_only, bool deferrable,
    const std::function<uint64_t()>* refresh_read_ts_fn) {
  bool should_notify = false;
  {
    std::unique_lock<std::shared_mutex> lk(state_->graph_mu);
    const auto it = state_->active_txns.find(txn_id);
    if (it == state_->active_txns.end()) {
      return;
    }

    SsiTxn& txn = *it->second;
    const bool was_ro = txn.declared_read_only;
    const bool was_rw = !was_ro;
    const uint64_t old_read_ts = txn.read_ts;

    txn.declared_read_only = declared_read_only;
    txn.deferrable = deferrable;

    const bool has_refresh =
        (refresh_read_ts_fn != nullptr && *refresh_read_ts_fn);
    bool should_cleanup = false;

    if (has_refresh) {
      const uint64_t new_read_ts = (*refresh_read_ts_fn)();
      if (new_read_ts != old_read_ts) {
        if (txn.pinned_in_active_read_ts && !txn.safe_snapshot_exempt) {
          UntrackActiveReadTsLocked(*state_, old_read_ts);
          TrackActiveReadTsLocked(*state_, new_read_ts);
        }
        txn.read_ts = new_read_ts;
        should_cleanup = true;
      }
    }

    if (!declared_read_only) {
      // `READ_ONLY -> READ_WRITE` (or `READ_WRITE -> READ_WRITE`): revoke any
      // `RO_SAFE` state, detach from tracked RW peers, and re-pin `read_ts` in
      // `active_read_ts_counts` if previously unpinned upon `RO_SAFE`.
      if (was_ro) {
        DetachFromPossibleUnsafeRwLocked(*state_, txn);
        txn.ro_safe = false;
        txn.ro_safe_eligible = false;
        txn.has_unsafe_committed_rw = false;
        if (!txn.pinned_in_active_read_ts && !txn.safe_snapshot_exempt) {
          TrackActiveReadTsLocked(*state_, txn.read_ts);
          txn.pinned_in_active_read_ts = true;
        }
      }
    } else if (was_rw) {
      // `READ_WRITE -> READ_ONLY`: this transaction can no longer write, so
      // notify any active RO dependents as harmless. Only evaluate `RO_SAFE`
      // eligibility when the snapshot was refreshed to the latest `VisibleTs()`
      // (`has_refresh`); keeping an older unrefreshed snapshot must NEVER
      // falsely promote to `RO_SAFE`.
      if (!txn.ro_dependents.empty()) {
        std::vector<uint64_t> deps(txn.ro_dependents.begin(),
                                   txn.ro_dependents.end());
        txn.ro_dependents.clear();
        if (NotifyRoDependentsHarmlessLocked(*state_, txn_id,
                                             std::move(deps))) {
          should_cleanup = true;
        }
      }

      if (has_refresh && !txn.safe_snapshot_exempt) {
        InitializeReadOnlySafetyLocked(*state_, txn);
        if (txn.ro_safe) {
          should_cleanup = true;
        }
      } else {
        txn.ro_safe = false;
        txn.ro_safe_eligible = false;
        txn.has_unsafe_committed_rw = false;
      }
    } else if (has_refresh && txn.read_ts != old_read_ts &&
               !txn.safe_snapshot_exempt) {
      // `READ_ONLY -> READ_ONLY` with refreshed snapshot: re-evaluate `RO_SAFE`
      // against the new snapshot timestamp.
      DetachFromPossibleUnsafeRwLocked(*state_, txn);
      if (txn.ro_safe) {
        txn.ro_safe = false;
        if (!txn.pinned_in_active_read_ts) {
          TrackActiveReadTsLocked(*state_, txn.read_ts);
          txn.pinned_in_active_read_ts = true;
        }
      }
      InitializeReadOnlySafetyLocked(*state_, txn);
      if (txn.ro_safe) {
        should_cleanup = true;
      }
    }

    if (should_cleanup) {
      CleanupCommittedLocked(*state_);
    }

    should_notify = was_rw && declared_read_only;
  }

  if (should_notify) {
    state_->cv.notify_all();
  }
}

Status SsiManager::RecordReadMatchesAndCheckPatternB(
    uint64_t reader_id, std::vector<uint64_t> matched_writers) {
  std::sort(matched_writers.begin(), matched_writers.end());
  matched_writers.erase(
      std::unique(matched_writers.begin(), matched_writers.end()),
      matched_writers.end());

  std::unique_lock<std::shared_mutex> g_write(state_->graph_mu);
  const auto r_it = state_->active_txns.find(reader_id);
  if (r_it == state_->active_txns.end() || r_it->second->safe_snapshot_exempt ||
      r_it->second->ro_safe) {
    return Status::Ok();
  }

  SsiTxn& reader = *r_it->second;
  const uint64_t reader_read_ts = reader.read_ts;
  // Re-check `doomed` under `unique_lock(graph_mu)` in case a concurrent
  // `FinalizeCommit` doomed `reader` during the shared -> unique transition.
  if (reader.doomed) {
    g_write.unlock();
    RSQL_LOG(TXN, DEBUG, "ssi_serialization_abort", KV("txn_id", reader_id),
             KV("pattern", "doomed"), KV("peer_txn_id", 0u),
             KV("read_ts", reader_read_ts));
    return SerializationFailureError();
  }

  for (uint64_t tw_id : matched_writers) {
    if (tw_id == reader_id) {
      continue;
    }
    const auto tw_it = state_->committed_txns.find(tw_id);
    if (tw_it == state_->committed_txns.end()) {
      continue;
    }
    SsiTxn& tw = *tw_it->second;
    if (IsReadOnly(tw) || tw.commit_ts <= reader.read_ts) {
      continue;
    }

    reader.out_conflicts.insert(tw_id);
    reader.min_committed_out_ts =
        std::min(reader.min_committed_out_ts, tw.commit_ts);
    tw.in_conflicts.insert(reader_id);

    // Immediate Pattern B check (`reader --rw--> Tw --rw--> T3` where both
    // `Tw` and `T3` are committed).
    if (tw.min_committed_out_ts != std::numeric_limits<uint64_t>::max()) {
      if (!(IsReadOnly(reader) && reader.read_ts < tw.min_committed_out_ts)) {
        reader.doomed = true;
        g_write.unlock();
        RSQL_LOG(TXN, DEBUG, "ssi_serialization_abort", KV("txn_id", reader_id),
                 KV("pattern", "pattern_b"), KV("peer_txn_id", tw_id),
                 KV("read_ts", reader_read_ts));
        return SerializationFailureError();
      }
    }
  }

  return Status::Ok();
}

Status SsiManager::OnReadPoint(uint64_t txn_id, std::string_view logical_key,
                               uint32_t logical_table_id) {
  const uint32_t raw_id = DecodeKeyTableId(logical_key);
  const uint32_t table_id = (logical_table_id != 0) ? logical_table_id : raw_id;
  std::string normalized_key_buf;
  std::string_view eff_key = logical_key;
  if (raw_id != 0 && table_id != raw_id) {
    normalized_key_buf = NormalizeKeyPrefixTableId(logical_key, table_id);
    eff_key = normalized_key_buf;
  }

  std::vector<uint64_t> matched_writers;
  bool pred_escalated = false;
  {
    std::shared_lock<std::shared_mutex> g_read(state_->graph_mu);
    const auto it = state_->active_txns.find(txn_id);
    if (it == state_->active_txns.end() || it->second->safe_snapshot_exempt ||
        it->second->ro_safe) {
      return Status::Ok();
    }

    SsiTxn& reader = *it->second;
    const uint64_t reader_read_ts = reader.read_ts;
    if (reader.doomed) {
      g_read.unlock();
      RSQL_LOG(TXN, DEBUG, "ssi_serialization_abort", KV("txn_id", txn_id),
               KV("pattern", "doomed"), KV("peer_txn_id", 0u),
               KV("read_ts", reader_read_ts));
      return SerializationFailureError();
    }

    TableSsiShard& shard = state_->table_shards[TableShardIndex(table_id)];

    std::lock_guard<std::mutex> shard_lock(shard.mu);
    auto& table_readers = shard.readers_by_table[table_id];
    const auto [r_it, inserted] = table_readers.try_emplace(txn_id);
    if (inserted) {
      std::lock_guard<std::mutex> tl_lock(reader.touched_tables_mu);
      reader.touched_read_tables.insert(table_id);
    }

    TablePredLocks& tl = r_it->second;
    if (!tl.table_lock) {
      tl.point_keys.emplace(eff_key);
      if (tl.point_keys.size() + tl.ranges.size() >=
          max_pred_locks_per_table_) {
        tl.table_lock = true;
        tl.point_keys.clear();
        tl.ranges.clear();
        pred_escalated = true;
      }
    }

    if (table_id != 0) {
      if (const auto d_it = shard.dropped_by_table.find(table_id);
          d_it != shard.dropped_by_table.end()) {
        for (const DroppedTableWrite& d : d_it->second) {
          if (d.txn_id != txn_id && d.commit_ts > reader_read_ts) {
            matched_writers.push_back(d.txn_id);
          }
        }
      }
    }

    if (tl.table_lock) {
      // Already-escalated (or freshly escalated) table-locked reader matches
      // every committed writer on `table_id` with `commit_ts > reader_read_ts`.
      if (const auto w_it = shard.writers_by_table.find(table_id);
          w_it != shard.writers_by_table.end()) {
        for (const CommittedTableWrite& tw : w_it->second) {
          if (tw.txn_id != txn_id && tw.commit_ts > reader_read_ts) {
            matched_writers.push_back(tw.txn_id);
          }
        }
      }
    } else {
      // O(1) point-read fast path: check escalated bulk writers on `table_id`
      // plus the exact per-key committed-writer secondary index.
      if (const auto tlw_it = shard.table_lock_writers_by_table.find(table_id);
          tlw_it != shard.table_lock_writers_by_table.end()) {
        for (const CommittedKeyWriter& cw : tlw_it->second) {
          if (cw.txn_id != txn_id && cw.commit_ts > reader_read_ts) {
            matched_writers.push_back(cw.txn_id);
          }
        }
      }

      if (const auto km_it = shard.writers_by_key_by_table.find(table_id);
          km_it != shard.writers_by_key_by_table.end()) {
        if (const auto kv_it = km_it->second.find(eff_key);
            kv_it != km_it->second.end()) {
          for (const CommittedKeyWriter& cw : kv_it->second) {
            if (cw.txn_id != txn_id && cw.commit_ts > reader_read_ts) {
              matched_writers.push_back(cw.txn_id);
            }
          }
        }
      }
    }
  }

  if (pred_escalated) {
    RSQL_LOG_EVERY_N_MS(TXN, WARN, 5000, "ssi_lock_escalated",
                        KV("kind", "predicate"), KV("txn_id", txn_id),
                        KV("table_id", table_id),
                        KV("limit", max_pred_locks_per_table_));
  }

  if (matched_writers.empty()) {
    return Status::Ok();
  }
  return RecordReadMatchesAndCheckPatternB(txn_id, std::move(matched_writers));
}

Status SsiManager::OnReadPoints(
    uint64_t txn_id, std::span<const std::string_view> logical_keys,
    std::span<const uint32_t> logical_table_ids) {
  if (logical_keys.empty()) {
    return Status::Ok();
  }
  if (logical_keys.size() == 1) {
    const uint32_t ltid =
        logical_table_ids.empty() ? 0u : logical_table_ids[0];
    return OnReadPoint(txn_id, logical_keys[0], ltid);
  }

  // Group incoming keys by logical `table_id` outside all locks and collect
  // their shard indices so we lock distinct `TableSsiShard`s in sorted
  // deduplicated ascending order (preventing self-deadlock when two tables
  // hash to the same shard `t1 & 63 == t2 & 63`).
  std::deque<std::string> normalized_key_storage;
  ankerl::unordered_dense::map<uint32_t, std::vector<std::string_view>>
      keys_by_table;
  std::vector<size_t> shard_indices;
  shard_indices.reserve(logical_keys.size());
  for (size_t i = 0; i < logical_keys.size(); ++i) {
    const std::string_view k = logical_keys[i];
    const uint32_t raw_id = DecodeKeyTableId(k);
    const uint32_t tid =
        (i < logical_table_ids.size() && logical_table_ids[i] != 0)
            ? logical_table_ids[i]
            : raw_id;
    std::string_view eff_k = k;
    if (raw_id != 0 && tid != raw_id) {
      normalized_key_storage.push_back(NormalizeKeyPrefixTableId(k, tid));
      eff_k = normalized_key_storage.back();
    }
    keys_by_table[tid].push_back(eff_k);
    shard_indices.push_back(TableShardIndex(tid));
  }

  std::vector<uint64_t> matched_writers;
  std::vector<uint32_t> escalated_tables;
  {
    std::shared_lock<std::shared_mutex> g_read(state_->graph_mu);
    const auto it = state_->active_txns.find(txn_id);
    if (it == state_->active_txns.end() || it->second->safe_snapshot_exempt ||
        it->second->ro_safe) {
      return Status::Ok();
    }

    SsiTxn& reader = *it->second;
    const uint64_t reader_read_ts = reader.read_ts;
    if (reader.doomed) {
      g_read.unlock();
      RSQL_LOG(TXN, DEBUG, "ssi_serialization_abort", KV("txn_id", txn_id),
               KV("pattern", "doomed"), KV("peer_txn_id", 0u),
               KV("read_ts", reader_read_ts));
      return SerializationFailureError();
    }

    auto shard_locks = LockTableShards(*state_, std::move(shard_indices));

    for (const auto& [table_id, keys] : keys_by_table) {
      TableSsiShard& shard = state_->table_shards[TableShardIndex(table_id)];
      auto& table_readers = shard.readers_by_table[table_id];
      const auto [r_it, inserted] = table_readers.try_emplace(txn_id);
      if (inserted) {
        std::lock_guard<std::mutex> tl_lock(reader.touched_tables_mu);
        reader.touched_read_tables.insert(table_id);
      }

      TablePredLocks& tl = r_it->second;
      if (!tl.table_lock) {
        for (std::string_view k : keys) {
          tl.point_keys.emplace(k);
          if (tl.point_keys.size() + tl.ranges.size() >=
              max_pred_locks_per_table_) {
            tl.table_lock = true;
            tl.point_keys.clear();
            tl.ranges.clear();
            escalated_tables.push_back(table_id);
            break;
          }
        }
      }

      if (table_id != 0) {
        if (const auto d_it = shard.dropped_by_table.find(table_id);
            d_it != shard.dropped_by_table.end()) {
          for (const DroppedTableWrite& d : d_it->second) {
            if (d.txn_id != txn_id && d.commit_ts > reader_read_ts) {
              matched_writers.push_back(d.txn_id);
            }
          }
        }
      }

      if (tl.table_lock) {
        if (const auto w_it = shard.writers_by_table.find(table_id);
            w_it != shard.writers_by_table.end()) {
          for (const CommittedTableWrite& tw : w_it->second) {
            if (tw.txn_id != txn_id && tw.commit_ts > reader_read_ts) {
              matched_writers.push_back(tw.txn_id);
            }
          }
        }
      } else {
        if (const auto tlw_it =
                shard.table_lock_writers_by_table.find(table_id);
            tlw_it != shard.table_lock_writers_by_table.end()) {
          for (const CommittedKeyWriter& cw : tlw_it->second) {
            if (cw.txn_id != txn_id && cw.commit_ts > reader_read_ts) {
              matched_writers.push_back(cw.txn_id);
            }
          }
        }

        if (const auto km_it = shard.writers_by_key_by_table.find(table_id);
            km_it != shard.writers_by_key_by_table.end()) {
          for (std::string_view k : keys) {
            if (const auto kv_it = km_it->second.find(k);
                kv_it != km_it->second.end()) {
              for (const CommittedKeyWriter& cw : kv_it->second) {
                if (cw.txn_id != txn_id && cw.commit_ts > reader_read_ts) {
                  matched_writers.push_back(cw.txn_id);
                }
              }
            }
          }
        }
      }
    }
  }

  if (!escalated_tables.empty()) {
    for (uint32_t escalated_tid : escalated_tables) {
      RSQL_LOG_EVERY_N_MS(TXN, WARN, 5000, "ssi_lock_escalated",
                          KV("kind", "predicate"), KV("txn_id", txn_id),
                          KV("table_id", escalated_tid),
                          KV("limit", max_pred_locks_per_table_));
    }
  }

  if (matched_writers.empty()) {
    return Status::Ok();
  }
  return RecordReadMatchesAndCheckPatternB(txn_id, std::move(matched_writers));
}

Status SsiManager::OnReadRange(uint64_t txn_id, std::string_view start_key,
                               std::string_view end_key,
                               uint32_t logical_table_id) {
  if (!end_key.empty() && start_key >= end_key) {
    return Status::Ok();
  }

  const uint32_t raw_id = DecodeKeyTableId(start_key);
  const uint32_t table_id = (logical_table_id != 0) ? logical_table_id : raw_id;
  std::string norm_start_buf;
  std::string norm_end_buf;
  std::string_view eff_start = start_key;
  std::string_view eff_end = end_key;
  if (raw_id != 0 && table_id != raw_id) {
    norm_start_buf = NormalizeKeyPrefixTableId(start_key, table_id);
    eff_start = norm_start_buf;
    if (!end_key.empty()) {
      norm_end_buf = NormalizeRangeEndTableId(end_key, raw_id, table_id);
      eff_end = norm_end_buf;
    }
  }

  std::vector<uint64_t> matched_writers;
  bool range_pred_escalated = false;
  {
    std::shared_lock<std::shared_mutex> g_read(state_->graph_mu);
    const auto it = state_->active_txns.find(txn_id);
    if (it == state_->active_txns.end() || it->second->safe_snapshot_exempt ||
        it->second->ro_safe) {
      return Status::Ok();
    }

    SsiTxn& reader = *it->second;
    const uint64_t reader_read_ts = reader.read_ts;
    if (reader.doomed) {
      g_read.unlock();
      RSQL_LOG(TXN, DEBUG, "ssi_serialization_abort", KV("txn_id", txn_id),
               KV("pattern", "doomed"), KV("peer_txn_id", 0u),
               KV("read_ts", reader_read_ts));
      return SerializationFailureError();
    }

    TableSsiShard& shard = state_->table_shards[TableShardIndex(table_id)];

    std::lock_guard<std::mutex> shard_lock(shard.mu);
    auto& table_readers = shard.readers_by_table[table_id];
    const auto [r_it, inserted] = table_readers.try_emplace(txn_id);
    if (inserted) {
      std::lock_guard<std::mutex> tl_lock(reader.touched_tables_mu);
      reader.touched_read_tables.insert(table_id);
    }

    TablePredLocks& tl = r_it->second;
    if (!tl.table_lock) {
      if (IsFullTablePrefixRange(table_id, eff_start, eff_end)) {
        tl.table_lock = true;
        tl.point_keys.clear();
        tl.ranges.clear();
      } else {
        bool duplicate = false;
        for (const KeyRange& existing : tl.ranges) {
          if (existing.start == eff_start && existing.end == eff_end) {
            duplicate = true;
            break;
          }
        }
        if (!duplicate) {
          tl.ranges.push_back(
              KeyRange{std::string(eff_start), std::string(eff_end)});
          if (tl.point_keys.size() + tl.ranges.size() >=
              max_pred_locks_per_table_) {
            tl.table_lock = true;
            tl.point_keys.clear();
            tl.ranges.clear();
            range_pred_escalated = true;
          }
        }
      }
    }

    if (table_id != 0) {
      if (const auto d_it = shard.dropped_by_table.find(table_id);
          d_it != shard.dropped_by_table.end()) {
        for (const DroppedTableWrite& d : d_it->second) {
          if (d.txn_id != txn_id && d.commit_ts > reader_read_ts) {
            matched_writers.push_back(d.txn_id);
          }
        }
      }
    }

    if (const auto w_it = shard.writers_by_table.find(table_id);
        w_it != shard.writers_by_table.end()) {
      for (const CommittedTableWrite& tw : w_it->second) {
        if (tw.txn_id == txn_id || tw.commit_ts <= reader_read_ts) {
          continue;
        }
        bool matched = tl.table_lock || tw.writes.table_write_lock;
        if (!matched) {
          for (const std::string& wk : tw.writes.keys) {
            if (wk >= eff_start && (eff_end.empty() || wk < eff_end)) {
              matched = true;
              break;
            }
          }
        }
        if (matched) {
          matched_writers.push_back(tw.txn_id);
        }
      }
    }
  }

  if (range_pred_escalated) {
    RSQL_LOG_EVERY_N_MS(TXN, WARN, 5000, "ssi_lock_escalated",
                        KV("kind", "predicate"), KV("txn_id", txn_id),
                        KV("table_id", table_id),
                        KV("limit", max_pred_locks_per_table_));
  }

  if (matched_writers.empty()) {
    return Status::Ok();
  }
  return RecordReadMatchesAndCheckPatternB(txn_id, std::move(matched_writers));
}

Status SsiManager::OnReadOnlyCommit(uint64_t txn_id,
                                    uint64_t current_global_ts) {
  std::unique_lock<std::shared_mutex> lk(state_->graph_mu);
  const auto it = state_->active_txns.find(txn_id);
  if (it == state_->active_txns.end() || it->second->safe_snapshot_exempt) {
    return Status::Ok();
  }

  SsiTxn& txn = *it->second;
  if (txn.ro_safe) {
    // Already promoted to `RO_SAFE`: holds zero `SIRead` locks, is unpinned
    // from `active_read_ts_counts`, and cannot participate in any
    // serialization anomaly. Remove immediately without retaining in
    // `committed_txns`.
    EraseTxnAndCleanEdgesLocked(*state_, txn_id);
    CleanupCommittedLocked(*state_);
    lk.unlock();
    state_->cv.notify_all();
    return Status::Ok();
  }

  const uint64_t txn_read_ts = txn.read_ts;
  if (txn.doomed) {
    EraseTxnAndCleanEdgesLocked(*state_, txn_id);
    CleanupCommittedLocked(*state_);
    lk.unlock();
    state_->cv.notify_all();
    RSQL_LOG(TXN, DEBUG, "ssi_serialization_abort", KV("txn_id", txn_id),
             KV("pattern", "doomed"), KV("peer_txn_id", 0u),
             KV("read_ts", txn_read_ts));
    return SerializationFailureError();
  }

  // Pattern B against already-COMMITTED out-conflicts.
  for (uint64_t t2_id : txn.out_conflicts) {
    const auto t2_it = state_->committed_txns.find(t2_id);
    if (t2_it == state_->committed_txns.end()) {
      continue;
    }
    const SsiTxn& t2 = *t2_it->second;
    if (t2.min_committed_out_ts != std::numeric_limits<uint64_t>::max() &&
        t2.min_committed_out_ts <= txn.read_ts) {
      EraseTxnAndCleanEdgesLocked(*state_, txn_id);
      CleanupCommittedLocked(*state_);
      lk.unlock();
      state_->cv.notify_all();
      RSQL_LOG(TXN, DEBUG, "ssi_serialization_abort", KV("txn_id", txn_id),
               KV("pattern", "pattern_b"), KV("peer_txn_id", t2_id),
               KV("read_ts", txn_read_ts));
      return SerializationFailureError();
    }
  }

  // Close the `ValidateCommit -> WriteBatch -> FinalizeCommit` Fekete window
  // against in-flight `committing_txn_ids`: lock the ascending deduplicated
  // union of `TableSsiShard`s touched by all `committing_txn_ids` pending
  // writes/drops (released BEFORE calling `EraseTxnAndCleanEdgesLocked`).
  if (!state_->committing_txn_ids.empty()) {
    std::vector<size_t> shard_indices;
    for (uint64_t p_id : state_->committing_txn_ids) {
      const auto p_it = state_->active_txns.find(p_id);
      if (p_it == state_->active_txns.end()) {
        continue;
      }
      for (const auto& [tid, ws] : p_it->second->pending_written_by_table) {
        (void)ws;
        shard_indices.push_back(TableShardIndex(tid));
      }
      for (uint32_t tid : p_it->second->pending_dropped_table_ids) {
        if (tid != 0) {
          shard_indices.push_back(TableShardIndex(tid));
        }
      }
    }

    bool fekete_abort = false;
    uint64_t fekete_peer_id = 0;
    {
      auto shard_locks = LockTableShards(*state_, std::move(shard_indices));
      for (uint64_t t2_id : state_->committing_txn_ids) {
        if (t2_id == txn_id) {
          continue;
        }
        const auto t2_it = state_->active_txns.find(t2_id);
        if (t2_it == state_->active_txns.end() || !t2_it->second->committing) {
          continue;
        }
        const SsiTxn& t2 = *t2_it->second;
        const uint64_t eff_out = EffectiveMinOutTsLocked(*state_, t2);
        if (eff_out != std::numeric_limits<uint64_t>::max() &&
            eff_out <= txn.read_ts && txn.read_ts < t2.pending_commit_ts &&
            HasPredicateOverlapShardedLocked(*state_, txn_id,
                                             t2.pending_written_by_table,
                                             t2.pending_dropped_table_ids)) {
          fekete_abort = true;
          fekete_peer_id = t2_id;
          break;
        }
      }
    }

    if (fekete_abort) {
      EraseTxnAndCleanEdgesLocked(*state_, txn_id);
      CleanupCommittedLocked(*state_);
      lk.unlock();
      state_->cv.notify_all();
      RSQL_LOG(TXN, DEBUG, "ssi_serialization_abort", KV("txn_id", txn_id),
               KV("pattern", "pattern_b"), KV("peer_txn_id", fekete_peer_id),
               KV("read_ts", txn_read_ts));
      return SerializationFailureError();
    }
  }

  // Transition `ACTIVE -> COMMITTED` (read-only), untrack from
  // `active_read_ts_counts`, detach from any tracked RW peers, notify any
  // active `READ ONLY` dependents that this zero-write transaction finished
  // harmlessly, move pointer-stably into `committed_txns`, and enqueue for
  // O(1) lazy pruning.
  if (txn.pinned_in_active_read_ts) {
    UntrackActiveReadTsLocked(*state_, txn.read_ts);
    txn.pinned_in_active_read_ts = false;
  }
  DetachFromPossibleUnsafeRwLocked(*state_, txn);
  std::vector<uint64_t> ro_dependents_to_notify;
  if (!txn.ro_dependents.empty()) {
    ro_dependents_to_notify.assign(txn.ro_dependents.begin(),
                                   txn.ro_dependents.end());
    txn.ro_dependents.clear();
  }

  txn.state = SsiTxn::State::COMMITTED;
  txn.committed_read_only = true;
  txn.finished_at_global_ts = std::max(current_global_ts, txn.read_ts);

  std::unique_ptr<SsiTxn> owned_txn = std::move(it->second);
  state_->active_txns.erase(it);
  state_->committed_txns.emplace(txn_id, std::move(owned_txn));
  state_->cleanup_min_heap.push(
      CleanupHeapEntry{txn.finished_at_global_ts, txn_id});

  if (!ro_dependents_to_notify.empty()) {
    NotifyRoDependentsHarmlessLocked(*state_, txn_id,
                                     std::move(ro_dependents_to_notify));
  }

  CleanupCommittedLocked(*state_);
  lk.unlock();
  state_->cv.notify_all();
  return Status::Ok();
}

Status SsiManager::ValidateCommit(
    uint64_t txn_id, uint64_t candidate_commit_ts,
    const std::unordered_map<uint32_t, std::vector<std::string>>&
        written_keys_by_table,
    SsiPreparedCommit* prepared,
    const std::unordered_set<uint32_t>& dropped_table_ids,
    const std::unordered_set<uint32_t>& escalated_write_tables) {
  if (prepared == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SsiManager::ValidateCommit called with null prepared output");
  }
  prepared->new_in_conflicts.clear();
  prepared->txns_to_doom.clear();

  // Build escalated `TableWriteSet`s outside `graph_mu` so heavy deduplication
  // never extends critical-section duration.
  ankerl::unordered_dense::map<uint32_t, TableWriteSet> write_sets =
      BuildWriteSets(written_keys_by_table, escalated_write_tables);
  for (const auto& [tid, ws] : write_sets) {
    if (ws.table_write_lock) {
      RSQL_LOG_EVERY_N_MS(TXN, WARN, 5000, "ssi_lock_escalated",
                          KV("kind", "write"), KV("txn_id", txn_id),
                          KV("table_id", tid),
                          KV("limit", max_write_locks_per_table_));
    }
  }

  std::unique_lock<std::shared_mutex> lk(state_->graph_mu);
  const auto it = state_->active_txns.find(txn_id);
  if (it == state_->active_txns.end()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SsiManager::ValidateCommit called on untracked or non-active txn");
  }
  SsiTxn& txn = *it->second;
  if (txn.safe_snapshot_exempt) {
    return Status::Ok();
  }

  const uint64_t txn_read_ts = txn.read_ts;

  // Step 0 (Pending Doom Check): strictly pure on `40001`.
  if (txn.doomed) {
    lk.unlock();
    RSQL_LOG(TXN, DEBUG, "ssi_serialization_abort", KV("txn_id", txn_id),
             KV("pattern", "doomed"), KV("peer_txn_id", 0u),
             KV("read_ts", txn_read_ts));
    return SerializationFailureError();
  }
  for (uint64_t p_id : state_->committing_txn_ids) {
    if (p_id == txn_id) {
      continue;
    }
    const auto p_it = state_->active_txns.find(p_id);
    if (p_it == state_->active_txns.end() || !p_it->second->committing) {
      continue;
    }
    const auto& to_doom = p_it->second->pending_txns_to_doom;
    if (std::find(to_doom.begin(), to_doom.end(), txn_id) != to_doom.end()) {
      lk.unlock();
      RSQL_LOG(TXN, DEBUG, "ssi_serialization_abort", KV("txn_id", txn_id),
               KV("pattern", "doomed"), KV("peer_txn_id", p_id),
               KV("read_ts", txn_read_ts));
      return SerializationFailureError();
    }
  }

  // Lock the sorted deduplicated union of `TableSsiShard`s across BOTH:
  //   1. Caller's `write_sets` & `dropped_table_ids` (Step 1), AND
  //   2. Every `p in committing_txn_ids`'s `pending_written_by_table` &
  //      `pending_dropped_table_ids` (for `EffectiveMinOutTsLocked` and Step 4
  //      Pattern C window checks).
  std::vector<size_t> shard_indices;
  shard_indices.reserve(write_sets.size() + dropped_table_ids.size());
  for (const auto& [tid, ws] : write_sets) {
    (void)ws;
    shard_indices.push_back(TableShardIndex(tid));
  }
  for (uint32_t tid : dropped_table_ids) {
    if (tid != 0) {
      shard_indices.push_back(TableShardIndex(tid));
    }
  }
  for (uint64_t p_id : state_->committing_txn_ids) {
    const auto p_it = state_->active_txns.find(p_id);
    if (p_it == state_->active_txns.end()) {
      continue;
    }
    for (const auto& [tid, ws] : p_it->second->pending_written_by_table) {
      (void)ws;
      shard_indices.push_back(TableShardIndex(tid));
    }
    for (uint32_t tid : p_it->second->pending_dropped_table_ids) {
      if (tid != 0) {
        shard_indices.push_back(TableShardIndex(tid));
      }
    }
  }

  auto shard_locks = LockTableShards(*state_, std::move(shard_indices));

  // Compute `effective_committing_out_ids` and `effective_min_out_ts` against
  // earlier same-batch `committing` peers.
  uint64_t effective_min_out_ts = txn.min_committed_out_ts;
  std::vector<uint64_t> effective_committing_out_ids;
  for (uint64_t p_id : state_->committing_txn_ids) {
    if (p_id == txn_id) {
      continue;
    }
    const auto p_it = state_->active_txns.find(p_id);
    if (p_it == state_->active_txns.end() || !p_it->second->committing) {
      continue;
    }
    const SsiTxn& p = *p_it->second;
    if (HasPendingEdgeToCommittingPeerLocked(*state_, txn, p)) {
      effective_committing_out_ids.push_back(p_id);
      effective_min_out_ts =
          std::min(effective_min_out_ts, p.pending_commit_ts);
    }
  }

  // Step 1: Purely discover new incoming `R --rw--> T` edges by probing ONLY
  // `TableSsiShard::readers_by_table[tid]` for the modified/dropped tables
  // (never scanning unrelated transactions in `active_txns`/`committed_txns`).
  TxnIdSet discovered_in_set;
  auto probe_table_readers =
      [&](uint32_t table_id, const TableWriteSet* ws, bool is_drop) {
        const TableSsiShard& shard =
            state_->table_shards[TableShardIndex(table_id)];
        const auto t_it = shard.readers_by_table.find(table_id);
        if (t_it == shard.readers_by_table.end()) {
          return;
        }
        for (const auto& [r_id, pred] : t_it->second) {
          if (r_id == txn_id || txn.in_conflicts.contains(r_id) ||
              discovered_in_set.contains(r_id)) {
            continue;
          }
          const SsiTxn* r_txn = FindTxnLocked(*state_, r_id);
          if (r_txn == nullptr || r_txn->state == SsiTxn::State::ABORTED ||
              r_txn->safe_snapshot_exempt || r_txn->ro_safe ||
              r_txn->read_ts >= candidate_commit_ts) {
            continue;
          }
          const bool overlaps =
              is_drop
                  ? (pred.table_lock || !pred.point_keys.empty() ||
                     !pred.ranges.empty())
                  : TablePredMatchesWriteSet(pred, *ws);
          if (overlaps) {
            discovered_in_set.insert(r_id);
            prepared->new_in_conflicts.push_back(r_id);
          }
        }
      };

  for (const auto& [tid, ws] : write_sets) {
    probe_table_readers(tid, &ws, /*is_drop=*/false);
  }
  for (uint32_t tid : dropped_table_ids) {
    if (tid != 0) {
      probe_table_readers(tid, nullptr, /*is_drop=*/true);
    }
  }

  // Lock-free SSI abort helper releasing `shard_locks` and `graph_mu` strictly
  // before emitting diagnostics.
  auto abort_ssi_locked = [&](const char* pattern, uint64_t peer_id) {
    shard_locks.clear();
    lk.unlock();
    RSQL_LOG(TXN, DEBUG, "ssi_serialization_abort", KV("txn_id", txn_id),
             KV("pattern", pattern), KV("peer_txn_id", peer_id),
             KV("read_ts", txn_read_ts));
    return SerializationFailureError();
  };

  // Step 2 (Pattern A): `T1 --rw--> T --rw--> T3`.
  if (effective_min_out_ts != std::numeric_limits<uint64_t>::max()) {
    if (txn.has_committed_rw_in_conflict) {
      return abort_ssi_locked("pattern_a", 0u);
    }

    auto triggers_pattern_a = [&](uint64_t t1_id) -> bool {
      const SsiTxn* t1 = FindTxnLocked(*state_, t1_id);
      if (t1 == nullptr || t1->state == SsiTxn::State::ABORTED) {
        return false;
      }
      if (IsReadOnly(*t1) && t1->read_ts < effective_min_out_ts) {
        return false;
      }
      return true;
    };

    for (uint64_t t1_id : txn.in_conflicts) {
      if (triggers_pattern_a(t1_id)) {
        return abort_ssi_locked("pattern_a", t1_id);
      }
    }
    for (uint64_t t1_id : prepared->new_in_conflicts) {
      if (triggers_pattern_a(t1_id)) {
        return abort_ssi_locked("pattern_a", t1_id);
      }
    }
  }

  // Step 3 (Pattern B): `T --rw--> T2 --rw--> T3`.
  for (uint64_t t2_id : txn.out_conflicts) {
    const auto t2_it = state_->committed_txns.find(t2_id);
    if (t2_it == state_->committed_txns.end()) {
      continue;
    }
    if (EffectiveMinOutTsLocked(*state_, *t2_it->second) !=
        std::numeric_limits<uint64_t>::max()) {
      return abort_ssi_locked("pattern_b", t2_id);
    }
  }

  for (uint64_t t2_id : effective_committing_out_ids) {
    const auto t2_it = state_->active_txns.find(t2_id);
    if (t2_it == state_->active_txns.end() || !t2_it->second->committing) {
      continue;
    }
    if (EffectiveMinOutTsLocked(*state_, *t2_it->second) !=
        std::numeric_limits<uint64_t>::max()) {
      return abort_ssi_locked("pattern_b", t2_id);
    }
  }

  // Step 4 (Pattern C): `T1 --rw--> T2 --rw--> T`.
  auto handle_pattern_c_t1 = [&](uint64_t t1_id) -> bool {
    if (t1_id == txn_id) {
      return true;
    }
    const SsiTxn* t1 = FindTxnLocked(*state_, t1_id);
    if (t1 == nullptr || t1->state == SsiTxn::State::ABORTED) {
      return true;
    }
    if (IsReadOnly(*t1)) {
      return true;
    }
    if (t1->state == SsiTxn::State::COMMITTED || t1->committing) {
      return false;
    }
    if (std::find(prepared->txns_to_doom.begin(),
                  prepared->txns_to_doom.end(),
                  t1_id) == prepared->txns_to_doom.end()) {
      prepared->txns_to_doom.push_back(t1_id);
    }
    return true;
  };

  for (uint64_t t2_id : prepared->new_in_conflicts) {
    const SsiTxn* t2 = FindTxnLocked(*state_, t2_id);
    if (t2 == nullptr ||
        (t2->state != SsiTxn::State::COMMITTED && !t2->committing)) {
      continue;
    }

    if (t2->has_committed_rw_in_conflict) {
      return abort_ssi_locked("pattern_c", t2_id);
    }

    for (uint64_t t1_id : t2->in_conflicts) {
      if (!handle_pattern_c_t1(t1_id)) {
        return abort_ssi_locked("pattern_c", t1_id);
      }
    }

    if (t2->committing) {
      for (uint64_t t1_id : t2->pending_new_in_conflicts) {
        if (!handle_pattern_c_t1(t1_id)) {
          return abort_ssi_locked("pattern_c", t1_id);
        }
      }

      // Probe `readers_by_table` directly for `t2`'s pending writes/drops
      // (all relevant shards are already locked in `shard_locks`).
      auto probe_t2_pending = [&](uint32_t tid, const TableWriteSet* ws,
                                  bool is_drop) -> bool {
        const TableSsiShard& shard = state_->table_shards[TableShardIndex(tid)];
        const auto t_it = shard.readers_by_table.find(tid);
        if (t_it == shard.readers_by_table.end()) {
          return true;
        }
        for (const auto& [r_id, pred] : t_it->second) {
          if (r_id == t2_id || r_id == txn_id) {
            continue;
          }
          const SsiTxn* r_txn = FindTxnLocked(*state_, r_id);
          if (r_txn == nullptr || r_txn->state == SsiTxn::State::ABORTED ||
              r_txn->safe_snapshot_exempt || r_txn->ro_safe ||
              r_txn->read_ts >= t2->pending_commit_ts) {
            continue;
          }
          const bool overlaps =
              is_drop
                  ? (pred.table_lock || !pred.point_keys.empty() ||
                     !pred.ranges.empty())
                  : TablePredMatchesWriteSet(pred, *ws);
          if (overlaps && !handle_pattern_c_t1(r_id)) {
            return false;
          }
        }
        return true;
      };

      for (const auto& [tid, ws] : t2->pending_written_by_table) {
        if (!probe_t2_pending(tid, &ws, /*is_drop=*/false)) {
          return abort_ssi_locked("pattern_c", t2_id);
        }
      }
      for (uint32_t tid : t2->pending_dropped_table_ids) {
        if (tid != 0 && !probe_t2_pending(tid, nullptr, /*is_drop=*/true)) {
          return abort_ssi_locked("pattern_c", t2_id);
        }
      }
    }
  }

  // Validation passed: advertise pending commit state strictly AFTER all checks
  // succeed so failed validations leave `state_` 100% unmutated.
  txn.committing = true;
  state_->committing_txn_ids.insert(txn_id);
  txn.pending_commit_ts = candidate_commit_ts;
  txn.pending_written_by_table = std::move(write_sets);
  txn.pending_dropped_table_ids.clear();
  txn.pending_dropped_table_ids.reserve(dropped_table_ids.size());
  for (uint32_t tid : dropped_table_ids) {
    txn.pending_dropped_table_ids.insert(tid);
  }
  txn.pending_new_in_conflicts = prepared->new_in_conflicts;
  txn.pending_txns_to_doom = prepared->txns_to_doom;
  txn.pending_min_committed_out_ts = effective_min_out_ts;

  return Status::Ok();
}

void SsiManager::FinalizeCommitLocked(
    State& state, uint64_t txn_id, uint64_t commit_ts,
    std::unordered_map<uint32_t, std::vector<std::string>>
        written_keys_by_table,
    const SsiPreparedCommit& prepared,
    const std::unordered_set<uint32_t>& dropped_table_ids,
    const std::unordered_set<uint32_t>& escalated_write_tables) {
  const auto it = state.active_txns.find(txn_id);
  if (it == state.active_txns.end()) {
    return;
  }

  SsiTxn& txn = *it->second;

  auto link_in_conflict = [&](uint64_t r_id) {
    txn.in_conflicts.insert(r_id);
    if (SsiTxn* reader = FindTxnLocked(state, r_id)) {
      reader->out_conflicts.insert(txn_id);
      reader->min_committed_out_ts =
          std::min(reader->min_committed_out_ts, commit_ts);
      if (reader->state == SsiTxn::State::COMMITTED && !IsReadOnly(*reader)) {
        txn.has_committed_rw_in_conflict = true;
      }
    }
  };

  for (uint64_t r_id : prepared.new_in_conflicts) {
    link_in_conflict(r_id);
  }

  // Reuse escalated `pending_written_by_table` if already populated by
  // `ValidateCommit`, otherwise build escalated `TableWriteSet`s now.
  ankerl::unordered_dense::map<uint32_t, TableWriteSet> write_sets;
  if (txn.committing && !txn.pending_written_by_table.empty()) {
    write_sets = std::move(txn.pending_written_by_table);
  } else {
    write_sets = BuildWriteSets(written_keys_by_table, escalated_write_tables);
  }

  // Lock ONLY the `TableSsiShard`s touched by this transaction's writes/drops
  // to (1) reconcile late `ACTIVE` readers from the `WriteBatch` window via
  // `readers_by_table` and (2) publish `CommittedTableWrite` /
  // `DroppedTableWrite` into the table shards.
  std::vector<size_t> shard_indices;
  shard_indices.reserve(write_sets.size() + dropped_table_ids.size());
  for (const auto& [tid, ws] : write_sets) {
    (void)ws;
    shard_indices.push_back(TableShardIndex(tid));
  }
  for (uint32_t tid : dropped_table_ids) {
    if (tid != 0) {
      shard_indices.push_back(TableShardIndex(tid));
    }
  }

  {
    auto shard_locks = LockTableShards(state, std::move(shard_indices));

    auto reconcile_late_active_readers =
        [&](uint32_t tid, const TableWriteSet* ws, bool is_drop) {
          TableSsiShard& shard = state.table_shards[TableShardIndex(tid)];
          const auto t_it = shard.readers_by_table.find(tid);
          if (t_it == shard.readers_by_table.end()) {
            return;
          }
          for (const auto& [r_id, pred] : t_it->second) {
            if (r_id == txn_id || txn.in_conflicts.contains(r_id)) {
              continue;
            }
            const auto a_it = state.active_txns.find(r_id);
            if (a_it == state.active_txns.end()) {
              continue;
            }
            SsiTxn& r_txn = *a_it->second;
            if (r_txn.safe_snapshot_exempt || r_txn.ro_safe ||
                r_txn.read_ts >= commit_ts) {
              continue;
            }
            const bool overlaps =
                is_drop
                    ? (pred.table_lock || !pred.point_keys.empty() ||
                       !pred.ranges.empty())
                    : TablePredMatchesWriteSet(pred, *ws);
            if (overlaps) {
              link_in_conflict(r_id);
              if (txn.min_committed_out_ts !=
                      std::numeric_limits<uint64_t>::max() &&
                  !(IsReadOnly(r_txn) &&
                    r_txn.read_ts < txn.min_committed_out_ts)) {
                r_txn.doomed = true;
              }
            }
          }
        };

    for (auto& [tid, ws] : write_sets) {
      reconcile_late_active_readers(tid, &ws, /*is_drop=*/false);
      TableSsiShard& shard = state.table_shards[TableShardIndex(tid)];

      // Populate O(1) point-read secondary indexes before moving `ws` into
      // `writers_by_table[tid]`.
      if (ws.table_write_lock) {
        shard.table_lock_writers_by_table[tid].push_back(
            CommittedKeyWriter{txn_id, commit_ts});
      } else {
        auto& key_map = shard.writers_by_key_by_table[tid];
        for (const std::string& k : ws.keys) {
          key_map[k].push_back(CommittedKeyWriter{txn_id, commit_ts});
        }
      }

      shard.writers_by_table[tid].push_back(
          CommittedTableWrite{txn_id, commit_ts, std::move(ws)});
      txn.touched_write_tables.insert(tid);
    }

    for (uint32_t tid : dropped_table_ids) {
      if (tid == 0) {
        continue;
      }
      reconcile_late_active_readers(tid, nullptr, /*is_drop=*/true);
      TableSsiShard& shard = state.table_shards[TableShardIndex(tid)];
      shard.dropped_by_table[tid].push_back(
          DroppedTableWrite{txn_id, commit_ts});
      txn.dropped_table_ids.insert(tid);
    }
  }

  for (uint64_t out_id : txn.out_conflicts) {
    if (SsiTxn* out_txn = FindTxnLocked(state, out_id)) {
      out_txn->has_committed_rw_in_conflict = true;
    }
  }

  for (uint64_t doom_id : prepared.txns_to_doom) {
    if (const auto d_it = state.active_txns.find(doom_id);
        d_it != state.active_txns.end()) {
      d_it->second->doomed = true;
    }
  }

  // Snapshot the conservative minimum committed `out_conflict` timestamp
  // before clearing pending fields, plus the active `READ ONLY` dependents
  // waiting on this RW transaction's commit outcome.
  //
  // Stage-3 Ascending `commit_ts` Invariant:
  //   `FinalizeCommitBatch` always executes `FinalizeCommitLocked` in strictly
  //   ascending `commit_ts` order (and `TxnManager` serializes overlapping SSI
  //   batches via `in_flight_ssi_batches_`). Therefore, for every active
  //   `READ ONLY` dependent `R` with `R.read_ts < commit_ts`, EVERY transaction
  //   `T0` with `T0.commit_ts <= R.read_ts < commit_ts` has ALREADY completed
  //   `FinalizeCommitLocked` before `txn` runs here, so any `txn --rw--> T0`
  //   edge is already reflected in `final_min_out_ts`.
  const uint64_t final_min_out_ts =
      std::min(txn.min_committed_out_ts, txn.pending_min_committed_out_ts);
  std::vector<uint64_t> ro_dependents_to_notify;
  if (!txn.ro_dependents.empty()) {
    ro_dependents_to_notify.assign(txn.ro_dependents.begin(),
                                   txn.ro_dependents.end());
    txn.ro_dependents.clear();
  }
  DetachFromPossibleUnsafeRwLocked(state, txn);

  ClearPendingFieldsLocked(state, txn);
  if (txn.pinned_in_active_read_ts) {
    UntrackActiveReadTsLocked(state, txn.read_ts);
    txn.pinned_in_active_read_ts = false;
  }
  txn.state = SsiTxn::State::COMMITTED;
  txn.committed_read_only = false;
  txn.commit_ts = commit_ts;
  txn.finished_at_global_ts = commit_ts;

  std::unique_ptr<SsiTxn> owned_txn = std::move(it->second);
  state.active_txns.erase(it);
  state.committed_txns.emplace(txn_id, std::move(owned_txn));
  state.cleanup_min_heap.push(CleanupHeapEntry{commit_ts, txn_id});

  // Notify every active `READ ONLY` dependent AFTER releasing all shard locks
  // so `PromoteReadOnlySafeLocked` can safely release predicate locks.
  for (uint64_t r_id : ro_dependents_to_notify) {
    const auto r_it = state.active_txns.find(r_id);
    if (r_it == state.active_txns.end()) {
      continue;
    }
    SsiTxn& r = *r_it->second;
    r.possible_unsafe_rw_txns.erase(txn_id);
    if (commit_ts <= r.read_ts) {
      // `txn` committed at or before `r.read_ts` (`r` observes all of `txn`'s
      // writes; common under pipelined commit publication) -> unconditionally
      // harmless!
    } else if (final_min_out_ts != std::numeric_limits<uint64_t>::max() &&
               final_min_out_ts <= r.read_ts) {
      // `txn` committed after `r.read_ts` with an `out_conflict` to a
      // transaction committed `<= r.read_ts` -> potential Fekete anomaly; `r`
      // must NOT be promoted to `RO_SAFE`.
      r.has_unsafe_committed_rw = true;
    }
    if (r.ro_safe_eligible && !r.ro_safe && !r.has_unsafe_committed_rw &&
        r.possible_unsafe_rw_txns.empty()) {
      PromoteReadOnlySafeLocked(state, r);
    }
  }
}

void SsiManager::FinalizeCommit(
    uint64_t txn_id, uint64_t commit_ts,
    std::unordered_map<uint32_t, std::vector<std::string>>
        written_keys_by_table,
    const SsiPreparedCommit& prepared,
    const std::unordered_set<uint32_t>& dropped_table_ids,
    const std::unordered_set<uint32_t>& escalated_write_tables) {
  std::unique_lock<std::shared_mutex> lk(state_->graph_mu);
  FinalizeCommitLocked(*state_, txn_id, commit_ts,
                       std::move(written_keys_by_table), prepared,
                       dropped_table_ids, escalated_write_tables);
  CleanupCommittedLocked(*state_);

  lk.unlock();
  state_->cv.notify_all();
}

void SsiManager::FinalizeCommitBatch(std::vector<SsiBatchCommitItem> items) {
  if (items.empty()) {
    return;
  }

  std::stable_sort(
      items.begin(), items.end(),
      [](const SsiBatchCommitItem& a, const SsiBatchCommitItem& b) {
        return a.commit_ts < b.commit_ts;
      });

  std::unique_lock<std::shared_mutex> lk(state_->graph_mu);
  for (auto& item : items) {
    FinalizeCommitLocked(*state_, item.txn_id, item.commit_ts,
                         std::move(item.written_keys_by_table), item.prepared,
                         item.dropped_table_ids, item.escalated_write_tables);
  }
  CleanupCommittedLocked(*state_);

  lk.unlock();
  state_->cv.notify_all();
}

void SsiManager::CancelPendingCommits(const std::vector<uint64_t>& txn_ids) {
  if (txn_ids.empty()) {
    return;
  }

  std::unique_lock<std::shared_mutex> lk(state_->graph_mu);
  bool removed_any = false;
  for (uint64_t txn_id : txn_ids) {
    if (!state_->active_txns.contains(txn_id)) {
      continue;
    }
    EraseTxnAndCleanEdgesLocked(*state_, txn_id);
    removed_any = true;
  }

  if (!removed_any) {
    return;
  }

  CleanupCommittedLocked(*state_);
  lk.unlock();
  state_->cv.notify_all();
}

void SsiManager::OnAbort(uint64_t txn_id) {
  std::unique_lock<std::shared_mutex> lk(state_->graph_mu);
  if (!state_->active_txns.contains(txn_id)) {
    return;
  }

  EraseTxnAndCleanEdgesLocked(*state_, txn_id);
  CleanupCommittedLocked(*state_);

  lk.unlock();
  state_->cv.notify_all();
}

Status SsiManager::AcquireSafeSnapshot(
    uint64_t txn_id, SessionActivity* activity,
    const std::function<uint64_t()>& pin_snapshot_fn) {
  if (activity != nullptr) {
    if (Status st = activity->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  // Register `ScopedWaitCancelCallback` strictly BEFORE locking `graph_mu` so
  // `SessionActivity::mu_` and `graph_mu` are never nested, synchronizing on
  // `unique_lock<std::shared_mutex>(graph_mu)` before calling `cv.notify_all()`
  // so no wakeup can be lost between `CheckCancelled()` and `cv.wait()`.
  ScopedWaitCancelCallback wait_guard(
      activity, [weak = std::weak_ptr<State>(state_)]() {
        if (auto s = weak.lock()) {
          {
            std::unique_lock<std::shared_mutex> g(s->graph_mu);
          }
          s->cv.notify_all();
        }
      });

  std::unique_lock<std::shared_mutex> lk(state_->graph_mu);
  if (activity != nullptr) {
    if (Status st = activity->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  if (const auto it = state_->active_txns.find(txn_id);
      it != state_->active_txns.end() && it->second->safe_snapshot_exempt) {
    return Status::Ok();
  }

  // RAII scope guard for one `AcquireSafeSnapshot()` wait iteration. Registers
  // `candidate_s` in `deferrable_waiter_read_ts_counts` AND pins every `w_id`
  // in `wait_set` in `deferrable_wait_pinned_txns` so `CleanupCommittedLocked`
  // can continue pruning unrelated older committed records while guaranteeing
  // no `wait_set` entry (even one committing with `commit_ts <= candidate_s`
  // under pipelined commit publication) is pruned before this waiter wakes.
  struct DeferrableIterationPinGuard {
    State& state;
    uint64_t candidate_s = 0;
    const std::vector<uint64_t>& wait_set;
    bool active = false;

    DeferrableIterationPinGuard(State& s, uint64_t ts,
                                const std::vector<uint64_t>& ws)
        : state(s), candidate_s(ts), wait_set(ws), active(true) {
      ++state.deferrable_waiter_read_ts_counts[candidate_s];
      for (uint64_t wid : wait_set) {
        ++state.deferrable_wait_pinned_txns[wid];
      }
    }

    void ReleaseLocked() noexcept {
      if (!active) {
        return;
      }
      if (const auto ts_it =
              state.deferrable_waiter_read_ts_counts.find(candidate_s);
          ts_it != state.deferrable_waiter_read_ts_counts.end()) {
        if (--ts_it->second == 0) {
          state.deferrable_waiter_read_ts_counts.erase(ts_it);
        }
      }
      for (uint64_t wid : wait_set) {
        if (const auto w_it = state.deferrable_wait_pinned_txns.find(wid);
            w_it != state.deferrable_wait_pinned_txns.end()) {
          if (--w_it->second == 0) {
            state.deferrable_wait_pinned_txns.erase(w_it);
          }
        }
      }
      active = false;
    }

    ~DeferrableIterationPinGuard() { ReleaseLocked(); }
  };

  while (true) {
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        CleanupCommittedLocked(*state_);
        return st;
      }
    }

    const uint64_t candidate_s = pin_snapshot_fn ? pin_snapshot_fn() : 0;
    if (const auto self_it = state_->active_txns.find(txn_id);
        self_it != state_->active_txns.end()) {
      SsiTxn& self = *self_it->second;
      if (self.read_ts != candidate_s) {
        if (self.pinned_in_active_read_ts && !self.safe_snapshot_exempt) {
          UntrackActiveReadTsLocked(*state_, self.read_ts);
          TrackActiveReadTsLocked(*state_, candidate_s);
        } else if (self.ro_safe && !self.safe_snapshot_exempt) {
          // If this deferrable session had been promoted to `RO_SAFE` at an
          // earlier `BEGIN` timestamp before a fresh `candidate_s` was
          // sampled, reset `ro_safe` and re-pin `candidate_s` cleanly.
          self.ro_safe = false;
          self.ro_safe_eligible = false;
          if (!self.pinned_in_active_read_ts) {
            TrackActiveReadTsLocked(*state_, candidate_s);
            self.pinned_in_active_read_ts = true;
          }
        }
        self.read_ts = candidate_s;
      }
    }

    // Build `wait_set` by scanning ONLY `active_txns` (never retained
    // `committed_txns`).
    std::vector<uint64_t> wait_set;
    for (const auto& [other_id, other] : state_->active_txns) {
      if (other_id != txn_id && !other->declared_read_only &&
          !other->safe_snapshot_exempt) {
        wait_set.push_back(other_id);
      }
    }

    bool retry = false;
    if (!wait_set.empty()) {
      DeferrableIterationPinGuard pin_guard(*state_, candidate_s, wait_set);
      CleanupCommittedLocked(*state_);

      auto wake_pred = [&]() {
        if (activity != nullptr && !activity->CheckCancelled().ok()) {
          return true;
        }
        for (uint64_t wid : wait_set) {
          const auto wit = state_->active_txns.find(wid);
          if (wit != state_->active_txns.end() &&
              !wit->second->declared_read_only &&
              !wit->second->safe_snapshot_exempt) {
            return false;
          }
        }
        return true;
      };

      while (!wake_pred()) {
        ScopedWaitEvent wait_event(activity, "IPC", "SafeSnapshot");
        ScopedBlockingWait blocking_wait;
        const int64_t stmt_deadline_ns =
            activity != nullptr ? activity->StatementDeadlineNs() : 0;
        if (stmt_deadline_ns == 0) {
          state_->cv.wait(lk, wake_pred);
        } else {
          const auto deadline_tp = std::chrono::steady_clock::time_point(
              std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                  std::chrono::nanoseconds(stmt_deadline_ns)));
          state_->cv.wait_until(lk, deadline_tp, wake_pred);
        }
      }

      if (activity != nullptr) {
        if (Status st = activity->CheckCancelled(); !st.ok()) {
          pin_guard.ReleaseLocked();
          CleanupCommittedLocked(*state_);
          return st;
        }
      }

      for (uint64_t wid : wait_set) {
        const auto wit = state_->committed_txns.find(wid);
        if (wit == state_->committed_txns.end()) {
          continue;
        }
        const SsiTxn& waited = *wit->second;
        if (!waited.committed_read_only && !waited.declared_read_only &&
            waited.min_committed_out_ts !=
                std::numeric_limits<uint64_t>::max() &&
            waited.min_committed_out_ts <= candidate_s) {
          retry = true;
          break;
        }
      }

      // Always unpin `candidate_s` and `wait_set` before retrying or exiting.
      pin_guard.ReleaseLocked();
    }

    if (retry) {
      CleanupCommittedLocked(*state_);
      continue;
    }

    EraseTxnAndCleanEdgesLocked(*state_, txn_id);
    CleanupCommittedLocked(*state_);
    return Status::Ok();
  }
}

std::vector<SsiLockSnapshotEntry> SsiManager::Snapshot() const {
  std::vector<SsiLockSnapshotEntry> entries;
  {
    // `shared_lock(graph_mu)` never blocks concurrent `SERIALIZABLE` readers;
    // lock each `TableSsiShard` one at a time in ascending order.
    std::shared_lock<std::shared_mutex> lk(state_->graph_mu);
    for (size_t s = 0; s < kNumTableShards; ++s) {
      const TableSsiShard& shard = state_->table_shards[s];
      std::lock_guard<std::mutex> shard_lock(shard.mu);
      for (const auto& [table_id, readers] : shard.readers_by_table) {
        if (table_id == 0) {
          continue;
        }
        for (const auto& [txn_id, pred] : readers) {
          const SsiTxn* txn = FindTxnLocked(*state_, txn_id);
          if (txn == nullptr || txn->state == SsiTxn::State::ABORTED ||
              txn->safe_snapshot_exempt || txn->ro_safe) {
            continue;
          }

          const uint32_t pid =
              (txn->state == SsiTxn::State::COMMITTED) ? 0u : txn->session_pid;

          if (pred.table_lock) {
            entries.push_back(SsiLockSnapshotEntry{
                txn_id,
                pid,
                table_id,
                /*is_tuple_granularity=*/false,
            });
            continue;
          }

          for (const auto& key : pred.point_keys) {
            (void)key;
            entries.push_back(SsiLockSnapshotEntry{
                txn_id,
                pid,
                table_id,
                /*is_tuple_granularity=*/true,
            });
          }
          for (const auto& range : pred.ranges) {
            (void)range;
            entries.push_back(SsiLockSnapshotEntry{
                txn_id,
                pid,
                table_id,
                /*is_tuple_granularity=*/false,
            });
          }
        }
      }
    }
  }

  std::sort(entries.begin(), entries.end(),
            [](const SsiLockSnapshotEntry& a, const SsiLockSnapshotEntry& b) {
              return std::tie(a.txn_id, a.table_id, a.is_tuple_granularity) <
                     std::tie(b.txn_id, b.table_id, b.is_tuple_granularity);
            });

  return entries;
}

size_t SsiManager::TrackedTxnCount() const {
  std::shared_lock<std::shared_mutex> lk(state_->graph_mu);
  return state_->active_txns.size() + state_->committed_txns.size();
}

size_t SsiManager::DeferrableWaiterCount() const {
  std::shared_lock<std::shared_mutex> lk(state_->graph_mu);
  size_t total = 0;
  for (const auto& [ts, count] : state_->deferrable_waiter_read_ts_counts) {
    (void)ts;
    total += count;
  }
  return total;
}

bool SsiManager::IsReadOnlySafe(uint64_t txn_id) const {
  std::shared_lock<std::shared_mutex> lk(state_->graph_mu);
  const auto it = state_->active_txns.find(txn_id);
  return it != state_->active_txns.end() && it->second->ro_safe;
}

size_t SsiManager::IndexedWriterKeyCountForTest() const {
  std::shared_lock<std::shared_mutex> lk(state_->graph_mu);
  size_t total = 0;
  for (size_t s = 0; s < kNumTableShards; ++s) {
    const TableSsiShard& shard = state_->table_shards[s];
    std::lock_guard<std::mutex> shard_lock(shard.mu);
    for (const auto& [tid, key_map] : shard.writers_by_key_by_table) {
      (void)tid;
      total += key_map.size();
    }
    for (const auto& [tid, tlw] : shard.table_lock_writers_by_table) {
      (void)tid;
      total += tlw.size();
    }
  }
  return total;
}

}  // namespace rocksql
