// =============================================================================
// txn/ssi_manager.cpp — Table-Sharded Serializable Snapshot Isolation Manager
// =============================================================================

#include "txn/ssi_manager.hpp"

#include <algorithm>
#include <chrono>
#include <tuple>
#include <utility>

#include "common/blocking_wait_scope.hpp"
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

  return !reader.safe_snapshot_exempt &&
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

void SsiManager::EraseTxnAndCleanEdgesLocked(State& state, uint64_t txn_id) {
  std::unique_ptr<SsiTxn> owned;
  if (const auto a_it = state.active_txns.find(txn_id);
      a_it != state.active_txns.end()) {
    owned = std::move(a_it->second);
    state.active_txns.erase(a_it);
    if (!owned->safe_snapshot_exempt) {
      UntrackActiveReadTsLocked(state, owned->read_ts);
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

  if (shard_indices.empty()) {
    return;
  }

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

void SsiManager::CleanupCommittedLocked(State& state) {
  // O(1) fast exits: never prune while a `DEFERRABLE` waiter is inspecting
  // `wait_set` or when no committed records are queued.
  if (state.active_deferrable_waiters > 0 || state.cleanup_min_heap.empty()) {
    return;
  }

  // O(1) oldest active snapshot lookup via `active_read_ts_counts`.
  const uint64_t min_active_read_ts =
      state.active_read_ts_counts.empty()
          ? std::numeric_limits<uint64_t>::max()
          : state.active_read_ts_counts.begin()->first;

  // Pop and prune strictly obsolete committed records in O(K log N) where K is
  // the number of actually prunable transactions (O(1) when pinned by OLAP).
  while (!state.cleanup_min_heap.empty()) {
    const CleanupHeapEntry top = state.cleanup_min_heap.top();
    if (min_active_read_ts != std::numeric_limits<uint64_t>::max() &&
        top.finished_ts > min_active_read_ts) {
      break;
    }
    state.cleanup_min_heap.pop();
    EraseTxnAndCleanEdgesLocked(state, top.txn_id);
  }
}

void SsiManager::RegisterTxn(uint64_t txn_id, uint32_t session_pid,
                             uint64_t read_ts, bool declared_read_only,
                             bool deferrable) {
  std::unique_lock<std::shared_mutex> lk(state_->graph_mu);
  if (state_->active_txns.contains(txn_id)) {
    EraseTxnAndCleanEdgesLocked(*state_, txn_id);
  }

  auto txn = std::make_unique<SsiTxn>();
  txn->txn_id = txn_id;
  txn->session_pid = session_pid;
  txn->read_ts = read_ts;
  txn->declared_read_only = declared_read_only;
  txn->deferrable = deferrable;
  txn->state = SsiTxn::State::ACTIVE;

  state_->active_txns.emplace(txn_id, std::move(txn));
  TrackActiveReadTsLocked(*state_, read_ts);
}

void SsiManager::RegisterTxnWithSnapshot(
    uint64_t txn_id, uint32_t session_pid, bool declared_read_only,
    bool deferrable, const std::function<uint64_t()>& sample_read_ts_fn) {
  // Hold `unique_lock(graph_mu)` while invoking `sample_read_ts_fn`
  // (`SsiManager::graph_mu -> ActiveTxnRegistry::Shard::mu`) so `Begin` and
  // `FinalizeCommit` serialize cleanly against `visible_ts_` publication.
  std::unique_lock<std::shared_mutex> lk(state_->graph_mu);
  if (state_->active_txns.contains(txn_id)) {
    EraseTxnAndCleanEdgesLocked(*state_, txn_id);
  }

  const uint64_t read_ts = sample_read_ts_fn ? sample_read_ts_fn() : 0;

  auto txn = std::make_unique<SsiTxn>();
  txn->txn_id = txn_id;
  txn->session_pid = session_pid;
  txn->read_ts = read_ts;
  txn->declared_read_only = declared_read_only;
  txn->deferrable = deferrable;
  txn->state = SsiTxn::State::ACTIVE;

  state_->active_txns.emplace(txn_id, std::move(txn));
  TrackActiveReadTsLocked(*state_, read_ts);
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
    const bool was_rw = !txn.declared_read_only;
    txn.declared_read_only = declared_read_only;
    txn.deferrable = deferrable;

    if (refresh_read_ts_fn != nullptr && *refresh_read_ts_fn) {
      const uint64_t old_read_ts = txn.read_ts;
      const uint64_t new_read_ts = (*refresh_read_ts_fn)();
      if (new_read_ts != old_read_ts) {
        if (!txn.safe_snapshot_exempt) {
          UntrackActiveReadTsLocked(*state_, old_read_ts);
          TrackActiveReadTsLocked(*state_, new_read_ts);
        }
        txn.read_ts = new_read_ts;
        CleanupCommittedLocked(*state_);
      }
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
  if (r_it == state_->active_txns.end() || r_it->second->safe_snapshot_exempt) {
    return Status::Ok();
  }

  SsiTxn& reader = *r_it->second;
  // Re-check `doomed` under `unique_lock(graph_mu)` in case a concurrent
  // `FinalizeCommit` doomed `reader` during the shared -> unique transition.
  if (reader.doomed) {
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
  {
    std::shared_lock<std::shared_mutex> g_read(state_->graph_mu);
    const auto it = state_->active_txns.find(txn_id);
    if (it == state_->active_txns.end() || it->second->safe_snapshot_exempt) {
      return Status::Ok();
    }

    SsiTxn& reader = *it->second;
    if (reader.doomed) {
      return SerializationFailureError();
    }

    const uint64_t reader_read_ts = reader.read_ts;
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
  {
    std::shared_lock<std::shared_mutex> g_read(state_->graph_mu);
    const auto it = state_->active_txns.find(txn_id);
    if (it == state_->active_txns.end() || it->second->safe_snapshot_exempt) {
      return Status::Ok();
    }

    SsiTxn& reader = *it->second;
    if (reader.doomed) {
      return SerializationFailureError();
    }

    const uint64_t reader_read_ts = reader.read_ts;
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
  {
    std::shared_lock<std::shared_mutex> g_read(state_->graph_mu);
    const auto it = state_->active_txns.find(txn_id);
    if (it == state_->active_txns.end() || it->second->safe_snapshot_exempt) {
      return Status::Ok();
    }

    SsiTxn& reader = *it->second;
    if (reader.doomed) {
      return SerializationFailureError();
    }

    const uint64_t reader_read_ts = reader.read_ts;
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
  if (txn.doomed) {
    EraseTxnAndCleanEdgesLocked(*state_, txn_id);
    CleanupCommittedLocked(*state_);
    lk.unlock();
    state_->cv.notify_all();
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
          break;
        }
      }
    }

    if (fekete_abort) {
      EraseTxnAndCleanEdgesLocked(*state_, txn_id);
      CleanupCommittedLocked(*state_);
      lk.unlock();
      state_->cv.notify_all();
      return SerializationFailureError();
    }
  }

  // Transition `ACTIVE -> COMMITTED` (read-only), untrack from
  // `active_read_ts_counts`, move pointer-stably into `committed_txns`, and
  // enqueue for O(1) lazy pruning.
  UntrackActiveReadTsLocked(*state_, txn.read_ts);
  txn.state = SsiTxn::State::COMMITTED;
  txn.committed_read_only = true;
  txn.finished_at_global_ts = std::max(current_global_ts, txn.read_ts);

  std::unique_ptr<SsiTxn> owned_txn = std::move(it->second);
  state_->active_txns.erase(it);
  state_->committed_txns.emplace(txn_id, std::move(owned_txn));
  state_->cleanup_min_heap.push(
      CleanupHeapEntry{txn.finished_at_global_ts, txn_id});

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

  // Step 0 (Pending Doom Check): strictly pure on `40001`.
  if (txn.doomed) {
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
              r_txn->safe_snapshot_exempt ||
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

  // Step 2 (Pattern A): `T1 --rw--> T --rw--> T3`.
  if (effective_min_out_ts != std::numeric_limits<uint64_t>::max()) {
    if (txn.has_committed_rw_in_conflict) {
      return SerializationFailureError();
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
        return SerializationFailureError();
      }
    }
    for (uint64_t t1_id : prepared->new_in_conflicts) {
      if (triggers_pattern_a(t1_id)) {
        return SerializationFailureError();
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
      return SerializationFailureError();
    }
  }

  for (uint64_t t2_id : effective_committing_out_ids) {
    const auto t2_it = state_->active_txns.find(t2_id);
    if (t2_it == state_->active_txns.end() || !t2_it->second->committing) {
      continue;
    }
    if (EffectiveMinOutTsLocked(*state_, *t2_it->second) !=
        std::numeric_limits<uint64_t>::max()) {
      return SerializationFailureError();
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
      return SerializationFailureError();
    }

    for (uint64_t t1_id : t2->in_conflicts) {
      if (!handle_pattern_c_t1(t1_id)) {
        return SerializationFailureError();
      }
    }

    if (t2->committing) {
      for (uint64_t t1_id : t2->pending_new_in_conflicts) {
        if (!handle_pattern_c_t1(t1_id)) {
          return SerializationFailureError();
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
              r_txn->safe_snapshot_exempt ||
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
          return SerializationFailureError();
        }
      }
      for (uint32_t tid : t2->pending_dropped_table_ids) {
        if (tid != 0 && !probe_t2_pending(tid, nullptr, /*is_drop=*/true)) {
          return SerializationFailureError();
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
            if (r_txn.safe_snapshot_exempt || r_txn.read_ts >= commit_ts) {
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

  ClearPendingFieldsLocked(state, txn);
  if (!txn.safe_snapshot_exempt) {
    UntrackActiveReadTsLocked(state, txn.read_ts);
  }
  txn.state = SsiTxn::State::COMMITTED;
  txn.committed_read_only = false;
  txn.commit_ts = commit_ts;
  txn.finished_at_global_ts = commit_ts;

  std::unique_ptr<SsiTxn> owned_txn = std::move(it->second);
  state.active_txns.erase(it);
  state.committed_txns.emplace(txn_id, std::move(owned_txn));
  state.cleanup_min_heap.push(CleanupHeapEntry{commit_ts, txn_id});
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

  struct WaiterPinGuard {
    State& state;
    bool active = true;
    explicit WaiterPinGuard(State& s) : state(s) {
      ++state.active_deferrable_waiters;
    }
    void ReleaseLocked() noexcept {
      if (active) {
        --state.active_deferrable_waiters;
        active = false;
      }
    }
    ~WaiterPinGuard() { ReleaseLocked(); }
  } pin_guard(*state_);

  while (true) {
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        pin_guard.ReleaseLocked();
        CleanupCommittedLocked(*state_);
        return st;
      }
    }

    const uint64_t candidate_s = pin_snapshot_fn ? pin_snapshot_fn() : 0;
    if (const auto self_it = state_->active_txns.find(txn_id);
        self_it != state_->active_txns.end()) {
      SsiTxn& self = *self_it->second;
      if (self.read_ts != candidate_s) {
        if (!self.safe_snapshot_exempt) {
          UntrackActiveReadTsLocked(*state_, self.read_ts);
          TrackActiveReadTsLocked(*state_, candidate_s);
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

    if (!wait_set.empty()) {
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
    }

    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        pin_guard.ReleaseLocked();
        CleanupCommittedLocked(*state_);
        return st;
      }
    }

    bool retry = false;
    for (uint64_t wid : wait_set) {
      const auto wit = state_->committed_txns.find(wid);
      if (wit == state_->committed_txns.end()) {
        continue;
      }
      const SsiTxn& waited = *wit->second;
      if (!waited.committed_read_only && !waited.declared_read_only &&
          waited.min_committed_out_ts != std::numeric_limits<uint64_t>::max() &&
          waited.min_committed_out_ts <= candidate_s) {
        retry = true;
        break;
      }
    }

    if (retry) {
      continue;
    }

    EraseTxnAndCleanEdgesLocked(*state_, txn_id);
    pin_guard.ReleaseLocked();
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
              txn->safe_snapshot_exempt) {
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
  return state_->active_deferrable_waiters;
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
