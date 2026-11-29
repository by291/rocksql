// =============================================================================
// txn/ssi_manager.cpp — Serializable Snapshot Isolation (SSI) Manager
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

// Tests whether any key in `written_keys` matches `pred` (`table_lock`, exact
// `point_keys`, or half-open `ranges`).
bool TablePredMatchesAnyWrite(const auto& pred,
                              const std::vector<std::string>& written_keys) {
  if (written_keys.empty()) {
    return false;
  }
  if (pred.table_lock) {
    return true;
  }

  for (const std::string& wk : written_keys) {
    if (pred.point_keys.contains(wk)) {
      return true;
    }
    for (const auto& range : pred.ranges) {
      if (range.Contains(wk)) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

SsiManager::SsiManager(size_t max_pred_locks_per_table)
    : max_pred_locks_per_table_(max_pred_locks_per_table),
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

bool SsiManager::HasPredicateOverlap(
    const SsiTxn& reader,
    const std::unordered_map<uint32_t, std::vector<std::string>>&
        written_keys_by_table,
    const std::unordered_set<uint32_t>& dropped_table_ids) {
  for (const auto& [table_id, written_keys] : written_keys_by_table) {
    const auto pred_it = reader.pred_locks.find(table_id);
    if (pred_it != reader.pred_locks.end() &&
        TablePredMatchesAnyWrite(pred_it->second, written_keys)) {
      return true;
    }
  }

  // Dropping a pre-existing committed table invalidates every active reader
  // that held ANY SIRead lock (point, range, or table-level) on that table.
  for (uint32_t dropped_tid : dropped_table_ids) {
    const auto pred_it = reader.pred_locks.find(dropped_tid);
    if (pred_it != reader.pred_locks.end()) {
      const TablePredLocks& pred = pred_it->second;
      if (pred.table_lock || !pred.point_keys.empty() || !pred.ranges.empty()) {
        return true;
      }
    }
  }
  return false;
}

void SsiManager::EraseTxnAndCleanEdgesLocked(State& state, uint64_t txn_id) {
  const auto it = state.txns.find(txn_id);
  if (it == state.txns.end()) {
    return;
  }

  for (uint64_t out_id : it->second.out_conflicts) {
    if (const auto peer_it = state.txns.find(out_id);
        peer_it != state.txns.end()) {
      peer_it->second.in_conflicts.erase(txn_id);
    }
  }

  for (uint64_t in_id : it->second.in_conflicts) {
    if (const auto peer_it = state.txns.find(in_id);
        peer_it != state.txns.end()) {
      peer_it->second.out_conflicts.erase(txn_id);
    }
  }

  state.txns.erase(it);
}

void SsiManager::CleanupCommittedLocked(State& state) {
  // Never prune committed records while any `READ ONLY DEFERRABLE` waiter is
  // inspecting or sleeping on a `wait_set` inside `AcquireSafeSnapshot`.
  if (state.active_deferrable_waiters > 0) {
    return;
  }

  // Compute the oldest active snapshot that can still participate in SSI. Any
  // committed transaction `C` with `C.finished_at_global_ts <=
  // min_active_read_ts` finished before every surviving active transaction
  // started, so no active transaction can ever race concurrently with `C` or
  // close a cycle back to `C`. When zero active non-exempt transactions remain
  // (`min_active_read_ts == UINT64_MAX`), every committed record is pruned.
  uint64_t min_active_read_ts = std::numeric_limits<uint64_t>::max();
  for (const auto& [id, txn] : state.txns) {
    (void)id;
    if (txn.state == SsiTxn::State::ACTIVE && !txn.safe_snapshot_exempt) {
      min_active_read_ts = std::min(min_active_read_ts, txn.read_ts);
    }
  }

  std::vector<uint64_t> to_prune;
  for (const auto& [id, txn] : state.txns) {
    if (txn.state != SsiTxn::State::COMMITTED) {
      continue;
    }
    if (min_active_read_ts == std::numeric_limits<uint64_t>::max() ||
        txn.finished_at_global_ts <= min_active_read_ts) {
      to_prune.push_back(id);
    }
  }

  // Surviving peers already retain scalar summaries (`min_committed_out_ts`
  // and `has_committed_rw_in_conflict`), so erasing pruned records and their
  // adjacency IDs preserves all dangerous-structure detection while freeing
  // all SIRead locks and write sets.
  for (uint64_t id : to_prune) {
    EraseTxnAndCleanEdgesLocked(state, id);
  }
}

void SsiManager::ClearPendingFieldsLocked(SsiTxn& txn) noexcept {
  txn.committing = false;
  txn.pending_commit_ts = 0;
  txn.pending_written_keys_by_table.clear();
  txn.pending_dropped_table_ids.clear();
  txn.pending_new_in_conflicts.clear();
  txn.pending_txns_to_doom.clear();
  txn.pending_min_committed_out_ts = std::numeric_limits<uint64_t>::max();
}

bool SsiManager::HasPendingEdgeToCommittingPeerLocked(
    const SsiTxn& reader, const SsiTxn& committing_writer) {
  if (std::find(committing_writer.pending_new_in_conflicts.begin(),
                committing_writer.pending_new_in_conflicts.end(),
                reader.txn_id) !=
      committing_writer.pending_new_in_conflicts.end()) {
    return true;
  }

  return !reader.safe_snapshot_exempt &&
         reader.read_ts < committing_writer.pending_commit_ts &&
         HasPredicateOverlap(reader,
                             committing_writer.pending_written_keys_by_table,
                             committing_writer.pending_dropped_table_ids);
}

uint64_t SsiManager::EffectiveMinOutTsLocked(const State& state,
                                             const SsiTxn& target) {
  // Combine already-COMMITTED outgoing conflicts (`min_committed_out_ts`),
  // outgoing conflicts captured at `target`'s own `ValidateCommit`
  // (`pending_min_committed_out_ts`), and any later same-batch `committing`
  // peer `Q` that has an incoming `target --rw--> Q` edge.
  uint64_t eff_out = std::min(target.min_committed_out_ts,
                              target.pending_min_committed_out_ts);

  for (const auto& [q_id, q] : state.txns) {
    if (q_id == target.txn_id || q.state != SsiTxn::State::ACTIVE ||
        !q.committing) {
      continue;
    }

    if (HasPendingEdgeToCommittingPeerLocked(target, q)) {
      eff_out = std::min(eff_out, q.pending_commit_ts);
    }
  }

  return eff_out;
}

void SsiManager::RegisterTxn(uint64_t txn_id, uint32_t session_pid,
                             uint64_t read_ts, bool declared_read_only,
                             bool deferrable) {
  std::lock_guard<std::mutex> lk(state_->mu);
  SsiTxn txn;
  txn.txn_id = txn_id;
  txn.session_pid = session_pid;
  txn.read_ts = read_ts;
  txn.declared_read_only = declared_read_only;
  txn.deferrable = deferrable;
  txn.state = SsiTxn::State::ACTIVE;
  state_->txns.insert_or_assign(txn_id, std::move(txn));
}

void SsiManager::RegisterTxnWithSnapshot(
    uint64_t txn_id, uint32_t session_pid, bool declared_read_only,
    bool deferrable, const std::function<uint64_t()>& sample_read_ts_fn) {
  // Hold `state_->mu` while invoking `sample_read_ts_fn` (`state_->mu ->
  // registry_->mu`) so `Begin` and `FinalizeCommit` serialize cleanly against
  // `global_ts_` publication without any snapshot-vs-retention window.
  std::lock_guard<std::mutex> lk(state_->mu);
  const uint64_t read_ts = sample_read_ts_fn ? sample_read_ts_fn() : 0;

  SsiTxn txn;
  txn.txn_id = txn_id;
  txn.session_pid = session_pid;
  txn.read_ts = read_ts;
  txn.declared_read_only = declared_read_only;
  txn.deferrable = deferrable;
  txn.state = SsiTxn::State::ACTIVE;
  state_->txns.insert_or_assign(txn_id, std::move(txn));
}

void SsiManager::UpdateTxnModes(
    uint64_t txn_id, bool declared_read_only, bool deferrable,
    const std::function<uint64_t()>* refresh_read_ts_fn) {
  bool should_notify = false;
  {
    std::lock_guard<std::mutex> lk(state_->mu);
    const auto it = state_->txns.find(txn_id);
    if (it == state_->txns.end() || it->second.state != SsiTxn::State::ACTIVE) {
      return;
    }

    const bool was_rw = !it->second.declared_read_only;
    it->second.declared_read_only = declared_read_only;
    it->second.deferrable = deferrable;

    // When switching `READ_ONLY -> READ_WRITE` before the first query, refresh
    // `read_ts` atomically under `state_->mu -> registry_->mu` so a transaction
    // skipped by a concurrent `DEFERRABLE` reader's `wait_set` at snapshot `S`
    // can never upgrade to `READ_WRITE` while holding a stale `read_ts < S`.
    if (refresh_read_ts_fn != nullptr && *refresh_read_ts_fn) {
      it->second.read_ts = (*refresh_read_ts_fn)();
    }

    should_notify = was_rw && declared_read_only;
  }

  // Wake `DEFERRABLE` readers strictly outside `state_->mu` when a transaction
  // becomes `READ_ONLY`.
  if (should_notify) {
    state_->cv.notify_all();
  }
}

Status SsiManager::CheckReadConflictsLocked(SsiTxn& reader, uint32_t table_id,
                                            std::string_view point_key,
                                            std::string_view range_start,
                                            std::string_view range_end,
                                            bool is_range) {
  const TablePredLocks& tl = reader.pred_locks[table_id];

  // Scan all COMMITTED read-write transactions whose commit happened strictly
  // after `reader`'s snapshot (`Tw.commit_ts > reader.read_ts`). Any matched
  // write proves `reader --rw--> Tw`.
  for (auto& [tw_id, tw] : state_->txns) {
    if (tw_id == reader.txn_id || tw.state != SsiTxn::State::COMMITTED ||
        IsReadOnly(tw) || tw.commit_ts <= reader.read_ts) {
      continue;
    }

    bool matched = (table_id != 0 && tw.dropped_table_ids.contains(table_id));
    if (!matched) {
      const auto wk_it = tw.written_keys_by_table.find(table_id);
      if (wk_it == tw.written_keys_by_table.end() || wk_it->second.empty()) {
        continue;
      }

      matched = tl.table_lock;
      if (!matched) {
        for (const std::string& wk : wk_it->second) {
          if (is_range) {
            if (wk >= range_start && (range_end.empty() || wk < range_end)) {
              matched = true;
              break;
            }
          } else {
            if (wk == point_key) {
              matched = true;
              break;
            }
          }
        }
      }
    }

    if (!matched) {
      continue;
    }

    reader.out_conflicts.insert(tw_id);
    reader.min_committed_out_ts =
        std::min(reader.min_committed_out_ts, tw.commit_ts);
    tw.in_conflicts.insert(reader.txn_id);

    // Immediate Pattern B check (`reader --rw--> Tw --rw--> T3` where both
    // `Tw` and `T3` are already committed):
    //   - A read-only `reader` with `reader.read_ts < Tw.min_committed_out_ts`
    //     cannot observe `T3`'s writes, so `(reader, T3)` cannot form a cycle.
    //   - Otherwise both pivots' outgoing targets are already committed, so
    //     `reader` must abort immediately (`40001`).
    if (tw.min_committed_out_ts != std::numeric_limits<uint64_t>::max()) {
      if (!(IsReadOnly(reader) && reader.read_ts < tw.min_committed_out_ts)) {
        reader.doomed = true;
        return SerializationFailureError();
      }
    }
  }

  return Status::Ok();
}

Status SsiManager::OnReadPoint(uint64_t txn_id, std::string_view logical_key) {
  std::lock_guard<std::mutex> lk(state_->mu);
  const auto it = state_->txns.find(txn_id);
  if (it == state_->txns.end() || it->second.state != SsiTxn::State::ACTIVE ||
      it->second.safe_snapshot_exempt) {
    return Status::Ok();
  }

  SsiTxn& reader = it->second;
  if (reader.doomed) {
    return SerializationFailureError();
  }

  const uint32_t table_id = DecodeKeyTableId(logical_key);
  TablePredLocks& tl = reader.pred_locks[table_id];

  // Record point SIRead lock and escalate per table once the threshold is hit.
  if (!tl.table_lock) {
    tl.point_keys.emplace(logical_key);
    if (tl.point_keys.size() + tl.ranges.size() >= max_pred_locks_per_table_) {
      tl.table_lock = true;
      tl.point_keys.clear();
      tl.ranges.clear();
    }
  }

  return CheckReadConflictsLocked(reader, table_id, logical_key,
                                  /*range_start=*/{}, /*range_end=*/{},
                                  /*is_range=*/false);
}

Status SsiManager::OnReadRange(uint64_t txn_id, std::string_view start_key,
                               std::string_view end_key) {
  std::lock_guard<std::mutex> lk(state_->mu);
  const auto it = state_->txns.find(txn_id);
  if (it == state_->txns.end() || it->second.state != SsiTxn::State::ACTIVE ||
      it->second.safe_snapshot_exempt) {
    return Status::Ok();
  }

  SsiTxn& reader = it->second;
  if (reader.doomed) {
    return SerializationFailureError();
  }

  // Empty half-open range `[start_key, end_key)` with `start_key >= end_key`
  // cannot match any key.
  if (!end_key.empty() && start_key >= end_key) {
    return Status::Ok();
  }

  const uint32_t table_id = DecodeKeyTableId(start_key);
  TablePredLocks& tl = reader.pred_locks[table_id];

  // Record half-open range SIRead lock (fast-pathing full-table scans directly
  // to `table_lock = true` and escalating per table at the lock threshold).
  if (!tl.table_lock) {
    if (IsFullTablePrefixRange(table_id, start_key, end_key)) {
      tl.table_lock = true;
      tl.point_keys.clear();
      tl.ranges.clear();
    } else {
      bool duplicate = false;
      for (const KeyRange& existing : tl.ranges) {
        if (existing.start == start_key && existing.end == end_key) {
          duplicate = true;
          break;
        }
      }

      if (!duplicate) {
        tl.ranges.push_back(
            KeyRange{std::string(start_key), std::string(end_key)});
        if (tl.point_keys.size() + tl.ranges.size() >=
            max_pred_locks_per_table_) {
          tl.table_lock = true;
          tl.point_keys.clear();
          tl.ranges.clear();
        }
      }
    }
  }

  return CheckReadConflictsLocked(reader, table_id, /*point_key=*/{},
                                  start_key, end_key, /*is_range=*/true);
}

Status SsiManager::OnReadOnlyCommit(uint64_t txn_id,
                                    uint64_t current_global_ts) {
  std::unique_lock<std::mutex> lk(state_->mu);
  const auto it = state_->txns.find(txn_id);
  if (it == state_->txns.end() || it->second.state != SsiTxn::State::ACTIVE ||
      it->second.safe_snapshot_exempt) {
    return Status::Ok();
  }

  SsiTxn& txn = it->second;
  if (txn.doomed) {
    EraseTxnAndCleanEdgesLocked(*state_, txn_id);
    CleanupCommittedLocked(*state_);
    lk.unlock();
    state_->cv.notify_all();
    return SerializationFailureError();
  }

  // Pattern B (`T --rw--> T2 --rw--> T3` where `T2` and `T3` are committed):
  // Since `T` is committing read-only, a cycle exists only if `T` could see
  // `T3`'s writes (`T3.commit_ts <= T.read_ts`, tracked via `T2`'s
  // `min_committed_out_ts`).
  for (uint64_t t2_id : txn.out_conflicts) {
    const auto t2_it = state_->txns.find(t2_id);
    if (t2_it == state_->txns.end()) {
      continue;
    }
    const SsiTxn& t2 = t2_it->second;
    if (t2.state == SsiTxn::State::COMMITTED &&
        t2.min_committed_out_ts != std::numeric_limits<uint64_t>::max() &&
        t2.min_committed_out_ts <= txn.read_ts) {
      EraseTxnAndCleanEdgesLocked(*state_, txn_id);
      CleanupCommittedLocked(*state_);
      lk.unlock();
      state_->cv.notify_all();
      return SerializationFailureError();
    }
  }

  // Close the `ValidateCommit -> WriteBatch -> FinalizeCommit` concurrency
  // window for read-only commits (which fast-path outside the commit pipeline):
  // if an active RW transaction `T2` has already passed `ValidateCommit`
  // (`T2.committing == true`) with an earlier committed or same-batch
  // `committing` out-conflict visible to `T` (`eff_out <= T.read_ts <
  // T2.pending_commit_ts`) and `T` SIRead-locked one of `T2`'s pending writes,
  // `T --rw--> T2 --rw--> T3` is already in flight and `T` must abort (`40001`).
  for (const auto& [t2_id, t2] : state_->txns) {
    if (t2_id == txn_id || t2.state != SsiTxn::State::ACTIVE ||
        !t2.committing) {
      continue;
    }

    const uint64_t eff_out = EffectiveMinOutTsLocked(*state_, t2);
    if (eff_out != std::numeric_limits<uint64_t>::max() &&
        eff_out <= txn.read_ts &&
        txn.read_ts < t2.pending_commit_ts &&
        HasPredicateOverlap(txn, t2.pending_written_keys_by_table,
                            t2.pending_dropped_table_ids)) {
      EraseTxnAndCleanEdgesLocked(*state_, txn_id);
      CleanupCommittedLocked(*state_);
      lk.unlock();
      state_->cv.notify_all();
      return SerializationFailureError();
    }
  }

  // Retain the committed read-only record (and its SIRead locks!) until
  // `CleanupCommittedLocked` proves no active `SERIALIZABLE` txn can overlap.
  txn.state = SsiTxn::State::COMMITTED;
  txn.committed_read_only = true;
  txn.finished_at_global_ts = std::max(current_global_ts, txn.read_ts);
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
    const std::unordered_set<uint32_t>& dropped_table_ids) {
  if (prepared == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SsiManager::ValidateCommit called with null prepared output");
  }
  prepared->new_in_conflicts.clear();
  prepared->txns_to_doom.clear();

  std::lock_guard<std::mutex> lk(state_->mu);
  const auto it = state_->txns.find(txn_id);
  if (it == state_->txns.end() || it->second.state != SsiTxn::State::ACTIVE) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SsiManager::ValidateCommit called on untracked or non-active txn");
  }
  if (it->second.safe_snapshot_exempt) {
    return Status::Ok();
  }

  SsiTxn& txn = it->second;

  // Step 0 (Pending Doom Check): Reject immediately (`40001`) if `txn` was
  // already doomed by a finalized Pattern C writer OR scheduled to be doomed
  // in `pending_txns_to_doom` by an earlier `committing` peer in the same
  // batch. Performing this before mutating anything keeps failed validations
  // strictly pure.
  if (txn.doomed) {
    return SerializationFailureError();
  }
  for (const auto& [p_id, p] : state_->txns) {
    if (p_id == txn_id || p.state != SsiTxn::State::ACTIVE || !p.committing) {
      continue;
    }
    if (std::find(p.pending_txns_to_doom.begin(),
                  p.pending_txns_to_doom.end(),
                  txn_id) != p.pending_txns_to_doom.end()) {
      return SerializationFailureError();
    }
  }

  // Compute `effective_committing_out_ids` and `effective_min_out_ts` for
  // `txn`. During group commit, earlier batch peers have passed
  // `ValidateCommit` (`committing == true`) without calling `FinalizeCommit`
  // yet, so `txn --rw--> P` is not yet materialized in `txn.out_conflicts` or
  // `txn.min_committed_out_ts`. Including those `committing` peers here maps
  // same-batch dependencies cleanly onto Cahill/PG 9.1 Patterns A and B.
  // Checking both `P.pending_new_in_conflicts` and `HasPredicateOverlap` also
  // catches readers that recorded an SIRead lock after `P.ValidateCommit()`.
  uint64_t effective_min_out_ts = txn.min_committed_out_ts;
  std::vector<uint64_t> effective_committing_out_ids;
  for (const auto& [p_id, p] : state_->txns) {
    if (p_id == txn_id || p.state != SsiTxn::State::ACTIVE || !p.committing) {
      continue;
    }

    if (HasPendingEdgeToCommittingPeerLocked(txn, p)) {
      effective_committing_out_ids.push_back(p_id);
      effective_min_out_ts =
          std::min(effective_min_out_ts, p.pending_commit_ts);
    }
  }

  // Step 1: Purely discover all new incoming `R --rw--> T` edges from any
  // non-aborted, non-exempt transaction `R` (including earlier same-batch
  // `committing` peers) whose snapshot preceded `candidate_commit_ts`.
  // Nothing in `state_->txns` is mutated here so `40001` leaves peers pure.
  for (const auto& [r_id, r_txn] : state_->txns) {
    if (r_id == txn_id || r_txn.state == SsiTxn::State::ABORTED ||
        r_txn.safe_snapshot_exempt || r_txn.read_ts >= candidate_commit_ts) {
      continue;
    }
    if (txn.in_conflicts.contains(r_id)) {
      continue;
    }
    if (HasPredicateOverlap(r_txn, written_keys_by_table, dropped_table_ids)) {
      prepared->new_in_conflicts.push_back(r_id);
    }
  }

  // Step 2 (Pattern A): `T1 --rw--> T --rw--> T3`, where `T` is the pivot and
  // `T3` is already COMMITTED or `committing` in the same batch (reflected by
  // `effective_min_out_ts`). Inspects BOTH `txn.in_conflicts` union
  // `prepared->new_in_conflicts` AND `txn.has_committed_rw_in_conflict`.
  // Same-batch 2-txn Write Skew (`T1 == T3`) and 3-txn Pattern A cycles abort
  // here cleanly, leaving earlier `committing` peers completely intact.
  if (effective_min_out_ts != std::numeric_limits<uint64_t>::max()) {
    if (txn.has_committed_rw_in_conflict) {
      return SerializationFailureError();
    }

    auto triggers_pattern_a = [&](uint64_t t1_id) -> bool {
      const auto t1_it = state_->txns.find(t1_id);
      if (t1_it == state_->txns.end() ||
          t1_it->second.state == SsiTxn::State::ABORTED) {
        return false;
      }
      const SsiTxn& t1 = t1_it->second;
      // Read-only `T1` that started strictly before `T3` committed cannot
      // observe `T3`'s writes and therefore cannot close a cycle.
      if (IsReadOnly(t1) && t1.read_ts < effective_min_out_ts) {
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

  // Step 3 (Pattern B): `T --rw--> T2 --rw--> T3`, checking BOTH already-
  // COMMITTED targets (`txn.out_conflicts`) AND same-batch `committing` peers
  // (`effective_committing_out_ids`). Because `T` is committing RW, any
  // committed or committing `T2` whose `EffectiveMinOutTsLocked` is non-empty
  // forms an already-validated dangerous structure, so `T` must abort (`40001`).
  for (uint64_t t2_id : txn.out_conflicts) {
    const auto t2_it = state_->txns.find(t2_id);
    if (t2_it == state_->txns.end()) {
      continue;
    }
    const SsiTxn& t2 = t2_it->second;
    if (t2.state == SsiTxn::State::COMMITTED &&
        EffectiveMinOutTsLocked(*state_, t2) !=
            std::numeric_limits<uint64_t>::max()) {
      return SerializationFailureError();
    }
  }

  for (uint64_t t2_id : effective_committing_out_ids) {
    const auto t2_it = state_->txns.find(t2_id);
    if (t2_it == state_->txns.end()) {
      continue;
    }
    const SsiTxn& t2 = t2_it->second;
    if (t2.state == SsiTxn::State::ACTIVE && t2.committing &&
        EffectiveMinOutTsLocked(*state_, t2) !=
            std::numeric_limits<uint64_t>::max()) {
      return SerializationFailureError();
    }
  }

  // Step 4 (Pattern C): `T1 --rw--> T2 --rw--> T`, where `T2` is already
  // COMMITTED or `committing` in the same batch and newly conflicted by `T`'s
  // writes. Inspects `t2.has_committed_rw_in_conflict`, `t2.in_conflicts`, and
  // (for `committing` peers) `t2.pending_new_in_conflicts` plus any late active
  // overlap against `t2`'s pending writes.
  auto handle_pattern_c_t1 = [&](uint64_t t1_id) -> bool {
    if (t1_id == txn_id) {
      return true;
    }
    const auto t1_it = state_->txns.find(t1_id);
    if (t1_it == state_->txns.end() ||
        t1_it->second.state == SsiTxn::State::ABORTED) {
      return true;
    }
    const SsiTxn& t1 = t1_it->second;

    // Read-only `T1` cannot participate in `T1 --rw--> T2 --rw--> T` because
    // `T` is committing after `T1` started (`T1.read_ts < candidate_commit_ts`).
    if (IsReadOnly(t1)) {
      return true;
    }

    // Both already-COMMITTED and already-validated same-batch `committing`
    // transactions cannot be doomed retroactively without rolling back an
    // accepted batch peer, so `T` must abort (`40001`).
    if (t1.state == SsiTxn::State::COMMITTED || t1.committing) {
      return false;
    }

    // `T1` is ACTIVE and not yet committing: let `T` validate cleanly and
    // record `T1` in `prepared->txns_to_doom` (which both rejects `T1` via Step 0
    // if `T1` later validates in this batch, and sets `T1.doomed` in
    // `FinalizeCommitLocked`).
    if (std::find(prepared->txns_to_doom.begin(),
                  prepared->txns_to_doom.end(),
                  t1_id) == prepared->txns_to_doom.end()) {
      prepared->txns_to_doom.push_back(t1_id);
    }
    return true;
  };

  for (uint64_t t2_id : prepared->new_in_conflicts) {
    const auto t2_it = state_->txns.find(t2_id);
    if (t2_it == state_->txns.end()) {
      continue;
    }
    const SsiTxn& t2 = t2_it->second;
    if (t2.state != SsiTxn::State::COMMITTED && !t2.committing) {
      continue;
    }

    // A pruned committed RW `T1` already set `t2.has_committed_rw_in_conflict`.
    if (t2.has_committed_rw_in_conflict) {
      return SerializationFailureError();
    }

    for (uint64_t t1_id : t2.in_conflicts) {
      if (!handle_pattern_c_t1(t1_id)) {
        return SerializationFailureError();
      }
    }

    if (t2.committing) {
      for (uint64_t t1_id : t2.pending_new_in_conflicts) {
        if (!handle_pattern_c_t1(t1_id)) {
          return SerializationFailureError();
        }
      }

      for (const auto& [r_id, r_txn] : state_->txns) {
        if (r_id == t2_id || r_id == txn_id ||
            r_txn.state == SsiTxn::State::ABORTED ||
            r_txn.safe_snapshot_exempt ||
            r_txn.read_ts >= t2.pending_commit_ts) {
          continue;
        }
        if (HasPredicateOverlap(r_txn, t2.pending_written_keys_by_table,
                                t2.pending_dropped_table_ids)) {
          if (!handle_pattern_c_t1(r_id)) {
            return SerializationFailureError();
          }
        }
      }
    }
  }

  // Validation passed: advertise pending commit state strictly AFTER all checks
  // succeed so concurrent `OnReadOnlyCommit` calls running during RocksDB
  // `WriteBatch` catch Fekete anomalies and later same-batch `ValidateCommit`
  // calls treat `txn` as logically committed, while any `40001` failure path
  // leaves `state_->txns` 100% unmutated.
  txn.committing = true;
  txn.pending_commit_ts = candidate_commit_ts;
  txn.pending_written_keys_by_table = written_keys_by_table;
  txn.pending_dropped_table_ids = dropped_table_ids;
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
    const std::unordered_set<uint32_t>& dropped_table_ids) {
  const auto it = state.txns.find(txn_id);
  if (it == state.txns.end() || it->second.state != SsiTxn::State::ACTIVE) {
    return;
  }

  SsiTxn& txn = it->second;

  auto link_in_conflict = [&](uint64_t r_id) {
    txn.in_conflicts.insert(r_id);
    if (const auto r_it = state.txns.find(r_id); r_it != state.txns.end()) {
      SsiTxn& reader = r_it->second;
      reader.out_conflicts.insert(txn_id);
      reader.min_committed_out_ts =
          std::min(reader.min_committed_out_ts, commit_ts);
      if (reader.state == SsiTxn::State::COMMITTED && !IsReadOnly(reader)) {
        txn.has_committed_rw_in_conflict = true;
      }
    }
  };

  for (uint64_t r_id : prepared.new_in_conflicts) {
    link_in_conflict(r_id);
  }

  // Reconcile any ACTIVE reader `R2` that recorded a conflicting SIRead lock in
  // the brief window while `WriteBatch` was executing between `ValidateCommit`
  // and `FinalizeCommit` (closing the two-phase edge-discovery gap).
  for (auto& [r_id, r_txn] : state.txns) {
    if (r_id == txn_id || r_txn.state != SsiTxn::State::ACTIVE ||
        r_txn.safe_snapshot_exempt || r_txn.read_ts >= commit_ts ||
        txn.in_conflicts.contains(r_id)) {
      continue;
    }
    if (HasPredicateOverlap(r_txn, written_keys_by_table, dropped_table_ids)) {
      link_in_conflict(r_id);
      if (txn.min_committed_out_ts != std::numeric_limits<uint64_t>::max() &&
          !(IsReadOnly(r_txn) && r_txn.read_ts < txn.min_committed_out_ts)) {
        r_txn.doomed = true;
      }
    }
  }

  // Since `txn` is committing as a read-write transaction, mark all outgoing
  // targets so `has_committed_rw_in_conflict` stays exact even if `txn` is
  // later pruned before its outgoing targets finish.
  for (uint64_t out_id : txn.out_conflicts) {
    if (const auto out_it = state.txns.find(out_id);
        out_it != state.txns.end()) {
      out_it->second.has_committed_rw_in_conflict = true;
    }
  }

  for (uint64_t doom_id : prepared.txns_to_doom) {
    if (const auto d_it = state.txns.find(doom_id);
        d_it != state.txns.end() &&
        d_it->second.state == SsiTxn::State::ACTIVE) {
      d_it->second.doomed = true;
    }
  }

  ClearPendingFieldsLocked(txn);
  txn.state = SsiTxn::State::COMMITTED;
  txn.committed_read_only = false;
  txn.commit_ts = commit_ts;
  txn.finished_at_global_ts = commit_ts;
  txn.written_keys_by_table = std::move(written_keys_by_table);
  txn.dropped_table_ids = dropped_table_ids;
}

void SsiManager::FinalizeCommit(
    uint64_t txn_id, uint64_t commit_ts,
    std::unordered_map<uint32_t, std::vector<std::string>>
        written_keys_by_table,
    const SsiPreparedCommit& prepared,
    const std::unordered_set<uint32_t>& dropped_table_ids) {
  std::unique_lock<std::mutex> lk(state_->mu);
  FinalizeCommitLocked(*state_, txn_id, commit_ts,
                       std::move(written_keys_by_table), prepared,
                       dropped_table_ids);
  CleanupCommittedLocked(*state_);

  lk.unlock();
  state_->cv.notify_all();
}

void SsiManager::FinalizeCommitBatch(std::vector<SsiBatchCommitItem> items) {
  if (items.empty()) {
    return;
  }

  // Finalize in ascending `commit_ts` order under a single `state_->mu` hold
  // so earlier transactions in the batch transition to `COMMITTED` and populate
  // their outgoing/incoming edge summaries before later batch members link
  // against them, and run `CleanupCommittedLocked` once at the end so no
  // batch member can be prematurely pruned mid-batch.
  std::stable_sort(
      items.begin(), items.end(),
      [](const SsiBatchCommitItem& a, const SsiBatchCommitItem& b) {
        return a.commit_ts < b.commit_ts;
      });

  std::unique_lock<std::mutex> lk(state_->mu);
  for (auto& item : items) {
    FinalizeCommitLocked(*state_, item.txn_id, item.commit_ts,
                         std::move(item.written_keys_by_table), item.prepared,
                         item.dropped_table_ids);
  }
  CleanupCommittedLocked(*state_);

  lk.unlock();
  state_->cv.notify_all();
}

void SsiManager::CancelPendingCommits(const std::vector<uint64_t>& txn_ids) {
  if (txn_ids.empty()) {
    return;
  }

  std::unique_lock<std::mutex> lk(state_->mu);
  bool removed_any = false;
  for (uint64_t txn_id : txn_ids) {
    const auto it = state_->txns.find(txn_id);
    if (it == state_->txns.end() ||
        it->second.state == SsiTxn::State::COMMITTED) {
      continue;
    }

    ClearPendingFieldsLocked(it->second);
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
  std::unique_lock<std::mutex> lk(state_->mu);
  const auto it = state_->txns.find(txn_id);
  if (it == state_->txns.end() ||
      it->second.state == SsiTxn::State::COMMITTED) {
    return;
  }

  ClearPendingFieldsLocked(it->second);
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

  // Register `ScopedWaitCancelCallback` strictly BEFORE locking `state_->mu` so
  // `SessionActivity::mu_` and `state_->mu` are never nested and wakeups can
  // never be lost between `CheckCancelled()` and `cv.wait()`. Notify strictly
  // outside `s->mu` after synchronizing on the mutex.
  ScopedWaitCancelCallback wait_guard(
      activity, [weak = std::weak_ptr<State>(state_)]() {
        if (auto s = weak.lock()) {
          {
            std::lock_guard<std::mutex> g(s->mu);
          }
          s->cv.notify_all();
        }
      });

  std::unique_lock<std::mutex> lk(state_->mu);
  if (activity != nullptr) {
    if (Status st = activity->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  if (const auto it = state_->txns.find(txn_id);
      it != state_->txns.end() && it->second.safe_snapshot_exempt) {
    return Status::Ok();
  }

  // RAII waiter pin guard keeps `active_deferrable_waiters > 0` while `lk` is
  // held across sleeps and wakeups so `CleanupCommittedLocked` cannot prune
  // committed `wait_set` peers before we inspect their `min_committed_out_ts`.
  // Declared AFTER `lk` so it destroys strictly BEFORE `lk` unlocks `state_->mu`.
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

    // Sample & pin candidate snapshot `S` atomically under `state_->mu ->
    // registry_->mu`. Any future RW transaction starting after we release
    // `state_->mu` will receive `read_ts >= S` and thus sees every transaction
    // visible at `S`, so only currently active RW transactions can ever develop
    // `W --rw--> T3` with `T3.commit_ts <= S`.
    const uint64_t candidate_s = pin_snapshot_fn ? pin_snapshot_fn() : 0;
    if (const auto self_it = state_->txns.find(txn_id);
        self_it != state_->txns.end()) {
      self_it->second.read_ts = candidate_s;
    }

    std::vector<uint64_t> wait_set;
    for (const auto& [other_id, other] : state_->txns) {
      if (other_id != txn_id && other.state == SsiTxn::State::ACTIVE &&
          !other.declared_read_only && !other.safe_snapshot_exempt) {
        wait_set.push_back(other_id);
      }
    }

    if (!wait_set.empty()) {
      auto wake_pred = [&]() {
        if (activity != nullptr && !activity->CheckCancelled().ok()) {
          return true;
        }
        for (uint64_t wid : wait_set) {
          const auto wit = state_->txns.find(wid);
          if (wit != state_->txns.end() &&
              wit->second.state == SsiTxn::State::ACTIVE &&
              !wit->second.declared_read_only &&
              !wit->second.safe_snapshot_exempt) {
            return false;
          }
        }
        return true;
      };

      while (!wake_pred()) {
        // Only construct `ScopedBlockingWait` after `wait_set` is non-empty
        // and `wake_pred()` confirms at least one RW peer is still active.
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

    // Error precedence: `57P01` / `57014` always wins upon waking.
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        pin_guard.ReleaseLocked();
        CleanupCommittedLocked(*state_);
        return st;
      }
    }

    // Check whether any waited-on RW transaction committed with an outgoing
    // `rw-antidependency` to a target `<= candidate_s`. If so, `candidate_s`
    // could allow a Fekete read-only anomaly, so retry with a newer snapshot.
    bool retry = false;
    for (uint64_t wid : wait_set) {
      const auto wit = state_->txns.find(wid);
      if (wit == state_->txns.end()) {
        continue;
      }
      const SsiTxn& waited = wit->second;
      if (waited.state == SsiTxn::State::COMMITTED &&
          !waited.committed_read_only && !waited.declared_read_only &&
          waited.min_committed_out_ts !=
              std::numeric_limits<uint64_t>::max() &&
          waited.min_committed_out_ts <= candidate_s) {
        retry = true;
        break;
      }
    }

    if (retry) {
      continue;
    }

    // Safe snapshot proven: mark exempt by removing from SSI tracking, release
    // the waiter pin guard, and prune any committed transactions now unneeded.
    EraseTxnAndCleanEdgesLocked(*state_, txn_id);
    pin_guard.ReleaseLocked();
    CleanupCommittedLocked(*state_);
    return Status::Ok();
  }
}

std::vector<SsiLockSnapshotEntry> SsiManager::Snapshot() const {
  std::vector<SsiLockSnapshotEntry> entries;
  {
    std::lock_guard<std::mutex> lk(state_->mu);
    for (const auto& [txn_id, txn] : state_->txns) {
      if (txn.state == SsiTxn::State::ABORTED || txn.safe_snapshot_exempt) {
        continue;
      }

      const uint32_t pid =
          (txn.state == SsiTxn::State::COMMITTED) ? 0u : txn.session_pid;

      for (const auto& [table_id, pred] : txn.pred_locks) {
        if (table_id == 0) {
          continue;
        }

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

  std::sort(entries.begin(), entries.end(),
            [](const SsiLockSnapshotEntry& a, const SsiLockSnapshotEntry& b) {
              return std::tie(a.txn_id, a.table_id, a.is_tuple_granularity) <
                     std::tie(b.txn_id, b.table_id, b.is_tuple_granularity);
            });

  return entries;
}

size_t SsiManager::TrackedTxnCount() const {
  std::lock_guard<std::mutex> lk(state_->mu);
  return state_->txns.size();
}

size_t SsiManager::DeferrableWaiterCount() const {
  std::lock_guard<std::mutex> lk(state_->mu);
  return state_->active_deferrable_waiters;
}

}  // namespace rocksql
