// =============================================================================
// txn/lock_manager.cpp — Striped 64-Shard Pessimistic Row & Metadata Lock Manager
// =============================================================================

#include "txn/lock_manager.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <utility>

#include "common/blocking_wait_scope.hpp"

namespace rocksql {
namespace {

// Adds `timeout_ms` (converted to nanoseconds) to `base_ns` with overflow
// saturation, reserving `0` strictly for "no deadline armed".
int64_t SaturatedAddNs(int64_t base_ns, uint64_t timeout_ms) noexcept {
  constexpr int64_t kMaxI64 = std::numeric_limits<int64_t>::max();
  const uint64_t timeout_ns =
      (timeout_ms > static_cast<uint64_t>(kMaxI64) / 1'000'000ULL)
          ? static_cast<uint64_t>(kMaxI64)
          : timeout_ms * 1'000'000ULL;
  const int64_t clamped_base = base_ns < 0 ? 0 : base_ns;
  if (clamped_base >= kMaxI64 ||
      timeout_ns >= static_cast<uint64_t>(kMaxI64 - clamped_base)) {
    return kMaxI64;
  }
  const int64_t result = clamped_base + static_cast<int64_t>(timeout_ns);
  return result <= 0 ? 1 : result;
}

// Returns the earlier of two positive deadlines, ignoring `0` (unarmed).
int64_t MinPositiveDeadline(int64_t a_ns, int64_t b_ns) noexcept {
  if (a_ns == 0) {
    return b_ns;
  }
  if (b_ns == 0) {
    return a_ns;
  }
  return a_ns < b_ns ? a_ns : b_ns;
}

// Tests whether `candidate` currently blocks `txn_id` requesting `mode` on
// `bucket` under the 6-mode symmetric conflict bitmask matrix (either as a
// conflicting holder or, for non-upgrades, as an earlier conflicting waiter).
bool IsCurrentBlocker(const auto& bucket, uint64_t txn_id, RowLockMode mode,
                      uint64_t candidate) noexcept {
  if (candidate == txn_id) {
    return false;
  }

  const uint8_t conflict_mask = LockConflictMask(mode);
  const bool is_holder = bucket.holders.contains(txn_id);

  if (const auto h_it = bucket.holders.find(candidate);
      h_it != bucket.holders.end()) {
    if ((h_it->second.mode_mask & conflict_mask) != 0) {
      return true;
    }
  }

  // Upgrade waiters (`is_holder == true`) are blocked ONLY by conflicting
  // holders — non-holder waiters queued ahead are waiting on our existing lock,
  // so treating them as blockers would create spurious WFG cycles.
  if (is_holder) {
    return false;
  }

  for (const auto& w : bucket.waiters) {
    if (w.txn_id == txn_id) {
      break;
    }
    if (w.txn_id == candidate &&
        (LockModeBit(w.requested_mode) & conflict_mask) != 0) {
      return true;
    }
  }

  return false;
}

}  // namespace

std::string LockManager::EncodeTableMdlKey(std::string_view norm_schema,
                                           std::string_view table_name) {
  // Leading '\0' separates MDL keys from `KeyCodec::kTablePrefix (0x01)` and
  // `KeyCodec::kIndexPrefix (0x02)` KV keys; embedded '\0' avoids delimiter
  // collisions between schema and table identifiers.
  std::string key;
  key.reserve(1 + 8 + norm_schema.size() + 1 + table_name.size());
  key.push_back('\0');
  key.append("mdl:tbl:");
  key.append(norm_schema);
  key.push_back('\0');
  key.append(table_name);
  return key;
}

std::string LockManager::EncodeIndexMdlKey(std::string_view norm_schema,
                                           std::string_view index_name) {
  std::string key;
  key.reserve(1 + 8 + norm_schema.size() + 1 + index_name.size());
  key.push_back('\0');
  key.append("mdl:idx:");
  key.append(norm_schema);
  key.push_back('\0');
  key.append(index_name);
  return key;
}

std::string LockManager::EncodeSequenceMdlKey(std::string_view norm_schema,
                                              std::string_view seq_name) {
  std::string key;
  key.reserve(1 + 8 + norm_schema.size() + 1 + seq_name.size());
  key.push_back('\0');
  key.append("mdl:seq:");
  key.append(norm_schema);
  key.push_back('\0');
  key.append(seq_name);
  return key;
}

std::string LockManager::EncodeTypeMdlKey(std::string_view norm_schema,
                                          std::string_view type_name) {
  std::string key;
  key.reserve(1 + 8 + norm_schema.size() + 1 + type_name.size());
  key.push_back('\0');
  key.append("mdl:typ:");
  key.append(norm_schema);
  key.push_back('\0');
  key.append(type_name);
  return key;
}

std::string LockManager::EncodeStatisticMdlKey(std::string_view norm_schema,
                                               std::string_view stat_name) {
  std::string key;
  key.reserve(1 + 8 + norm_schema.size() + 1 + stat_name.size());
  key.push_back('\0');
  key.append("mdl:stx:");
  key.append(norm_schema);
  key.push_back('\0');
  key.append(stat_name);
  return key;
}

std::string LockManager::EncodeSchemaMdlKey(std::string_view schema_name) {
  std::string key;
  key.reserve(1 + 8 + schema_name.size());
  key.push_back('\0');
  key.append("mdl:sch:");
  key.append(schema_name);
  return key;
}

std::string LockManager::EncodeTableDataLockKey(uint32_t table_id) {
  // Leading '\0' + "row:tbl:" + 4B big-endian `table_id` stays strictly
  // disjoint from `0x01`/`0x02` KV keys and `"\x00mdl:..."` MDL keys.
  std::string key;
  key.reserve(1 + 8 + 4);
  key.push_back('\0');
  key.append("row:tbl:");
  key.push_back(static_cast<char>((table_id >> 24) & 0xFFu));
  key.push_back(static_cast<char>((table_id >> 16) & 0xFFu));
  key.push_back(static_cast<char>((table_id >> 8) & 0xFFu));
  key.push_back(static_cast<char>(table_id & 0xFFu));
  return key;
}

bool LockManager::IsTableDataLockKey(std::string_view key) noexcept {
  constexpr std::string_view kPrefix("\0row:tbl:", 9);
  return key.size() == kPrefix.size() + 4 && key.starts_with(kPrefix);
}

LockManagerStats LockManager::GetStats() const noexcept {
  return LockManagerStats{
      .fast_path_acquires =
          state_->stat_fast_path_acquires.load(std::memory_order_relaxed),
      .fast_path_transfers =
          state_->stat_fast_path_transfers.load(std::memory_order_relaxed),
      .row_lock_count =
          state_->stat_row_lock_count.load(std::memory_order_relaxed),
      .row_lock_memory_bytes =
          state_->stat_row_lock_memory_bytes.load(std::memory_order_relaxed),
      .row_lock_escalations =
          state_->stat_row_lock_escalations.load(std::memory_order_relaxed),
      .row_lock_escalation_skips =
          state_->stat_row_lock_escalation_skips.load(
              std::memory_order_relaxed),
  };
}

bool LockManager::CanGrantLocked(const LockBucket& bucket, uint64_t txn_id,
                                 RowLockMode mode) {
  const auto held_it = bucket.holders.find(txn_id);
  const bool is_holder = (held_it != bucket.holders.end());
  if (is_holder &&
      (held_it->second.mode_mask & LockDominatedByMask(mode)) != 0) {
    // Re-entrant fast path: `txn_id` already holds `mode` or a dominating mode.
    return true;
  }

  // Conflict check against every OTHER active holder's mode bitmask.
  const uint8_t conflict_mask = LockConflictMask(mode);
  for (const auto& [holder_id, holder_info] : bucket.holders) {
    if (holder_id != txn_id && (holder_info.mode_mask & conflict_mask) != 0) {
      return false;
    }
  }

  // Existing-holder upgrades take priority ahead of queued non-holder waiters
  // so upgrading transactions can make progress and release their existing lock
  // rather than self-deadlocking behind waiters blocked on that same lock.
  if (is_holder) {
    return true;
  }

  // Conflict-aware fairness for fresh requesters: queue behind an earlier
  // waiter ONLY when that waiter's requested mode conflicts with `mode`.
  // Thus a queued `ShareRowExclusiveLock` (CREATE INDEX) or
  // `ShareUpdateExclusiveLock` (ANALYZE/CREATE STATISTICS) never stalls
  // incoming `AccessShareLock` (SELECT) readers, while a queued
  // `AccessExclusiveLock` (DROP/ALTER TABLE) still prevents reader starvation.
  for (const WaitEntry& w : bucket.waiters) {
    if (w.txn_id == txn_id) {
      break;
    }
    if ((LockModeBit(w.requested_mode) & conflict_mask) != 0) {
      return false;
    }
  }

  return true;
}

LockManager::TxnIdSet LockManager::ComputeDirectBlockersLocked(
    const LockBucket& bucket, uint64_t txn_id, RowLockMode mode) {
  TxnIdSet blockers;
  const uint8_t conflict_mask = LockConflictMask(mode);
  const bool is_holder = bucket.holders.contains(txn_id);

  for (const auto& [holder_id, holder_info] : bucket.holders) {
    if (holder_id != txn_id && (holder_info.mode_mask & conflict_mask) != 0) {
      blockers.insert(holder_id);
    }
  }

  // Non-upgrade requesters also record earlier conflicting waiters as direct
  // blockers so multi-hop FIFO deadlock cycles are detected immediately.
  if (!is_holder) {
    for (const WaitEntry& w : bucket.waiters) {
      if (w.txn_id == txn_id) {
        break;
      }
      if ((LockModeBit(w.requested_mode) & conflict_mask) != 0) {
        blockers.insert(w.txn_id);
      }
    }
  }

  return blockers;
}

bool LockManager::BlockersMatchLocked(const LockBucket& bucket, uint64_t txn_id,
                                      RowLockMode mode,
                                      const TxnIdSet& recorded) {
  const uint8_t conflict_mask = LockConflictMask(mode);
  const bool is_holder = bucket.holders.contains(txn_id);

  // Verify A subset-of B (every current blocker is present in stack-local
  // `recorded`) with zero heap allocations inside `cv.wait` predicates.
  for (const auto& [holder_id, holder_info] : bucket.holders) {
    if (holder_id != txn_id && (holder_info.mode_mask & conflict_mask) != 0 &&
        !recorded.contains(holder_id)) {
      return false;
    }
  }

  if (!is_holder) {
    for (const WaitEntry& w : bucket.waiters) {
      if (w.txn_id == txn_id) {
        break;
      }
      if ((LockModeBit(w.requested_mode) & conflict_mask) != 0 &&
          !recorded.contains(w.txn_id)) {
        return false;
      }
    }
  }

  // Verify B subset-of A (no stale blocker remains in `recorded`).
  for (uint64_t rec_id : recorded) {
    if (!IsCurrentBlocker(bucket, txn_id, mode, rec_id)) {
      return false;
    }
  }

  return true;
}

bool LockManager::HasCycleLocked(const State& state, uint64_t start_waiter,
                                 const TxnIdSet& direct_blockers) {
  if (direct_blockers.empty()) {
    return false;
  }

  // Iterative DFS over `state.wait_for` (caller holds `state.wfg_mu`): adding
  // edges `start_waiter -> b` creates a cycle iff `start_waiter` is reachable
  // from at least one `b` in `direct_blockers`.
  std::vector<uint64_t> stack;
  TxnIdSet visited;
  stack.reserve(direct_blockers.size());

  for (uint64_t blocker : direct_blockers) {
    if (blocker == start_waiter) {
      return true;
    }
    if (visited.insert(blocker).second) {
      stack.push_back(blocker);
    }
  }

  while (!stack.empty()) {
    const uint64_t curr = stack.back();
    stack.pop_back();

    const auto it = state.wait_for.find(curr);
    if (it == state.wait_for.end()) {
      continue;
    }

    for (uint64_t next : it->second) {
      if (next == start_waiter) {
        return true;
      }
      if (visited.insert(next).second) {
        stack.push_back(next);
      }
    }
  }

  return false;
}

bool LockManager::GrantLockLocked(TxnShard& txn_shard, LockBucket& bucket,
                                  uint64_t txn_id, uint32_t session_pid,
                                  uint32_t table_id, LockResourceKind kind,
                                  std::string_view logical_key,
                                  RowLockMode mode) {
  if (bucket.holders.empty() && bucket.waiters.empty()) {
    bucket.kind = kind;
    bucket.table_id = table_id;
  } else if (bucket.table_id == 0 && table_id != 0) {
    // Refresh placeholder OID `0` once a statement with a resolved table ID
    // grants on this bucket so `pg_locks` reports the real `pg_class.oid`.
    bucket.table_id = table_id;
  }

  const uint8_t req_bit = LockModeBit(mode);
  const auto prev_it = bucket.holders.find(txn_id);
  if (prev_it != bucket.holders.end()) {
    if (prev_it->second.session_pid == 0 && session_pid != 0) {
      prev_it->second.session_pid = session_pid;
    }
    if ((prev_it->second.mode_mask & LockDominatedByMask(mode)) != 0) {
      // Re-entrant acquisition: already holds `mode` or a dominating mode, so
      // emit no undo entry and refresh `txn_state.session_pid` if needed.
      if (session_pid != 0) {
        if (const auto t_it = txn_shard.txns.find(txn_id);
            t_it != txn_shard.txns.end() && t_it->second.session_pid == 0) {
          t_it->second.session_pid = session_pid;
        }
      }
      return false;
    }
  }

  uint8_t prev_mask = 0;
  uint8_t new_mask = req_bit;
  if (prev_it != bucket.holders.end()) {
    prev_mask = prev_it->second.mode_mask;
    new_mask = static_cast<uint8_t>(prev_mask | req_bit);
    prev_it->second.mode_mask = new_mask;
    if (session_pid != 0) {
      prev_it->second.session_pid = session_pid;
    }
  } else {
    bucket.holders.emplace(txn_id, HolderInfo{new_mask, session_pid});
  }

  TxnLockState& txn_state = txn_shard.txns[txn_id];
  if (session_pid != 0) {
    txn_state.session_pid = session_pid;
  }

  const auto held_it = txn_state.held_locks.find(logical_key);
  if (held_it != txn_state.held_locks.end()) {
    held_it->second = new_mask;
  } else {
    txn_state.held_locks.emplace(std::string(logical_key), new_mask);
  }

  txn_state.undo_log.push_back(
      LockUndoEntry{std::string(logical_key), prev_mask});

  // Return `true` iff an existing holder expanded its mode bitmask while other
  // transactions are queued on this bucket (e.g. `ACCESS_SHARE -> ROW_EXCLUSIVE`
  // while a `SHARE_LOCK` waiter is queued), so the caller refreshes WFG edges
  // for queued waiters and prevents missed dynamic upgrade cycles.
  return (prev_mask != 0 && new_mask != prev_mask && !bucket.waiters.empty());
}

void LockManager::RefreshBucketWaitersWfgLocked(State& state,
                                                const LockBucket& bucket) {
  for (const WaitEntry& w : bucket.waiters) {
    state.wait_for[w.txn_id] =
        ComputeDirectBlockersLocked(bucket, w.txn_id, w.requested_mode);
  }
}

void LockManager::RefreshWfgAndNotifyContended(
    std::vector<ContendedKeyRef> contended_keys) const {
  if (contended_keys.empty()) {
    return;
  }

  // Sort by ascending `shard_idx` so `KeyShard` acquisitions strictly obey
  // `wfg_mu` (L0) -> `KeyShard` (L2) without ever nesting two `KeyShard`s.
  std::sort(contended_keys.begin(), contended_keys.end(),
            [](const ContendedKeyRef& a, const ContendedKeyRef& b) {
              if (a.shard_idx != b.shard_idx) {
                return a.shard_idx < b.shard_idx;
              }
              return a.key < b.key;
            });

  std::vector<size_t> shards_to_notify;
  shards_to_notify.reserve(contended_keys.size());

  {
    std::lock_guard<std::mutex> wfg_lock(state_->wfg_mu);
    size_t i = 0;
    while (i < contended_keys.size()) {
      const size_t shard_idx = contended_keys[i].shard_idx;
      shards_to_notify.push_back(shard_idx);

      KeyShard& key_shard = state_->key_shards[shard_idx];
      std::lock_guard<std::mutex> key_lock(key_shard.mu);
      while (i < contended_keys.size() &&
             contended_keys[i].shard_idx == shard_idx) {
        if (const auto b_it = key_shard.table.find(contended_keys[i].key);
            b_it != key_shard.table.end() && !b_it->second.waiters.empty()) {
          RefreshBucketWaitersWfgLocked(*state_, b_it->second);
        }
        ++i;
      }
    }
  }

  // Wake ONLY the exact key shards that had waiting transactions, strictly
  // outside all mutexes to eliminate global thundering herd.
  for (size_t shard_idx : shards_to_notify) {
    state_->key_shards[shard_idx].cv.notify_all();
  }
}

void LockManager::UndoEntryLocked(
    State& state, TxnLockState& txn, uint64_t txn_id,
    const LockUndoEntry& entry, std::vector<ContendedKeyRef>* contended_keys) {
  const size_t shard_idx = KeyShardIndex(entry.key);
  KeyShard& key_shard = state.key_shards[shard_idx];

  if (entry.prev_mask != 0) {
    // Downgrade an upgraded lock back to `entry.prev_mask` (e.g.,
    // `ACCESS_EXCLUSIVE -> ACCESS_SHARE` or `SHARE_ROW_EXCLUSIVE ->
    // ROW_EXCLUSIVE`), notifying queued waiters iff at least one mode bit was
    // actually dropped.
    const auto held_it = txn.held_locks.find(entry.key);
    const uint8_t old_mask =
        (held_it != txn.held_locks.end()) ? held_it->second : 0;
    txn.held_locks[entry.key] = entry.prev_mask;

    std::lock_guard<std::mutex> key_lock(key_shard.mu);
    if (const auto bucket_it = key_shard.table.find(entry.key);
        bucket_it != key_shard.table.end()) {
      if (const auto h_it = bucket_it->second.holders.find(txn_id);
          h_it != bucket_it->second.holders.end()) {
        h_it->second.mode_mask = entry.prev_mask;
      }
      if ((old_mask & static_cast<uint8_t>(~entry.prev_mask)) != 0 &&
          !bucket_it->second.waiters.empty()) {
        contended_keys->push_back(ContendedKeyRef{entry.key, shard_idx});
      }
    }
    return;
  }

  // Newly acquired lock: release completely and prune empty bucket.
  txn.held_locks.erase(entry.key);

  std::lock_guard<std::mutex> key_lock(key_shard.mu);
  if (const auto bucket_it = key_shard.table.find(entry.key);
      bucket_it != key_shard.table.end()) {
    bucket_it->second.holders.erase(txn_id);
    if (!bucket_it->second.waiters.empty()) {
      contended_keys->push_back(ContendedKeyRef{entry.key, shard_idx});
    } else if (bucket_it->second.holders.empty()) {
      key_shard.table.erase(bucket_it);
    }
  }
}

Result<LockAcquireOutcome> LockManager::Acquire(
    uint64_t txn_id, uint32_t session_pid, uint32_t table_id,
    std::string_view logical_key, RowLockMode mode, LockWaitPolicy wait_policy,
    SessionActivity* activity, uint64_t lock_timeout_ms,
    LockResourceKind kind) {
  const size_t txn_shard_idx = TxnShardIndex(txn_id);
  const size_t key_shard_idx = KeyShardIndex(logical_key);
  TxnShard& txn_shard = state_->txn_shards[txn_shard_idx];
  KeyShard& key_shard = state_->key_shards[key_shard_idx];

  // ---------------------------------------------------------------------------
  // Phase 1: Lock-Free-of-WFG Hot Path (`TxnShard` L1 -> `KeyShard` L2 ONLY)
  // ---------------------------------------------------------------------------
  bool hot_upgrade_with_waiters = false;
  {
    std::lock_guard<std::mutex> txn_lock(txn_shard.mu);
    std::lock_guard<std::mutex> key_lock(key_shard.mu);

    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    auto bucket_it = key_shard.table.find(logical_key);
    if (bucket_it == key_shard.table.end()) {
      auto [inserted_it, inserted] = key_shard.table.emplace(
          std::string(logical_key), LockBucket{table_id, kind, {}, {}});
      (void)inserted;
      (void)GrantLockLocked(txn_shard, inserted_it->second, txn_id, session_pid,
                            table_id, kind, logical_key, mode);
      return LockAcquireOutcome::ACQUIRED;
    }

    if (CanGrantLocked(bucket_it->second, txn_id, mode)) {
      hot_upgrade_with_waiters =
          GrantLockLocked(txn_shard, bucket_it->second, txn_id, session_pid,
                          table_id, kind, logical_key, mode);
      if (!hot_upgrade_with_waiters) {
        return LockAcquireOutcome::ACQUIRED;
      }
    } else {
      // Lock is contended: honor NOWAIT / SKIP_LOCKED without ever touching
      // `wfg_mu` or `SessionActivity::mu_`.
      if (wait_policy == LockWaitPolicy::NOWAIT) {
        return Status::Error(SqlState::LOCK_NOT_AVAILABLE,
                             "could not obtain lock on row");
      }
      if (wait_policy == LockWaitPolicy::SKIP_LOCKED) {
        return LockAcquireOutcome::SKIPPED;
      }
    }
  }

  // If a 6-mode holder upgrade succeeded while other transactions were waiting
  // on this key, refresh their WFG blocker sets and wake the shard CV strictly
  // after releasing L1 & L2 so dynamic cross-shard cycles cannot be missed.
  if (hot_upgrade_with_waiters) {
    RefreshWfgAndNotifyContended(
        {ContendedKeyRef{std::string(logical_key), key_shard_idx}});
    return LockAcquireOutcome::ACQUIRED;
  }

  // ---------------------------------------------------------------------------
  // Phase 2: Cold Blocking Wait (`wfg_mu` L0 -> `TxnShard` L1 -> `KeyShard` L2)
  // ---------------------------------------------------------------------------
  // Arm `lock_timeout` once before sleeping and register
  // `ScopedWaitCancelCallback` STRICTLY OUTSIDE all internal mutexes so
  // `SessionActivity::mu_` and `KeyShard::mu` are never nested, and wake only
  // the single target key shard on cancel/terminate.
  const int64_t lock_deadline_ns =
      (lock_timeout_ms > 0) ? SaturatedAddNs(NowSteadyNs(), lock_timeout_ms)
                            : 0;
  const int64_t wait_start_pg_usecs = CurrentPgTimestampUsecs();

  ScopedWaitCancelCallback wait_guard(
      activity, [weak = std::weak_ptr<State>(state_), key_shard_idx]() {
        if (auto s = weak.lock()) {
          KeyShard& shard = s->key_shards[key_shard_idx];
          {
            std::lock_guard<std::mutex> g(shard.mu);
          }
          shard.cv.notify_all();
        }
      });

  // Stack-local copy of this waiter's recorded direct blockers so `wake_pred`
  // (which holds ONLY `key_lock`) NEVER reads `state_->wait_for` (eliminating
  // cross-shard data races on `state_->wait_for`).
  TxnIdSet recorded_blockers;

  std::unique_lock<std::mutex> wfg_lock(state_->wfg_mu);
  std::unique_lock<std::mutex> txn_lock(txn_shard.mu);
  std::unique_lock<std::mutex> key_lock(key_shard.mu);

  if (activity != nullptr) {
    if (Status st = activity->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  // Re-check availability after acquiring full L0 -> L1 -> L2 order (holder
  // may have released while `wait_guard` was installed).
  auto initial_it = key_shard.table.find(logical_key);
  if (initial_it == key_shard.table.end()) {
    auto [inserted_it, inserted] = key_shard.table.emplace(
        std::string(logical_key), LockBucket{table_id, kind, {}, {}});
    (void)inserted;
    (void)GrantLockLocked(txn_shard, inserted_it->second, txn_id, session_pid,
                          table_id, kind, logical_key, mode);
    return LockAcquireOutcome::ACQUIRED;
  }

  if (CanGrantLocked(initial_it->second, txn_id, mode)) {
    const bool expanded =
        GrantLockLocked(txn_shard, initial_it->second, txn_id, session_pid,
                        table_id, kind, logical_key, mode);
    if (expanded) {
      RefreshBucketWaitersWfgLocked(*state_, initial_it->second);
    }
    key_lock.unlock();
    txn_lock.unlock();
    wfg_lock.unlock();
    if (expanded) {
      key_shard.cv.notify_all();
    }
    return LockAcquireOutcome::ACQUIRED;
  }

  recorded_blockers =
      ComputeDirectBlockersLocked(initial_it->second, txn_id, mode);
  if (HasCycleLocked(*state_, txn_id, recorded_blockers)) {
    return Status::Error(SqlState::DEADLOCK_DETECTED, "deadlock detected");
  }

  if (lock_deadline_ns != 0 && NowSteadyNs() >= lock_deadline_ns) {
    return Status::Error(SqlState::LOCK_NOT_AVAILABLE,
                         "canceling statement due to lock timeout");
  }

  initial_it->second.waiters.push_back(
      WaitEntry{txn_id, session_pid, mode, wait_start_pg_usecs});
  state_->wait_for[txn_id] = recorded_blockers;

  TxnLockState& wait_txn = txn_shard.txns[txn_id];
  if (session_pid != 0) {
    wait_txn.session_pid = session_pid;
  }
  wait_txn.waiting_key.assign(logical_key);
  wait_txn.waiting_mode = mode;

  // Removes this waiter cleanly on error exit (caller holds L0, L1, L2),
  // refreshes WFG edges for any remaining waiters on this bucket, prunes empty
  // buckets / idle `TxnLockState`, and sets `*need_notify_others = true` when
  // remaining waiters may now be unblocked.
  auto cleanup_waiter_locked = [&](bool* need_notify_others) {
    *need_notify_others = false;
    state_->wait_for.erase(txn_id);

    if (const auto txn_it = txn_shard.txns.find(txn_id);
        txn_it != txn_shard.txns.end()) {
      txn_it->second.waiting_key.clear();
      if (txn_it->second.held_locks.empty() &&
          txn_it->second.savepoint_undo_marks.empty() &&
          txn_it->second.undo_log.empty()) {
        txn_shard.txns.erase(txn_it);
      }
    }

    const auto it = key_shard.table.find(logical_key);
    if (it == key_shard.table.end()) {
      return;
    }

    auto& waiters = it->second.waiters;
    std::erase_if(waiters,
                  [&](const WaitEntry& w) { return w.txn_id == txn_id; });

    if (it->second.holders.empty() && waiters.empty()) {
      key_shard.table.erase(it);
    } else if (!waiters.empty()) {
      RefreshBucketWaitersWfgLocked(*state_, it->second);
      *need_notify_others = true;
    }
  };

  // Release L1 and L0 while keeping ONLY `key_lock` (L2) across the CV sleep.
  txn_lock.unlock();
  wfg_lock.unlock();

  while (true) {
    const int64_t stmt_deadline_ns =
        activity != nullptr ? activity->StatementDeadlineNs() : 0;
    const int64_t wait_deadline_ns =
        MinPositiveDeadline(lock_deadline_ns, stmt_deadline_ns);

    auto wake_pred = [&]() {
      if (activity != nullptr && !activity->CheckCancelled().ok()) {
        return true;
      }
      if (lock_deadline_ns != 0 && NowSteadyNs() >= lock_deadline_ns) {
        return true;
      }

      const auto cur_it = key_shard.table.find(logical_key);
      if (cur_it == key_shard.table.end() ||
          CanGrantLocked(cur_it->second, txn_id, mode)) {
        return true;
      }

      // Compare live bucket blockers against stack-local `recorded_blockers`
      // without touching `state_->wait_for` under `key_lock` alone.
      if (!BlockersMatchLocked(cur_it->second, txn_id, mode,
                               recorded_blockers)) {
        return true;
      }
      return false;
    };

    // Notify `CooperativeScheduler` and publish live `pg_stat_activity` wait
    // events (`Lock/tuple` vs `Lock/relation`) strictly around actual
    // condition-variable sleeps.
    if (!wake_pred()) {
      const bool is_mdl = (kind != LockResourceKind::TUPLE);
      ScopedWaitEvent wait_event(activity, "Lock",
                                 is_mdl ? "relation" : "tuple");
      ScopedBlockingWait blocking_wait;
      if (wait_deadline_ns == 0) {
        key_shard.cv.wait(key_lock, wake_pred);
      } else {
        const auto deadline_tp = std::chrono::steady_clock::time_point(
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::nanoseconds(wait_deadline_ns)));
        key_shard.cv.wait_until(key_lock, deadline_tp, wake_pred);
      }
    }

    // Drop `key_lock` (L2) and re-acquire in strict DAG order L0 -> L1 -> L2
    // to finalize grant, abort, or WFG update atomically.
    key_lock.unlock();
    wfg_lock.lock();
    txn_lock.lock();
    key_lock.lock();

    // Error precedence 1: cancellation, statement_timeout, or termination
    // (`57P01` > `57014`) always wins over grant availability & `lock_timeout`.
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        bool notify = false;
        cleanup_waiter_locked(&notify);
        key_lock.unlock();
        txn_lock.unlock();
        wfg_lock.unlock();
        if (notify) {
          key_shard.cv.notify_all();
        }
        return st;
      }
    }

    const auto it = key_shard.table.find(logical_key);
    if (it == key_shard.table.end()) {
      state_->wait_for.erase(txn_id);
      if (const auto txn_it = txn_shard.txns.find(txn_id);
          txn_it != txn_shard.txns.end()) {
        txn_it->second.waiting_key.clear();
      }
      auto [inserted_it, inserted] = key_shard.table.emplace(
          std::string(logical_key), LockBucket{table_id, kind, {}, {}});
      (void)inserted;
      (void)GrantLockLocked(txn_shard, inserted_it->second, txn_id, session_pid,
                            table_id, kind, logical_key, mode);
      return LockAcquireOutcome::ACQUIRED;
    }

    if (CanGrantLocked(it->second, txn_id, mode)) {
      std::erase_if(it->second.waiters,
                    [&](const WaitEntry& w) { return w.txn_id == txn_id; });
      state_->wait_for.erase(txn_id);
      if (const auto txn_it = txn_shard.txns.find(txn_id);
          txn_it != txn_shard.txns.end()) {
        txn_it->second.waiting_key.clear();
      }
      (void)GrantLockLocked(txn_shard, it->second, txn_id, session_pid,
                            table_id, kind, logical_key, mode);

      const bool notify_others = !it->second.waiters.empty();
      if (notify_others) {
        RefreshBucketWaitersWfgLocked(*state_, it->second);
      }
      key_lock.unlock();
      txn_lock.unlock();
      wfg_lock.unlock();
      if (notify_others) {
        key_shard.cv.notify_all();
      }
      return LockAcquireOutcome::ACQUIRED;
    }

    // Error precedence 2: `lock_timeout` (`55P03`).
    if (lock_deadline_ns != 0 && NowSteadyNs() >= lock_deadline_ns) {
      bool notify = false;
      cleanup_waiter_locked(&notify);
      key_lock.unlock();
      txn_lock.unlock();
      wfg_lock.unlock();
      if (notify) {
        key_shard.cv.notify_all();
      }
      return Status::Error(SqlState::LOCK_NOT_AVAILABLE,
                           "canceling statement due to lock timeout");
    }

    // Still blocked: recompute direct blockers and check for dynamic cycles.
    recorded_blockers = ComputeDirectBlockersLocked(it->second, txn_id, mode);
    if (HasCycleLocked(*state_, txn_id, recorded_blockers)) {
      bool notify = false;
      cleanup_waiter_locked(&notify);
      key_lock.unlock();
      txn_lock.unlock();
      wfg_lock.unlock();
      if (notify) {
        key_shard.cv.notify_all();
      }
      return Status::Error(SqlState::DEADLOCK_DETECTED, "deadlock detected");
    }
    state_->wait_for[txn_id] = recorded_blockers;

    // Release L1 & L0 while keeping `key_lock` (L2) for the next wait round.
    txn_lock.unlock();
    wfg_lock.unlock();
  }
}

void LockManager::CommitStatement(uint64_t txn_id) {
  TxnShard& txn_shard = state_->txn_shards[TxnShardIndex(txn_id)];
  std::lock_guard<std::mutex> lk(txn_shard.mu);

  const auto it = txn_shard.txns.find(txn_id);
  if (it == txn_shard.txns.end()) {
    return;
  }

  TxnLockState& txn = it->second;
  if (txn.savepoint_undo_marks.empty()) {
    // Zero-growth fast path when no savepoints are active: earlier statement
    // locks remain in `held_locks` until `ReleaseAll()`.
    txn.undo_log.clear();
    txn.stmt_undo_mark = 0;
  } else {
    txn.stmt_undo_mark = txn.undo_log.size();
  }
}

void LockManager::RollbackToUndoMarkLocked(
    State& state, TxnShard& txn_shard, uint64_t txn_id, size_t mark,
    std::vector<ContendedKeyRef>* contended_keys) {
  const auto it = txn_shard.txns.find(txn_id);
  if (it == txn_shard.txns.end()) {
    return;
  }

  TxnLockState& txn = it->second;
  // Never unwind past `stmt_undo_mark` so locks owned by earlier committed
  // statements or outer savepoints remain strictly protected.
  const size_t effective_mark = std::max(mark, txn.stmt_undo_mark);
  while (txn.undo_log.size() > effective_mark) {
    LockUndoEntry rec = std::move(txn.undo_log.back());
    txn.undo_log.pop_back();
    UndoEntryLocked(state, txn, txn_id, rec, contended_keys);
  }

  if (txn.held_locks.empty() && txn.savepoint_undo_marks.empty() &&
      txn.undo_log.empty()) {
    txn_shard.txns.erase(it);
  }
}

void LockManager::RollbackStatement(uint64_t txn_id) {
  std::vector<ContendedKeyRef> contended_keys;
  {
    TxnShard& txn_shard = state_->txn_shards[TxnShardIndex(txn_id)];
    std::lock_guard<std::mutex> lk(txn_shard.mu);
    RollbackToUndoMarkLocked(*state_, txn_shard, txn_id, /*mark=*/0,
                             &contended_keys);
  }

  RefreshWfgAndNotifyContended(std::move(contended_keys));
}

void LockManager::Savepoint(uint64_t txn_id) {
  TxnShard& txn_shard = state_->txn_shards[TxnShardIndex(txn_id)];
  std::lock_guard<std::mutex> lk(txn_shard.mu);

  // Always create `TxnLockState` so `savepoint_undo_marks` stays in 1:1
  // index lockstep with `TxnWriteBuffer::savepoints_`, even before any lock
  // has been acquired.
  TxnLockState& txn = txn_shard.txns[txn_id];
  txn.savepoint_undo_marks.push_back(txn.undo_log.size());
}

void LockManager::RollbackToSavepoint(uint64_t txn_id, size_t target_depth) {
  std::vector<ContendedKeyRef> contended_keys;
  {
    TxnShard& txn_shard = state_->txn_shards[TxnShardIndex(txn_id)];
    std::lock_guard<std::mutex> lk(txn_shard.mu);

    const auto it = txn_shard.txns.find(txn_id);
    if (it == txn_shard.txns.end() ||
        target_depth >= it->second.savepoint_undo_marks.size()) {
      return;
    }

    TxnLockState& txn = it->second;
    const size_t target_pos = txn.savepoint_undo_marks[target_depth];
    while (txn.undo_log.size() > target_pos) {
      LockUndoEntry rec = std::move(txn.undo_log.back());
      txn.undo_log.pop_back();
      UndoEntryLocked(*state_, txn, txn_id, rec, &contended_keys);
    }

    // PostgreSQL semantics: keep the target savepoint active for subsequent
    // rollbacks while destroying any inner savepoints created after it.
    txn.savepoint_undo_marks.resize(target_depth + 1);
    txn.stmt_undo_mark = txn.undo_log.size();
  }

  RefreshWfgAndNotifyContended(std::move(contended_keys));
}

void LockManager::ReleaseSavepoint(uint64_t txn_id, size_t target_depth) {
  TxnShard& txn_shard = state_->txn_shards[TxnShardIndex(txn_id)];
  std::lock_guard<std::mutex> lk(txn_shard.mu);

  const auto it = txn_shard.txns.find(txn_id);
  if (it == txn_shard.txns.end() ||
      target_depth >= it->second.savepoint_undo_marks.size()) {
    return;
  }

  TxnLockState& txn = it->second;
  txn.savepoint_undo_marks.resize(target_depth);
  if (txn.savepoint_undo_marks.empty() &&
      txn.undo_log.size() == txn.stmt_undo_mark) {
    txn.undo_log.clear();
    txn.stmt_undo_mark = 0;
  }
  if (txn.held_locks.empty() && txn.savepoint_undo_marks.empty() &&
      txn.undo_log.empty()) {
    txn_shard.txns.erase(it);
  }
}

void LockManager::RollbackUncommittedLock(uint64_t txn_id,
                                          std::string_view logical_key) {
  std::vector<ContendedKeyRef> contended_keys;
  {
    TxnShard& txn_shard = state_->txn_shards[TxnShardIndex(txn_id)];
    std::lock_guard<std::mutex> lk(txn_shard.mu);

    const auto it = txn_shard.txns.find(txn_id);
    if (it == txn_shard.txns.end()) {
      return;
    }

    TxnLockState& txn = it->second;
    if (!txn.undo_log.empty() && txn.undo_log.size() > txn.stmt_undo_mark &&
        txn.undo_log.back().key == logical_key) {
      LockUndoEntry rec = std::move(txn.undo_log.back());
      txn.undo_log.pop_back();
      UndoEntryLocked(*state_, txn, txn_id, rec, &contended_keys);
      if (txn.held_locks.empty() && txn.savepoint_undo_marks.empty() &&
          txn.undo_log.empty()) {
        txn_shard.txns.erase(it);
      }
    }
  }

  RefreshWfgAndNotifyContended(std::move(contended_keys));
}

size_t LockManager::CaptureUndoMark(uint64_t txn_id) const {
  const TxnShard& txn_shard = state_->txn_shards[TxnShardIndex(txn_id)];
  std::lock_guard<std::mutex> lk(txn_shard.mu);

  const auto it = txn_shard.txns.find(txn_id);
  if (it == txn_shard.txns.end()) {
    return 0;
  }
  return it->second.undo_log.size();
}

void LockManager::RollbackToUndoMark(uint64_t txn_id, size_t mark) {
  std::vector<ContendedKeyRef> contended_keys;
  {
    TxnShard& txn_shard = state_->txn_shards[TxnShardIndex(txn_id)];
    std::lock_guard<std::mutex> lk(txn_shard.mu);
    RollbackToUndoMarkLocked(*state_, txn_shard, txn_id, mark, &contended_keys);
  }

  RefreshWfgAndNotifyContended(std::move(contended_keys));
}

void LockManager::ReleaseAll(uint64_t txn_id) {
  std::vector<ContendedKeyRef> contended_keys;
  {
    TxnShard& txn_shard = state_->txn_shards[TxnShardIndex(txn_id)];
    std::lock_guard<std::mutex> txn_lock(txn_shard.mu);

    const auto txn_it = txn_shard.txns.find(txn_id);
    if (txn_it == txn_shard.txns.end()) {
      return;
    }

    // Release each held lock by acquiring its `KeyShard::mu` (L2) one shard at
    // a time while holding `TxnShard::mu` (L1), strictly respecting L1 -> L2
    // and never touching `wfg_mu` on the uncontended fast path.
    for (const auto& [key, mode_mask] : txn_it->second.held_locks) {
      (void)mode_mask;
      const size_t shard_idx = KeyShardIndex(key);
      KeyShard& key_shard = state_->key_shards[shard_idx];

      std::lock_guard<std::mutex> key_lock(key_shard.mu);
      const auto bucket_it = key_shard.table.find(key);
      if (bucket_it == key_shard.table.end()) {
        continue;
      }

      bucket_it->second.holders.erase(txn_id);
      if (!bucket_it->second.waiters.empty()) {
        contended_keys.push_back(ContendedKeyRef{key, shard_idx});
      } else if (bucket_it->second.holders.empty()) {
        key_shard.table.erase(bucket_it);
      }
    }

    txn_shard.txns.erase(txn_it);
  }

  RefreshWfgAndNotifyContended(std::move(contended_keys));
}

std::vector<LockSnapshotEntry> LockManager::Snapshot() const {
  struct SortableEntry {
    std::string key;
    LockSnapshotEntry entry;
  };

  std::vector<SortableEntry> items;

  // Scan each `KeyShard` one at a time (L2 only — `HolderInfo` carries
  // `session_pid`) to eliminate 64-shard stop-the-world stalls during
  // `SELECT * FROM pg_locks` under high OLTP concurrency.
  for (size_t i = 0; i < kNumKeyShards; ++i) {
    std::lock_guard<std::mutex> key_lock(state_->key_shards[i].mu);

    for (const auto& [key, bucket] : state_->key_shards[i].table) {
      for (const auto& [txn_id, holder_info] : bucket.holders) {
        // Emit every un-dominated mode bit in `holder_info.mode_mask` (any
        // linear upgrade chain emits exactly 1 entry; incomparable pairs such
        // as `{ROW_EXCLUSIVE, SHARE_LOCK}` emit both).
        for (uint8_t m = 1; m <= 6; ++m) {
          const auto mode = static_cast<RowLockMode>(m);
          const uint8_t bit = LockModeBit(mode);
          if ((holder_info.mode_mask & bit) == 0) {
            continue;
          }
          const uint8_t strictly_stronger = static_cast<uint8_t>(
              LockDominatedByMask(mode) & static_cast<uint8_t>(~bit));
          if ((holder_info.mode_mask & strictly_stronger) != 0) {
            continue;
          }

          items.push_back(SortableEntry{
              key,
              LockSnapshotEntry{
                  bucket.table_id,
                  txn_id,
                  holder_info.session_pid,
                  mode,
                  /*granted=*/true,
                  /*wait_start_pg_usecs=*/std::nullopt,
                  bucket.kind,
              },
          });
        }
      }

      for (const WaitEntry& w : bucket.waiters) {
        items.push_back(SortableEntry{
            key,
            LockSnapshotEntry{
                bucket.table_id,
                w.txn_id,
                w.session_pid,
                w.requested_mode,
                /*granted=*/false,
                w.wait_start_pg_usecs,
                bucket.kind,
            },
        });
      }
    }
  }

  // Sort deterministically by `(txn_id, kind, table_id, !granted, mode, key)`
  // so `pg_locks` and tests observe a stable, reproducible lock table order.
  std::sort(items.begin(), items.end(),
            [](const SortableEntry& a, const SortableEntry& b) {
              if (a.entry.txn_id != b.entry.txn_id) {
                return a.entry.txn_id < b.entry.txn_id;
              }
              if (a.entry.kind != b.entry.kind) {
                return static_cast<uint8_t>(a.entry.kind) <
                       static_cast<uint8_t>(b.entry.kind);
              }
              if (a.entry.table_id != b.entry.table_id) {
                return a.entry.table_id < b.entry.table_id;
              }
              if (a.entry.granted != b.entry.granted) {
                return a.entry.granted > b.entry.granted;
              }
              if (a.entry.mode != b.entry.mode) {
                return static_cast<uint8_t>(a.entry.mode) <
                       static_cast<uint8_t>(b.entry.mode);
              }
              return a.key < b.key;
            });

  std::vector<LockSnapshotEntry> result;
  result.reserve(items.size());
  for (auto& item : items) {
    result.push_back(item.entry);
  }
  return result;
}

bool LockManager::HasWaiterOnKey(std::string_view logical_key) const {
  const KeyShard& key_shard = state_->key_shards[KeyShardIndex(logical_key)];
  std::lock_guard<std::mutex> lk(key_shard.mu);

  const auto it = key_shard.table.find(logical_key);
  return it != key_shard.table.end() && !it->second.waiters.empty();
}

bool LockManager::HasWaiterForHolder(uint64_t holder_txn_id) const {
  // Acquire full strict DAG `wfg_mu` (L0) -> `TxnShard[0..63]` (L1 asc) ->
  // `KeyShard[0..63]` (L2 asc) to compute live transitive WFG paths directly
  // from each waiter's `LockBucket` (test-only synchronization helper).
  std::lock_guard<std::mutex> wfg_lock(state_->wfg_mu);

  std::array<std::unique_lock<std::mutex>, kNumTxnShards> txn_locks;
  for (size_t i = 0; i < kNumTxnShards; ++i) {
    txn_locks[i] = std::unique_lock<std::mutex>(state_->txn_shards[i].mu);
  }

  std::array<std::unique_lock<std::mutex>, kNumKeyShards> key_locks;
  for (size_t i = 0; i < kNumKeyShards; ++i) {
    key_locks[i] = std::unique_lock<std::mutex>(state_->key_shards[i].mu);
  }

  std::vector<uint64_t> stack;
  TxnIdSet visited;

  for (size_t i = 0; i < kNumTxnShards; ++i) {
    for (const auto& [txn_id, txn_state] : state_->txn_shards[i].txns) {
      if (txn_id == holder_txn_id || txn_state.waiting_key.empty()) {
        continue;
      }
      if (visited.insert(txn_id).second) {
        stack.push_back(txn_id);
      }
    }
  }

  while (!stack.empty()) {
    const uint64_t curr = stack.back();
    stack.pop_back();

    const TxnShard& ts = state_->txn_shards[TxnShardIndex(curr)];
    const auto txn_it = ts.txns.find(curr);
    if (txn_it == ts.txns.end() || txn_it->second.waiting_key.empty()) {
      continue;
    }

    const KeyShard& ks =
        state_->key_shards[KeyShardIndex(txn_it->second.waiting_key)];
    const auto bucket_it = ks.table.find(txn_it->second.waiting_key);
    if (bucket_it == ks.table.end()) {
      continue;
    }

    const TxnIdSet blockers = ComputeDirectBlockersLocked(
        bucket_it->second, curr, txn_it->second.waiting_mode);
    for (uint64_t blocker : blockers) {
      if (blocker == holder_txn_id) {
        return true;
      }
      if (visited.insert(blocker).second) {
        stack.push_back(blocker);
      }
    }
  }

  return false;
}

}  // namespace rocksql
