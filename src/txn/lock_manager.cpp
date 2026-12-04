// =============================================================================
// txn/lock_manager.cpp — Zero-Polling Pessimistic Row-Level Lock Manager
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
// `bucket` (either as a conflicting holder or as an earlier conflicting waiter).
bool IsCurrentBlocker(const auto& bucket, uint64_t txn_id, RowLockMode mode,
                      uint64_t candidate) {
  if (candidate == txn_id) {
    return false;
  }

  const bool is_holder = bucket.holders.contains(txn_id);
  const auto h_it = bucket.holders.find(candidate);
  if (h_it != bucket.holders.end()) {
    if (mode == RowLockMode::EXCLUSIVE ||
        h_it->second == RowLockMode::EXCLUSIVE) {
      return true;
    }
  }

  // Upgrade waiters (`is_holder == true`) are blocked ONLY by conflicting
  // holders — non-holder waiters queued ahead or behind are waiting on our
  // existing SHARE lock, so treating them as blockers would create spurious
  // cycles in the Wait-For Graph.
  if (is_holder) {
    return false;
  }

  for (const auto& w : bucket.waiters) {
    if (w.txn_id == txn_id) {
      break;
    }
    if (w.txn_id == candidate) {
      if (mode == RowLockMode::EXCLUSIVE ||
          w.requested_mode == RowLockMode::EXCLUSIVE) {
        return true;
      }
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
  // Distinct `"mdl:idx:"` prefix ensures index-name MDL keys never collide with
  // table MDL keys or data-layer `0x01`/`0x02` KV keys.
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
  // Distinct `"mdl:seq:"` prefix keeps sequence MDL keys disjoint from tables,
  // indexes, and KV data keys.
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
  // Distinct `"mdl:typ:"` prefix keeps composite type MDL keys disjoint from
  // tables, indexes, sequences, schemas, and KV data keys.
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
  // Distinct `"mdl:stx:"` prefix keeps extended statistics MDL keys disjoint
  // from tables, indexes, sequences, types, schemas, and KV data keys.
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
  // Distinct `"mdl:sch:"` prefix keeps schema MDL keys disjoint from tables,
  // indexes, sequences, and KV data keys.
  std::string key;
  key.reserve(1 + 8 + schema_name.size());
  key.push_back('\0');
  key.append("mdl:sch:");
  key.append(schema_name);
  return key;
}

bool LockManager::CanGrantLocked(const LockBucket& bucket, uint64_t txn_id,
                                 RowLockMode mode) {
  const auto held_it = bucket.holders.find(txn_id);
  const bool is_holder = (held_it != bucket.holders.end());
  if (is_holder &&
      static_cast<uint8_t>(held_it->second) >= static_cast<uint8_t>(mode)) {
    // Re-entrant fast path: `txn_id` already holds at least `mode`.
    return true;
  }

  if (mode == RowLockMode::SHARE) {
    for (const auto& [holder_id, holder_mode] : bucket.holders) {
      if (holder_id != txn_id && holder_mode == RowLockMode::EXCLUSIVE) {
        return false;
      }
    }

    // Writer-fair queueing: a fresh SHARE requester must queue behind any
    // earlier EXCLUSIVE waiter so continuous readers cannot starve writers.
    if (!is_holder) {
      for (const WaitEntry& w : bucket.waiters) {
        if (w.txn_id == txn_id) {
          break;
        }
        if (w.requested_mode == RowLockMode::EXCLUSIVE) {
          return false;
        }
      }
    }
    return true;
  }

  // RowLockMode::EXCLUSIVE:
  if (is_holder) {
    // Upgrade `SHARE -> EXCLUSIVE`: grant as soon as all other SHARE holders
    // leave, taking priority ahead of newly arriving non-holder waiters.
    return bucket.holders.size() == 1;
  }

  // Fresh `EXCLUSIVE` request: require no holders and no earlier waiter ahead
  // of `txn_id` in FIFO order.
  if (!bucket.holders.empty()) {
    return false;
  }
  for (const WaitEntry& w : bucket.waiters) {
    if (w.txn_id == txn_id) {
      break;
    }
    return false;
  }
  return true;
}

std::unordered_set<uint64_t> LockManager::ComputeDirectBlockersLocked(
    const LockBucket& bucket, uint64_t txn_id, RowLockMode mode) {
  std::unordered_set<uint64_t> blockers;
  const bool is_holder = bucket.holders.contains(txn_id);

  if (mode == RowLockMode::SHARE) {
    for (const auto& [holder_id, holder_mode] : bucket.holders) {
      if (holder_id != txn_id && holder_mode == RowLockMode::EXCLUSIVE) {
        blockers.insert(holder_id);
      }
    }
    if (!is_holder) {
      for (const WaitEntry& w : bucket.waiters) {
        if (w.txn_id == txn_id) {
          break;
        }
        if (w.requested_mode == RowLockMode::EXCLUSIVE) {
          blockers.insert(w.txn_id);
        }
      }
    }
    return blockers;
  }

  // RowLockMode::EXCLUSIVE: blocked by every other holder (both SHARE and
  // EXCLUSIVE) plus, for non-upgrades, every earlier waiter in `bucket.waiters`.
  for (const auto& [holder_id, holder_mode] : bucket.holders) {
    (void)holder_mode;
    if (holder_id != txn_id) {
      blockers.insert(holder_id);
    }
  }
  if (!is_holder) {
    for (const WaitEntry& w : bucket.waiters) {
      if (w.txn_id == txn_id) {
        break;
      }
      blockers.insert(w.txn_id);
    }
  }
  return blockers;
}

bool LockManager::BlockersMatchLocked(
    const LockBucket& bucket, uint64_t txn_id, RowLockMode mode,
    const std::unordered_set<uint64_t>& recorded) {
  const bool is_holder = bucket.holders.contains(txn_id);

  // Verify A subset-of B (every current blocker is present in `recorded`) with
  // zero heap allocations inside `cv.wait` predicates.
  if (mode == RowLockMode::SHARE) {
    for (const auto& [holder_id, holder_mode] : bucket.holders) {
      if (holder_id != txn_id && holder_mode == RowLockMode::EXCLUSIVE &&
          !recorded.contains(holder_id)) {
        return false;
      }
    }
    if (!is_holder) {
      for (const WaitEntry& w : bucket.waiters) {
        if (w.txn_id == txn_id) {
          break;
        }
        if (w.requested_mode == RowLockMode::EXCLUSIVE &&
            !recorded.contains(w.txn_id)) {
          return false;
        }
      }
    }
  } else {
    for (const auto& [holder_id, holder_mode] : bucket.holders) {
      (void)holder_mode;
      if (holder_id != txn_id && !recorded.contains(holder_id)) {
        return false;
      }
    }
    if (!is_holder) {
      for (const WaitEntry& w : bucket.waiters) {
        if (w.txn_id == txn_id) {
          break;
        }
        if (!recorded.contains(w.txn_id)) {
          return false;
        }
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

bool LockManager::HasCycleLocked(
    const State& state, uint64_t start_waiter,
    const std::unordered_set<uint64_t>& direct_blockers) {
  if (direct_blockers.empty()) {
    return false;
  }

  // Iterative DFS over `state.wait_for`: adding edges `start_waiter -> b` for
  // each `b` in `direct_blockers` creates a cycle iff `start_waiter` is
  // reachable from at least one `b` along existing wait-for edges.
  std::vector<uint64_t> stack;
  std::unordered_set<uint64_t> visited;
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

void LockManager::GrantLockLocked(State& state, LockBucket& bucket,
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

  const auto prev_it = bucket.holders.find(txn_id);
  if (prev_it != bucket.holders.end() &&
      static_cast<uint8_t>(prev_it->second) >= static_cast<uint8_t>(mode)) {
    // Re-entrant acquisition: already holds `>= mode`, so emit no undo entry.
    return;
  }

  std::optional<RowLockMode> prev_mode;
  if (prev_it != bucket.holders.end()) {
    prev_mode = prev_it->second;
    prev_it->second = mode;
  } else {
    bucket.holders.emplace(txn_id, mode);
  }

  TxnLockState& txn_state = state.txns[txn_id];
  if (session_pid != 0) {
    txn_state.session_pid = session_pid;
  }

  const auto held_it = txn_state.held_locks.find(logical_key);
  if (held_it != txn_state.held_locks.end()) {
    held_it->second = mode;
  } else {
    txn_state.held_locks.emplace(std::string(logical_key), mode);
  }

  txn_state.undo_log.push_back(
      LockUndoEntry{std::string(logical_key), prev_mode});
}

bool LockManager::UndoEntryLocked(State& state, TxnLockState& txn,
                                  uint64_t txn_id,
                                  const LockUndoEntry& entry) {
  const auto bucket_it = state.table.find(entry.key);

  if (entry.prev_mode.has_value()) {
    // Downgrade an upgraded lock (e.g. EXCLUSIVE -> SHARE), which may unblock
    // queued SHARE waiters on that same row.
    txn.held_locks[entry.key] = *entry.prev_mode;
    if (bucket_it != state.table.end()) {
      bucket_it->second.holders[txn_id] = *entry.prev_mode;
      return !bucket_it->second.waiters.empty();
    }
    return false;
  }

  // Newly acquired lock: release completely and prune empty bucket.
  txn.held_locks.erase(entry.key);
  if (bucket_it != state.table.end()) {
    bucket_it->second.holders.erase(txn_id);
    const bool has_waiters = !bucket_it->second.waiters.empty();
    if (bucket_it->second.holders.empty() && !has_waiters) {
      state.table.erase(bucket_it);
    }
    return has_waiters;
  }
  return false;
}

Result<LockAcquireOutcome> LockManager::Acquire(
    uint64_t txn_id, uint32_t session_pid, uint32_t table_id,
    std::string_view logical_key, RowLockMode mode, LockWaitPolicy wait_policy,
    SessionActivity* activity, uint64_t lock_timeout_ms,
    LockResourceKind kind) {
  // Phase 1: Fast path & non-blocking conflict handling under `state_->mu`
  // without touching `SessionActivity::mu_` in the uncontended case.
  {
    std::lock_guard<std::mutex> lk(state_->mu);
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    auto bucket_it = state_->table.find(logical_key);
    if (bucket_it == state_->table.end()) {
      auto [inserted_it, inserted] = state_->table.emplace(
          std::string(logical_key), LockBucket{table_id, kind, {}, {}});
      (void)inserted;
      GrantLockLocked(*state_, inserted_it->second, txn_id, session_pid,
                      table_id, kind, logical_key, mode);
      return LockAcquireOutcome::ACQUIRED;
    }

    if (CanGrantLocked(bucket_it->second, txn_id, mode)) {
      GrantLockLocked(*state_, bucket_it->second, txn_id, session_pid,
                      table_id, kind, logical_key, mode);
      return LockAcquireOutcome::ACQUIRED;
    }

    // Lock is currently contended: honor NOWAIT / SKIP_LOCKED immediately.
    if (wait_policy == LockWaitPolicy::NOWAIT) {
      return Status::Error(SqlState::LOCK_NOT_AVAILABLE,
                           "could not obtain lock on row");
    }
    if (wait_policy == LockWaitPolicy::SKIP_LOCKED) {
      return LockAcquireOutcome::SKIPPED;
    }

    // Fast deadlock reject before even registering a wait cancel callback.
    const std::unordered_set<uint64_t> pre_blockers =
        ComputeDirectBlockersLocked(bucket_it->second, txn_id, mode);
    if (HasCycleLocked(*state_, txn_id, pre_blockers)) {
      return Status::Error(SqlState::DEADLOCK_DETECTED, "deadlock detected");
    }
  }

  // Phase 2: Blocking wait (`LockWaitPolicy::BLOCK`).
  // Arm `lock_timeout` once before sleeping and register
  // `ScopedWaitCancelCallback` STRICTLY OUTSIDE `state_->mu` so `state_->mu`
  // and `SessionActivity::mu_` are never nested and wakeups can never be lost.
  const int64_t lock_deadline_ns =
      (lock_timeout_ms > 0) ? SaturatedAddNs(NowSteadyNs(), lock_timeout_ms)
                            : 0;
  const int64_t wait_start_pg_usecs = CurrentPgTimestampUsecs();

  ScopedWaitCancelCallback wait_guard(
      activity, [weak = std::weak_ptr<State>(state_)]() {
        if (auto s = weak.lock()) {
          std::lock_guard<std::mutex> g(s->mu);
          s->cv.notify_all();
        }
      });

  std::unique_lock<std::mutex> lk(state_->mu);
  if (activity != nullptr) {
    if (Status st = activity->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  // Re-check availability after re-locking `state_->mu` (the holder may have
  // released while `wait_guard` was being installed).
  auto initial_it = state_->table.find(logical_key);
  if (initial_it == state_->table.end()) {
    auto [inserted_it, inserted] = state_->table.emplace(
        std::string(logical_key), LockBucket{table_id, kind, {}, {}});
    (void)inserted;
    GrantLockLocked(*state_, inserted_it->second, txn_id, session_pid,
                    table_id, kind, logical_key, mode);
    return LockAcquireOutcome::ACQUIRED;
  }

  if (CanGrantLocked(initial_it->second, txn_id, mode)) {
    GrantLockLocked(*state_, initial_it->second, txn_id, session_pid,
                    table_id, kind, logical_key, mode);
    return LockAcquireOutcome::ACQUIRED;
  }

  std::unordered_set<uint64_t> direct_blockers =
      ComputeDirectBlockersLocked(initial_it->second, txn_id, mode);
  if (HasCycleLocked(*state_, txn_id, direct_blockers)) {
    return Status::Error(SqlState::DEADLOCK_DETECTED, "deadlock detected");
  }

  if (lock_deadline_ns != 0 && NowSteadyNs() >= lock_deadline_ns) {
    return Status::Error(SqlState::LOCK_NOT_AVAILABLE,
                         "canceling statement due to lock timeout");
  }

  initial_it->second.waiters.push_back(
      WaitEntry{txn_id, session_pid, mode, wait_start_pg_usecs});
  state_->wait_for[txn_id] = std::move(direct_blockers);

  TxnLockState& wait_txn = state_->txns[txn_id];
  if (session_pid != 0) {
    wait_txn.session_pid = session_pid;
  }
  wait_txn.waiting_key.assign(logical_key);
  wait_txn.waiting_mode = mode;

  // Removes this waiter cleanly on error exit, prunes empty buckets and idle
  // `TxnLockState` records, and sets `*need_notify_others = true` if
  // remaining waiters in the bucket may now be unblocked (e.g. a SHARE waiter
  // behind our leaving EXCLUSIVE waiter).
  auto cleanup_waiter_locked = [&](bool* need_notify_others) {
    *need_notify_others = false;
    state_->wait_for.erase(txn_id);

    if (const auto txn_it = state_->txns.find(txn_id);
        txn_it != state_->txns.end()) {
      txn_it->second.waiting_key.clear();
      if (txn_it->second.held_locks.empty() &&
          txn_it->second.savepoint_undo_marks.empty() &&
          txn_it->second.undo_log.empty()) {
        state_->txns.erase(txn_it);
      }
    }

    const auto it = state_->table.find(logical_key);
    if (it == state_->table.end()) {
      return;
    }

    auto& waiters = it->second.waiters;
    std::erase_if(waiters,
                  [&](const WaitEntry& w) { return w.txn_id == txn_id; });

    if (it->second.holders.empty() && waiters.empty()) {
      state_->table.erase(it);
    } else if (!waiters.empty()) {
      *need_notify_others = true;
    }
  };

  while (true) {
    // Error precedence 1: cancellation, statement_timeout, or termination
    // (`57P01` / `57014`) always wins over grant availability and `lock_timeout`.
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        bool notify = false;
        cleanup_waiter_locked(&notify);
        lk.unlock();
        if (notify) {
          state_->cv.notify_all();
        }
        return st;
      }
    }

    // Re-lookup the bucket after re-locking `state_->mu` (returning from
    // `cv.wait()`), because `state_->table` may have changed or rehashed while
    // `lk` was released.
    const auto it = state_->table.find(logical_key);
    if (it == state_->table.end()) {
      state_->wait_for.erase(txn_id);
      if (const auto txn_it = state_->txns.find(txn_id);
          txn_it != state_->txns.end()) {
        txn_it->second.waiting_key.clear();
      }
      auto [inserted_it, inserted] = state_->table.emplace(
          std::string(logical_key), LockBucket{table_id, kind, {}, {}});
      (void)inserted;
      GrantLockLocked(*state_, inserted_it->second, txn_id, session_pid,
                      table_id, kind, logical_key, mode);
      return LockAcquireOutcome::ACQUIRED;
    }

    if (CanGrantLocked(it->second, txn_id, mode)) {
      std::erase_if(it->second.waiters,
                    [&](const WaitEntry& w) { return w.txn_id == txn_id; });
      state_->wait_for.erase(txn_id);
      if (const auto txn_it = state_->txns.find(txn_id);
          txn_it != state_->txns.end()) {
        txn_it->second.waiting_key.clear();
      }
      GrantLockLocked(*state_, it->second, txn_id, session_pid, table_id, kind,
                      logical_key, mode);
      return LockAcquireOutcome::ACQUIRED;
    }

    // Error precedence 2: `lock_timeout` (`55P03`).
    if (lock_deadline_ns != 0 && NowSteadyNs() >= lock_deadline_ns) {
      bool notify = false;
      cleanup_waiter_locked(&notify);
      lk.unlock();
      if (notify) {
        state_->cv.notify_all();
      }
      return Status::Error(SqlState::LOCK_NOT_AVAILABLE,
                           "canceling statement due to lock timeout");
    }

    // Still blocked: recompute direct blockers and re-check Wait-For Graph to
    // detect dynamic upgrade deadlocks cleanly without sleeping forever.
    std::unordered_set<uint64_t> updated_blockers =
        ComputeDirectBlockersLocked(it->second, txn_id, mode);
    if (HasCycleLocked(*state_, txn_id, updated_blockers)) {
      bool notify = false;
      cleanup_waiter_locked(&notify);
      lk.unlock();
      if (notify) {
        state_->cv.notify_all();
      }
      return Status::Error(SqlState::DEADLOCK_DETECTED, "deadlock detected");
    }
    state_->wait_for[txn_id] = std::move(updated_blockers);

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

      const auto cur_it = state_->table.find(logical_key);
      if (cur_it == state_->table.end() ||
          CanGrantLocked(cur_it->second, txn_id, mode)) {
        return true;
      }

      // Re-awaken if the blocker set changed so `wait_for_` stays accurate
      // and dynamic upgrade deadlocks are caught immediately.
      const auto wf_it = state_->wait_for.find(txn_id);
      if (wf_it == state_->wait_for.end() ||
          !BlockersMatchLocked(cur_it->second, txn_id, mode, wf_it->second)) {
        return true;
      }
      return false;
    };

    // Notify `WorkerPool` strictly around the condition-variable sleep so
    // uncontended acquires, NOWAIT/SKIP_LOCKED, and WFG deadlocks incur zero
    // blocking-hook overhead.
    {
      ScopedBlockingWait blocking_wait;
      if (wait_deadline_ns == 0) {
        state_->cv.wait(lk, wake_pred);
      } else {
        const auto deadline_tp = std::chrono::steady_clock::time_point(
            std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                std::chrono::nanoseconds(wait_deadline_ns)));
        state_->cv.wait_until(lk, deadline_tp, wake_pred);
      }
    }
  }
}

void LockManager::CommitStatement(uint64_t txn_id) {
  std::lock_guard<std::mutex> lk(state_->mu);
  const auto it = state_->txns.find(txn_id);
  if (it == state_->txns.end()) {
    return;
  }

  TxnLockState& txn = it->second;
  if (txn.savepoint_undo_marks.empty()) {
    // Zero-growth fast path when no savepoints are active: earlier statement
    // locks remain in `held_locks` until `ReleaseAll()`, and we only ever need
    // undo records for the active statement.
    txn.undo_log.clear();
    txn.stmt_undo_mark = 0;
  } else {
    txn.stmt_undo_mark = txn.undo_log.size();
  }
}

bool LockManager::RollbackToUndoMarkLocked(State& state, uint64_t txn_id,
                                           size_t mark) {
  const auto it = state.txns.find(txn_id);
  if (it == state.txns.end()) {
    return false;
  }

  bool should_notify = false;
  TxnLockState& txn = it->second;
  // Never unwind past `stmt_undo_mark` so locks owned by earlier committed
  // statements or outer savepoints remain strictly protected.
  const size_t effective_mark = std::max(mark, txn.stmt_undo_mark);
  while (txn.undo_log.size() > effective_mark) {
    LockUndoEntry rec = std::move(txn.undo_log.back());
    txn.undo_log.pop_back();
    if (UndoEntryLocked(state, txn, txn_id, rec)) {
      should_notify = true;
    }
  }

  if (txn.held_locks.empty() && txn.savepoint_undo_marks.empty() &&
      txn.undo_log.empty()) {
    state.txns.erase(it);
  }
  return should_notify;
}

void LockManager::RollbackStatement(uint64_t txn_id) {
  bool should_notify = false;
  {
    std::lock_guard<std::mutex> lk(state_->mu);
    should_notify = RollbackToUndoMarkLocked(*state_, txn_id, /*mark=*/0);
  }

  if (should_notify) {
    state_->cv.notify_all();
  }
}

void LockManager::Savepoint(uint64_t txn_id) {
  std::lock_guard<std::mutex> lk(state_->mu);
  // Always create `TxnLockState` so `savepoint_undo_marks` stays in 1:1
  // index lockstep with `TxnWriteBuffer::savepoints_`, even before any row lock
  // has been acquired.
  TxnLockState& txn = state_->txns[txn_id];
  txn.savepoint_undo_marks.push_back(txn.undo_log.size());
}

void LockManager::RollbackToSavepoint(uint64_t txn_id, size_t target_depth) {
  bool should_notify = false;
  {
    std::lock_guard<std::mutex> lk(state_->mu);
    const auto it = state_->txns.find(txn_id);
    if (it == state_->txns.end() ||
        target_depth >= it->second.savepoint_undo_marks.size()) {
      return;
    }

    TxnLockState& txn = it->second;
    const size_t target_pos = txn.savepoint_undo_marks[target_depth];
    while (txn.undo_log.size() > target_pos) {
      LockUndoEntry rec = std::move(txn.undo_log.back());
      txn.undo_log.pop_back();
      if (UndoEntryLocked(*state_, txn, txn_id, rec)) {
        should_notify = true;
      }
    }

    // PostgreSQL semantics: keep the target savepoint active for subsequent
    // rollbacks while destroying any inner savepoints created after it.
    txn.savepoint_undo_marks.resize(target_depth + 1);
    txn.stmt_undo_mark = txn.undo_log.size();
  }

  if (should_notify) {
    state_->cv.notify_all();
  }
}

void LockManager::ReleaseSavepoint(uint64_t txn_id, size_t target_depth) {
  std::lock_guard<std::mutex> lk(state_->mu);
  const auto it = state_->txns.find(txn_id);
  if (it == state_->txns.end() ||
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
    state_->txns.erase(it);
  }
}

void LockManager::RollbackUncommittedLock(uint64_t txn_id,
                                          std::string_view logical_key) {
  bool should_notify = false;
  {
    std::lock_guard<std::mutex> lk(state_->mu);
    const auto it = state_->txns.find(txn_id);
    if (it == state_->txns.end()) {
      return;
    }

    TxnLockState& txn = it->second;
    if (!txn.undo_log.empty() && txn.undo_log.size() > txn.stmt_undo_mark &&
        txn.undo_log.back().key == logical_key) {
      LockUndoEntry rec = std::move(txn.undo_log.back());
      txn.undo_log.pop_back();
      should_notify = UndoEntryLocked(*state_, txn, txn_id, rec);
      if (txn.held_locks.empty() && txn.savepoint_undo_marks.empty() &&
          txn.undo_log.empty()) {
        state_->txns.erase(it);
      }
    }
  }

  if (should_notify) {
    state_->cv.notify_all();
  }
}

size_t LockManager::CaptureUndoMark(uint64_t txn_id) const {
  std::lock_guard<std::mutex> lk(state_->mu);
  const auto it = state_->txns.find(txn_id);
  if (it == state_->txns.end()) {
    return 0;
  }
  return it->second.undo_log.size();
}

void LockManager::RollbackToUndoMark(uint64_t txn_id, size_t mark) {
  bool should_notify = false;
  {
    std::lock_guard<std::mutex> lk(state_->mu);
    should_notify = RollbackToUndoMarkLocked(*state_, txn_id, mark);
  }

  if (should_notify) {
    state_->cv.notify_all();
  }
}

void LockManager::ReleaseAll(uint64_t txn_id) {
  bool should_notify = false;
  {
    std::lock_guard<std::mutex> lk(state_->mu);
    state_->wait_for.erase(txn_id);

    const auto txn_it = state_->txns.find(txn_id);
    if (txn_it == state_->txns.end()) {
      return;
    }

    for (const auto& [key, mode] : txn_it->second.held_locks) {
      (void)mode;
      const auto bucket_it = state_->table.find(key);
      if (bucket_it == state_->table.end()) {
        continue;
      }

      bucket_it->second.holders.erase(txn_id);
      if (!bucket_it->second.waiters.empty()) {
        should_notify = true;
      } else if (bucket_it->second.holders.empty()) {
        state_->table.erase(bucket_it);
      }
    }

    state_->txns.erase(txn_it);
  }

  if (should_notify) {
    state_->cv.notify_all();
  }
}

std::vector<LockSnapshotEntry> LockManager::Snapshot() const {
  struct SortableEntry {
    std::string key;
    LockSnapshotEntry entry;
  };

  std::vector<SortableEntry> items;
  {
    std::lock_guard<std::mutex> lk(state_->mu);
    for (const auto& [key, bucket] : state_->table) {
      for (const auto& [txn_id, mode] : bucket.holders) {
        uint32_t pid = 0;
        if (const auto txn_it = state_->txns.find(txn_id);
            txn_it != state_->txns.end()) {
          pid = txn_it->second.session_pid;
        }
        items.push_back(SortableEntry{
            key,
            LockSnapshotEntry{
                bucket.table_id,
                txn_id,
                pid,
                mode,
                /*granted=*/true,
                /*wait_start_pg_usecs=*/std::nullopt,
                bucket.kind,
            },
        });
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

  // Sort deterministically by `(txn_id, kind, table_id, !granted)` (breaking
  // remaining ties by mode and canonical key) so `pg_locks` and tests see a
  // stable, reproducible lock table order.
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
  std::lock_guard<std::mutex> lk(state_->mu);
  const auto it = state_->table.find(logical_key);
  return it != state_->table.end() && !it->second.waiters.empty();
}

bool LockManager::HasWaiterForHolder(uint64_t holder_txn_id) const {
  std::lock_guard<std::mutex> lk(state_->mu);

  // Traverse the live Wait-For Graph starting from every transaction currently
  // blocked in `Acquire()`, checking whether any direct or transitive edge
  // path reaches `holder_txn_id`. Computing direct blockers live from each
  // `LockBucket` (instead of cached `wait_for` sets) ensures zero stale
  // edges if `holder_txn_id` just released a row lock before blocked waiters
  // woke up from `cv`.
  std::vector<uint64_t> stack;
  std::unordered_set<uint64_t> visited;

  for (const auto& [txn_id, txn_state] : state_->txns) {
    if (txn_id == holder_txn_id || txn_state.waiting_key.empty()) {
      continue;
    }
    if (visited.insert(txn_id).second) {
      stack.push_back(txn_id);
    }
  }

  while (!stack.empty()) {
    const uint64_t curr = stack.back();
    stack.pop_back();

    const auto txn_it = state_->txns.find(curr);
    if (txn_it == state_->txns.end() || txn_it->second.waiting_key.empty()) {
      continue;
    }

    const auto bucket_it = state_->table.find(txn_it->second.waiting_key);
    if (bucket_it == state_->table.end()) {
      continue;
    }

    const std::unordered_set<uint64_t> blockers = ComputeDirectBlockersLocked(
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
