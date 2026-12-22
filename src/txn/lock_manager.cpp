// =============================================================================
// txn/lock_manager.cpp — Striped 64-Shard Pessimistic Row & Metadata Lock Manager
// =============================================================================

#include "txn/lock_manager.hpp"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <limits>
#include <optional>
#include <utility>

#include "common/obs/blocking_wait_scope.hpp"
#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"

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

// Updates a shard-local atomic telemetry counter using plain relaxed load+store
// (zero atomic RMW instructions on ARM64) because every mutation holds the
// owning `TxnShard::mu`, while `LockManager::GetStats()` reads lock-free.
void AddShardStatLocked(std::atomic<uint64_t>& counter,
                        uint64_t delta) noexcept {
  counter.store(counter.load(std::memory_order_relaxed) + delta,
                std::memory_order_relaxed);
}

void SubShardStatLocked(std::atomic<uint64_t>& counter,
                        uint64_t delta) noexcept {
  const uint64_t cur = counter.load(std::memory_order_relaxed);
  // Every tuple lock acquire and release/rollback/escalation for `txn_id`
  // routes deterministically to `TxnShardIndex(txn_id)`, keeping counts >= 0.
  assert(cur >= delta && "TxnShard telemetry counter underflow");
  counter.store(cur - delta, std::memory_order_relaxed);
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
  LockManagerStats stats;
  for (const TxnShard& shard : state_->txn_shards) {
    stats.fast_path_acquires +=
        shard.stat_fast_path_acquires.load(std::memory_order_relaxed);
    stats.fast_path_transfers +=
        shard.stat_fast_path_transfers.load(std::memory_order_relaxed);
    stats.row_lock_count +=
        shard.stat_row_lock_count.load(std::memory_order_relaxed);
    stats.row_lock_memory_bytes +=
        shard.stat_row_lock_memory_bytes.load(std::memory_order_relaxed);
    stats.row_lock_escalations +=
        shard.stat_row_lock_escalations.load(std::memory_order_relaxed);
    stats.row_lock_escalation_skips +=
        shard.stat_row_lock_escalation_skips.load(std::memory_order_relaxed);
  }
  return stats;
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
                                 const TxnIdSet& direct_blockers,
                                 uint64_t delegating_owner_id) {
  if (direct_blockers.empty()) {
    return false;
  }

  auto matches_target = [start_waiter, delegating_owner_id](uint64_t node) {
    return node == start_waiter ||
           (delegating_owner_id != 0 && node == delegating_owner_id);
  };

  // Iterative DFS over `state.wait_for` (caller holds `state.wfg_mu`): adding
  // edges `start_waiter -> b` (and virtual edge `delegating_owner_id ->
  // start_waiter` when delegated) creates a cycle iff either `start_waiter` or
  // `delegating_owner_id` is reachable from at least one `b` in
  // `direct_blockers`.
  std::vector<uint64_t> stack;
  TxnIdSet visited;
  stack.reserve(direct_blockers.size());

  for (uint64_t blocker : direct_blockers) {
    if (matches_target(blocker)) {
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
      if (matches_target(next)) {
        return true;
      }
      if (visited.insert(next).second) {
        stack.push_back(next);
      }
    }
  }

  return false;
}

void LockManager::TransferSingleFastPathSlotLocked(TxnShard& txn_shard,
                                                   TxnLockState& txn,
                                                   uint64_t txn_id,
                                                   size_t fp_idx,
                                                   KeyShard& key_shard) {
  FastPathSlot slot;
  txn.EraseFastPathSlotAndPatchUndo(fp_idx, /*materialize_removed=*/true,
                                    &slot);

  auto [bucket_it, inserted] = key_shard.table.try_emplace(
      slot.key, LockBucket{slot.table_id, slot.kind, {}, {}});
  (void)inserted;
  if (bucket_it->second.table_id == 0 && slot.table_id != 0) {
    bucket_it->second.table_id = slot.table_id;
  }

  auto& holder = bucket_it->second.holders[txn_id];
  holder.mode_mask = static_cast<uint8_t>(holder.mode_mask | slot.mode_mask);
  if (holder.session_pid == 0 && txn.session_pid != 0) {
    holder.session_pid = txn.session_pid;
  }

  auto& held = txn.held_locks[slot.key];
  held.mode_mask = static_cast<uint8_t>(held.mode_mask | slot.mode_mask);
  held.kind = slot.kind;
  if (held.table_id == 0 && slot.table_id != 0) {
    held.table_id = slot.table_id;
  }

  AddShardStatLocked(txn_shard.stat_fast_path_transfers, 1);
}

void LockManager::TransferFastPathLocksForKey(State& state,
                                              std::string_view key) {
  const size_t ks_idx = KeyShardIndex(key);
  KeyShard& key_shard = state.key_shards[ks_idx];

  // Sweep `txn_shards[0..63]` strictly in ascending L1 order -> `key_shards[ks]`
  // (L2), obeying the strict 3-level DAG (`L0 -> L1 asc -> L2 asc`). Acquires
  // `key_shard.mu` ONLY for txn shards that actually hold a matching fast-path
  // slot so idle/unrelated shards pay zero L2 contention.
  for (size_t ts_idx = 0; ts_idx < kNumTxnShards; ++ts_idx) {
    TxnShard& txn_shard = state.txn_shards[ts_idx];
    std::lock_guard<std::mutex> txn_lock(txn_shard.mu);

    bool shard_has_match = false;
    for (const auto& [tid, txn_state] : txn_shard.txns) {
      (void)tid;
      if (txn_state.FindFastPathSlotIndex(key).has_value()) {
        shard_has_match = true;
        break;
      }
    }
    if (!shard_has_match) {
      continue;
    }

    std::lock_guard<std::mutex> key_lock(key_shard.mu);
    for (auto& [tid, txn_state] : txn_shard.txns) {
      if (auto fp_idx = txn_state.FindFastPathSlotIndex(key);
          fp_idx.has_value()) {
        TransferSingleFastPathSlotLocked(txn_shard, txn_state, tid, *fp_idx,
                                         key_shard);
      }
    }
  }
}

void LockManager::RecordStrongBucketDecrementLocked(
    TxnLockState& txn, size_t bucket, std::vector<size_t>* strong_decrements) {
  if (const auto it = txn.strong_bucket_counts.find(bucket);
      it != txn.strong_bucket_counts.end()) {
    if (it->second > 1) {
      --it->second;
    } else {
      txn.strong_bucket_counts.erase(it);
    }
  }
  strong_decrements->push_back(bucket);
}

void LockManager::ApplyStrongBucketDecrements(
    State& state, const std::vector<size_t>& strong_decrements) noexcept {
  for (size_t bucket : strong_decrements) {
    state.strong_lock_counts_[bucket].fetch_sub(1, std::memory_order_seq_cst);
  }
}

void LockManager::RestoreTableDataIntentLocked(
    State& state, TxnLockState& txn, uint64_t txn_id, uint32_t table_id,
    uint8_t prev_intent_mask, std::vector<ContendedKeyRef>* contended_keys,
    std::vector<size_t>* strong_decrements) {
  const auto info_it = txn.row_locks_by_table.find(table_id);
  uint8_t escalated_mask = 0;
  if (info_it != txn.row_locks_by_table.end()) {
    info_it->second.intent_mask = prev_intent_mask;
    escalated_mask = info_it->second.escalated_mode_mask;
  }

  const uint8_t target_mask =
      static_cast<uint8_t>(prev_intent_mask | escalated_mask);
  const std::string table_data_key = EncodeTableDataLockKey(table_id);

  // Fast path: intent still resides in `txn.fp_slots_` (zero `KeyShard` lock).
  if (auto fp_idx = txn.FindFastPathSlotIndex(table_data_key);
      fp_idx.has_value()) {
    if (target_mask == 0) {
      txn.EraseFastPathSlotAndPatchUndo(*fp_idx, /*materialize_removed=*/true);
    } else {
      txn.fp_slots_[*fp_idx].mode_mask = target_mask;
    }
  } else if (const auto held_it = txn.held_locks.find(table_data_key);
             held_it != txn.held_locks.end()) {
    // Slow path: intent was materialized in `KeyShard` (e.g., concurrent
    // escalation transfer or prior escalation on this table).
    const size_t shard_idx = KeyShardIndex(table_data_key);
    KeyShard& key_shard = state.key_shards[shard_idx];
    const uint8_t old_mask = held_it->second.mode_mask;

    if (target_mask == 0) {
      if (held_it->second.has_strong_ref) {
        RecordStrongBucketDecrementLocked(
            txn, StrongLockBucketIndex(table_data_key), strong_decrements);
      }
      txn.held_locks.erase(held_it);

      std::lock_guard<std::mutex> key_lock(key_shard.mu);
      if (const auto bucket_it = key_shard.table.find(table_data_key);
          bucket_it != key_shard.table.end()) {
        bucket_it->second.holders.erase(txn_id);
        if (!bucket_it->second.waiters.empty()) {
          contended_keys->push_back(ContendedKeyRef{table_data_key, shard_idx});
        } else if (bucket_it->second.holders.empty()) {
          key_shard.table.erase(bucket_it);
        }
      }
    } else {
      held_it->second.mode_mask = target_mask;
      if (held_it->second.has_strong_ref &&
          (target_mask & StrongFastPathModeMask()) == 0) {
        held_it->second.has_strong_ref = false;
        RecordStrongBucketDecrementLocked(
            txn, StrongLockBucketIndex(table_data_key), strong_decrements);
      }

      std::lock_guard<std::mutex> key_lock(key_shard.mu);
      if (const auto bucket_it = key_shard.table.find(table_data_key);
          bucket_it != key_shard.table.end()) {
        if (const auto h_it = bucket_it->second.holders.find(txn_id);
            h_it != bucket_it->second.holders.end()) {
          h_it->second.mode_mask = target_mask;
        }
        if ((old_mask & static_cast<uint8_t>(~target_mask)) != 0 &&
            !bucket_it->second.waiters.empty()) {
          contended_keys->push_back(ContendedKeyRef{table_data_key, shard_idx});
        }
      }
    }
  }

  if (info_it != txn.row_locks_by_table.end() && info_it->second.count == 0 &&
      info_it->second.intent_mask == 0 &&
      info_it->second.escalated_mode_mask == 0 &&
      !info_it->second.retain_escalated_for_txn) {
    txn.row_locks_by_table.erase(info_it);
  }
}

void LockManager::ReleaseEscalatedTableLockLocked(
    State& state, TxnLockState& txn, uint64_t txn_id, uint32_t table_id,
    std::vector<ContendedKeyRef>* contended_keys,
    std::vector<size_t>* strong_decrements) {
  const std::string table_data_key = EncodeTableDataLockKey(table_id);
  const size_t shard_idx = KeyShardIndex(table_data_key);
  KeyShard& key_shard = state.key_shards[shard_idx];

  if (const auto held_it = txn.held_locks.find(table_data_key);
      held_it != txn.held_locks.end()) {
    if (held_it->second.has_strong_ref) {
      RecordStrongBucketDecrementLocked(
          txn, StrongLockBucketIndex(table_data_key), strong_decrements);
    }
    txn.held_locks.erase(held_it);
  } else if (auto fp_idx = txn.FindFastPathSlotIndex(table_data_key);
             fp_idx.has_value()) {
    txn.EraseFastPathSlotAndPatchUndo(*fp_idx, /*materialize_removed=*/true);
  }

  {
    std::lock_guard<std::mutex> key_lock(key_shard.mu);
    if (const auto bucket_it = key_shard.table.find(table_data_key);
        bucket_it != key_shard.table.end()) {
      bucket_it->second.holders.erase(txn_id);
      if (!bucket_it->second.waiters.empty()) {
        contended_keys->push_back(ContendedKeyRef{table_data_key, shard_idx});
      } else if (bucket_it->second.holders.empty()) {
        key_shard.table.erase(bucket_it);
      }
    }
  }

  if (const auto info_it = txn.row_locks_by_table.find(table_id);
      info_it != txn.row_locks_by_table.end()) {
    info_it->second.escalated_mode_mask = 0;
    info_it->second.intent_mask = 0;
    info_it->second.next_retry_at = 0;
    info_it->second.has_stmt_escalation = false;
    info_it->second.stmt_escalation_base_mark = 0;
    if (info_it->second.count == 0) {
      txn.row_locks_by_table.erase(info_it);
    }
  }
}

bool LockManager::GrantLockLocked(State& state, TxnShard& txn_shard,
                                  LockBucket& bucket, uint64_t txn_id,
                                  uint32_t session_pid, uint32_t table_id,
                                  LockResourceKind kind,
                                  std::string_view logical_key,
                                  RowLockMode mode, const GrantContext& ctx) {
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

  auto held_it = txn_state.held_locks.find(logical_key);
  const bool newly_held_key = (held_it == txn_state.held_locks.end());
  if (!newly_held_key) {
    held_it->second.mode_mask = new_mask;
    if (held_it->second.table_id == 0 && table_id != 0) {
      held_it->second.table_id = table_id;
    }
  } else {
    auto [ins_it, inserted] = txn_state.held_locks.emplace(
        std::string(logical_key),
        HeldLockEntry{new_mask, kind, /*has_strong_ref=*/false, table_id});
    (void)inserted;
    held_it = ins_it;
  }

  // Transfer ownership of the in-flight strong-lock bucket reference into
  // `HeldLockEntry` iff this transaction did not already hold a strong lock
  // reference on `logical_key`.
  if (ctx.strong_guard != nullptr && ctx.strong_guard->IsArmed() &&
      !held_it->second.has_strong_ref) {
    held_it->second.has_strong_ref = true;
    txn_state.strong_bucket_counts[ctx.strong_guard->bucket()] += 1;
    ctx.strong_guard->Disarm();
  }

  // Account live row-lock count, memory footprint, and per-table escalation
  // counters strictly when a brand-new `TUPLE` key enters `held_locks` (never
  // double-counted on re-entrant `SHARE -> EXCLUSIVE` upgrades).
  if (newly_held_key && kind == LockResourceKind::TUPLE) {
    AddShardStatLocked(txn_shard.stat_row_lock_count, 1);
    AddShardStatLocked(txn_shard.stat_row_lock_memory_bytes,
                       EstimateRowLockBytes(logical_key.size()));

    if (table_id != 0) {
      TableRowLockInfo& info = txn_state.row_locks_by_table[table_id];
      info.count += 1;
      const size_t threshold = state.config.row_lock_escalation_threshold;
      if (threshold > 0) {
        if (info.next_retry_at == 0) {
          info.next_retry_at = static_cast<uint32_t>(std::min<size_t>(
              threshold, std::numeric_limits<uint32_t>::max()));
        }
        if (info.count >= info.next_retry_at &&
            ctx.should_escalate_out != nullptr &&
            ctx.escalate_target_out != nullptr) {
          *ctx.should_escalate_out = true;
          *ctx.escalate_target_out =
              ((info.intent_mask & LockModeBit(RowLockMode::ROW_EXCLUSIVE)) !=
               0)
                  ? RowLockMode::ACCESS_EXCLUSIVE
                  : RowLockMode::SHARE_LOCK;
        }
      }
    }
  }

  if (ctx.record_undo) {
    LockUndoEntry undo;
    undo.key.assign(logical_key);
    undo.prev_mask = prev_mask;
    undo.tuple_table_id = (kind == LockResourceKind::TUPLE) ? table_id : 0;
    undo.intent_table_id = ctx.intent_table_id;
    undo.prev_intent_mask = ctx.prev_intent_mask;
    txn_state.undo_log.push_back(std::move(undo));
  }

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

void LockManager::UndoEntryLocked(State& state, TxnShard& txn_shard,
                                  TxnLockState& txn, uint64_t txn_id,
                                  const LockUndoEntry& entry,
                                  std::vector<ContendedKeyRef>* contended_keys,
                                  std::vector<size_t>* strong_decrements) {
  // Tuple undo entries superseded by a row-to-table escalation are marked
  // `skipped = true` in-place so all raw undo marks remain exact.
  if (entry.skipped) {
    return;
  }

  // Fast-path weak lock unwind: still lives in `txn.fp_slots_` (never
  // transferred to `KeyShard`), so unwind directly under `TxnShard::mu` with
  // ZERO `KeyShard::mu` locks! Entries recorded in Phase 0 carry
  // `fp_slot_idx` directly for O(1) lookup with zero key copy.
  const std::optional<size_t> fp_idx =
      (entry.fp_slot_idx != kNoFastPathSlot)
          ? std::optional<size_t>{entry.fp_slot_idx}
          : txn.FindFastPathSlotIndex(entry.key);
  if (fp_idx.has_value()) {
    if (entry.prev_mask != 0) {
      txn.fp_slots_[*fp_idx].mode_mask = entry.prev_mask;
    } else {
      txn.EraseFastPathSlotAndPatchUndo(*fp_idx, /*materialize_removed=*/true);
    }
  } else {
    const size_t shard_idx = KeyShardIndex(entry.key);
    KeyShard& key_shard = state.key_shards[shard_idx];

    if (entry.prev_mask != 0) {
      // Downgrade an upgraded lock back to `entry.prev_mask` (e.g.,
      // `ACCESS_EXCLUSIVE -> ACCESS_SHARE` or `SHARE_ROW_EXCLUSIVE ->
      // ROW_EXCLUSIVE`), notifying queued waiters iff at least one mode bit was
      // actually dropped.
      uint8_t old_mask = 0;
      if (const auto held_it = txn.held_locks.find(entry.key);
          held_it != txn.held_locks.end()) {
        old_mask = held_it->second.mode_mask;
        held_it->second.mode_mask = entry.prev_mask;
        if (held_it->second.has_strong_ref &&
            (entry.prev_mask & StrongFastPathModeMask()) == 0) {
          held_it->second.has_strong_ref = false;
          RecordStrongBucketDecrementLocked(
              txn, StrongLockBucketIndex(entry.key), strong_decrements);
        }
      }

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
    } else {
      // Newly acquired lock: release completely, update row-lock accounting and
      // strong bucket refcounts, and prune empty bucket.
      if (const auto held_it = txn.held_locks.find(entry.key);
          held_it != txn.held_locks.end()) {
        if (held_it->second.kind == LockResourceKind::TUPLE) {
          SubShardStatLocked(txn_shard.stat_row_lock_count, 1);
          SubShardStatLocked(txn_shard.stat_row_lock_memory_bytes,
                             EstimateRowLockBytes(entry.key.size()));
          if (held_it->second.table_id != 0) {
            if (const auto info_it =
                    txn.row_locks_by_table.find(held_it->second.table_id);
                info_it != txn.row_locks_by_table.end()) {
              if (info_it->second.count > 0) {
                --info_it->second.count;
              }
              if (info_it->second.committed_stmt_count >
                  info_it->second.count) {
                info_it->second.committed_stmt_count = info_it->second.count;
              }
            }
          }
        }
        if (held_it->second.has_strong_ref) {
          RecordStrongBucketDecrementLocked(
              txn, StrongLockBucketIndex(entry.key), strong_decrements);
        }
        txn.held_locks.erase(held_it);
      }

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
  }

  // Unwind any table data-lock intent acquired or upgraded alongside this tuple
  // lock (restoring `prev_intent_mask` cleanly without separate undo entries).
  if (entry.intent_table_id != 0) {
    RestoreTableDataIntentLocked(state, txn, txn_id, entry.intent_table_id,
                                 entry.prev_intent_mask, contended_keys,
                                 strong_decrements);
  }
}

void LockManager::TryEscalateTableDataLock(uint64_t txn_id,
                                           uint32_t session_pid,
                                           uint32_t table_id,
                                           RowLockMode target_mode) {
  const size_t threshold = state_->config.row_lock_escalation_threshold;
  if (threshold == 0 || table_id == 0) {
    return;
  }

  const std::string table_data_key = EncodeTableDataLockKey(table_id);
  const size_t strong_bucket = StrongLockBucketIndex(table_data_key);
  const size_t ts_idx = TxnShardIndex(txn_id);
  const size_t tbl_ks_idx = KeyShardIndex(table_data_key);

  // Pass (a): Block any new weak fast-path intent lockers on `strong_bucket`
  // before transferring existing fast-path intents into `key_shards[tbl_ks]`.
  ScopedStrongBucketGuard strong_guard(*state_, strong_bucket);

  // Pass (b): Sweep `txn_shards[0..63]` in strictly ascending L1 order ->
  // `key_shards[tbl_ks]` (L2), then release all locks.
  TransferFastPathLocksForKey(*state_, table_data_key);

  struct FreedTupleKey {
    std::string key;
    size_t shard_idx = 0;
  };
  std::vector<FreedTupleKey> freed_keys;
  std::vector<ContendedKeyRef> contended_keys;
  uint64_t freed_count = 0;
  uint64_t freed_bytes = 0;
  bool escalated = false;

  // Pass (c): Lock `txn_shards[ts]` (L1) -> `key_shards[tbl_ks]` (L2) to check
  // non-blocking availability of `target_mode` and atomically swap held tuple
  // locks for the escalated table data lock.
  {
    TxnShard& txn_shard = state_->txn_shards[ts_idx];
    KeyShard& tbl_key_shard = state_->key_shards[tbl_ks_idx];

    std::unique_lock<std::mutex> txn_lock(txn_shard.mu);
    const auto txn_it = txn_shard.txns.find(txn_id);
    if (txn_it == txn_shard.txns.end()) {
      return;
    }

    TxnLockState& txn = txn_it->second;
    const auto info_it = txn.row_locks_by_table.find(table_id);
    if (info_it == txn.row_locks_by_table.end()) {
      return;
    }

    TableRowLockInfo& info = info_it->second;
    if (info.count < info.next_retry_at) {
      return;
    }

    // Re-evaluate `target_mode` from the live intent mask in case a write lock
    // upgraded `intent_mask` after escalation was triggered.
    target_mode =
        ((info.intent_mask & LockModeBit(RowLockMode::ROW_EXCLUSIVE)) != 0)
            ? RowLockMode::ACCESS_EXCLUSIVE
            : RowLockMode::SHARE_LOCK;
    if ((info.escalated_mode_mask & LockDominatedByMask(target_mode)) != 0) {
      return;
    }

    std::unique_lock<std::mutex> tbl_key_lock(tbl_key_shard.mu);

    // Defensive: ensure this transaction's own intent is materialized in L2.
    if (auto fp_idx = txn.FindFastPathSlotIndex(table_data_key);
        fp_idx.has_value()) {
      TransferSingleFastPathSlotLocked(txn_shard, txn, txn_id, *fp_idx,
                                       tbl_key_shard);
    }

    auto [bucket_it, inserted] = tbl_key_shard.table.try_emplace(
        table_data_key,
        LockBucket{table_id, LockResourceKind::RELATION, {}, {}});
    (void)inserted;
    LockBucket& bucket = bucket_it->second;

    if (!CanGrantLocked(bucket, txn_id, target_mode)) {
      // Contended by another transaction's intent or escalated lock: skip
      // cleanly with ZERO waiting / ZERO deadlock risk and back off by another
      // full `threshold` interval.
      tbl_key_lock.unlock();
      const uint32_t stride = static_cast<uint32_t>(
          std::min<size_t>(threshold, std::numeric_limits<uint32_t>::max() -
                                          static_cast<size_t>(info.count)));
      info.next_retry_at = info.count + stride;
      const uint32_t cur_count = info.count;
      const uint32_t next_retry = info.next_retry_at;
      AddShardStatLocked(txn_shard.stat_row_lock_escalation_skips, 1);
      txn_lock.unlock();

      RSQL_LOG(TXN, DEBUG, "lock_escalation_skipped_contended",
               KV("txn_id", txn_id), KV("table_id", table_id),
               KV("mode", RowLockModeName(target_mode)),
               KV("row_locks", cur_count), KV("next_retry_at", next_retry));
      return;
    }

    // Uncontended: grant `target_mode` on `table_data_key`.
    const uint8_t target_bit = LockModeBit(target_mode);
    bucket.table_id = table_id;
    bucket.kind = LockResourceKind::RELATION;

    auto& holder = bucket.holders[txn_id];
    const uint8_t prev_tbl_mask = holder.mode_mask;
    holder.mode_mask = static_cast<uint8_t>(holder.mode_mask | target_bit);
    if (session_pid != 0) {
      holder.session_pid = session_pid;
    } else if (holder.session_pid == 0 && txn.session_pid != 0) {
      holder.session_pid = txn.session_pid;
    }

    auto& held = txn.held_locks[table_data_key];
    held.mode_mask = holder.mode_mask;
    held.table_id = table_id;
    held.kind = LockResourceKind::RELATION;
    if (!held.has_strong_ref) {
      held.has_strong_ref = true;
      txn.strong_bucket_counts[strong_bucket] += 1;
      strong_guard.Disarm();
    }

    if (prev_tbl_mask != 0 && holder.mode_mask != prev_tbl_mask &&
        !bucket.waiters.empty()) {
      contended_keys.push_back(ContendedKeyRef{table_data_key, tbl_ks_idx});
    }

    info.escalated_mode_mask =
        static_cast<uint8_t>(info.escalated_mode_mask | target_bit);
    info.retain_escalated_for_txn = info.retain_escalated_for_txn ||
                                    (info.committed_stmt_count > 0) ||
                                    !txn.savepoint_undo_marks.empty();

    // Non-destructive undo: mark all superseded tuple undo entries for
    // `table_id` as `skipped = true` in-place so raw offsets in
    // `stmt_undo_mark`, `savepoint_undo_marks`, and `CaptureUndoMark()` never
    // shift, and capture the earliest superseded `undo_log` index so partial
    // `RollbackToUndoMark(mark)` (`mark > first_superseded_idx`) preserves the
    // escalated lock while full rollback (`mark <= first_superseded_idx`)
    // releases it cleanly.
    size_t first_superseded_idx = txn.undo_log.size();
    for (size_t idx = 0; idx < txn.undo_log.size(); ++idx) {
      LockUndoEntry& ue = txn.undo_log[idx];
      if (!ue.skipped && ue.tuple_table_id == table_id) {
        if (first_superseded_idx == txn.undo_log.size()) {
          first_superseded_idx = idx;
        }
        ue.skipped = true;
      }
    }

    if (!info.retain_escalated_for_txn) {
      if (!info.has_stmt_escalation) {
        info.has_stmt_escalation = true;
        info.stmt_escalation_base_mark = first_superseded_idx;
      } else {
        info.stmt_escalation_base_mark =
            std::min(info.stmt_escalation_base_mark, first_superseded_idx);
      }
    } else {
      info.has_stmt_escalation = false;
    }

    // Collect every held `TUPLE` lock belonging to `table_id` and remove them
    // from `txn.held_locks` before releasing L2 & L1.
    freed_keys.reserve(info.count);
    for (const auto& [k, entry] : txn.held_locks) {
      if (entry.kind == LockResourceKind::TUPLE && entry.table_id == table_id) {
        freed_bytes += EstimateRowLockBytes(k.size());
        ++freed_count;
        freed_keys.push_back(FreedTupleKey{k, KeyShardIndex(k)});
      }
    }
    for (const FreedTupleKey& fk : freed_keys) {
      txn.held_locks.erase(fk.key);
    }

    info.count = 0;
    info.committed_stmt_count = 0;
    info.next_retry_at = static_cast<uint32_t>(
        std::min<size_t>(threshold, std::numeric_limits<uint32_t>::max()));

    if (freed_count > 0) {
      SubShardStatLocked(txn_shard.stat_row_lock_count, freed_count);
      SubShardStatLocked(txn_shard.stat_row_lock_memory_bytes, freed_bytes);
    }
    AddShardStatLocked(txn_shard.stat_row_lock_escalations, 1);
    escalated = true;
  }

  // Pass (d): Sweep freed tuple keys grouped by strictly ascending L2 shard
  // index (zero L1 lock held!). Incoming conflicting transactions are already
  // serialized behind our granted `target_mode` on `table_data_key`.
  std::sort(freed_keys.begin(), freed_keys.end(),
            [](const FreedTupleKey& a, const FreedTupleKey& b) {
              if (a.shard_idx != b.shard_idx) {
                return a.shard_idx < b.shard_idx;
              }
              return a.key < b.key;
            });

  size_t i = 0;
  while (i < freed_keys.size()) {
    const size_t shard_idx = freed_keys[i].shard_idx;
    KeyShard& key_shard = state_->key_shards[shard_idx];
    std::lock_guard<std::mutex> key_lock(key_shard.mu);

    while (i < freed_keys.size() && freed_keys[i].shard_idx == shard_idx) {
      if (const auto bucket_it = key_shard.table.find(freed_keys[i].key);
          bucket_it != key_shard.table.end()) {
        bucket_it->second.holders.erase(txn_id);
        if (!bucket_it->second.waiters.empty()) {
          contended_keys.push_back(
              ContendedKeyRef{freed_keys[i].key, shard_idx});
        } else if (bucket_it->second.holders.empty()) {
          key_shard.table.erase(bucket_it);
        }
      }
      ++i;
    }
  }

  RefreshWfgAndNotifyContended(std::move(contended_keys));

  if (escalated) {
    RecordFlightEvent(LogComp::TXN, FlightEvent::LOCK_ESCALATED,
                      static_cast<int64_t>(table_id),
                      static_cast<int64_t>(freed_count),
                      static_cast<int64_t>(freed_bytes));
    RSQL_LOG(TXN, INFO, "lock_escalated", KV("txn_id", txn_id),
             KV("table_id", table_id), KV("mode", RowLockModeName(target_mode)),
             KV("freed_locks", freed_count), KV("freed_bytes", freed_bytes));
  }
}

Result<LockAcquireOutcome> LockManager::Acquire(
    uint64_t txn_id, uint32_t session_pid, uint32_t table_id,
    std::string_view logical_key, RowLockMode mode, LockWaitPolicy wait_policy,
    SessionActivity* activity, uint64_t lock_timeout_ms, LockResourceKind kind,
    uint64_t delegating_owner_id) {
  const size_t threshold = state_->config.row_lock_escalation_threshold;

  // Non-TUPLE locks (MDL / OBJECT / RELATION) or TUPLE locks without escalation
  // enabled proceed straight through `AcquireInternal()`.
  if (kind != LockResourceKind::TUPLE || table_id == 0 || threshold == 0) {
    return AcquireInternal(txn_id, session_pid, table_id, logical_key, mode,
                           wait_policy, activity, lock_timeout_ms, kind,
                           /*record_undo=*/true, /*intent_table_id=*/0,
                           /*prev_intent_mask=*/0,
                           /*should_escalate_out=*/nullptr,
                           /*escalate_target_out=*/nullptr,
                           delegating_owner_id);
  }

  // ---------------------------------------------------------------------------
  // TUPLE Acquire Flow with Unified Table Data-Lock Intent & Escalation
  // ---------------------------------------------------------------------------
  const size_t txn_shard_idx = TxnShardIndex(txn_id);
  TxnShard& txn_shard = state_->txn_shards[txn_shard_idx];
  const RowLockMode intent_mode = (mode == RowLockMode::ACCESS_SHARE)
                                      ? RowLockMode::ACCESS_SHARE
                                      : RowLockMode::ROW_EXCLUSIVE;
  const uint8_t intent_bit = LockModeBit(intent_mode);

  bool intent_acquired_here = false;
  bool need_slow_intent = false;
  uint8_t prev_intent_mask = 0;
  std::string table_data_key;

  // Step 1 & Step 2A: Under `TxnShard::mu` (L1), check O(1) escalated-lock
  // fast path and, if needed, record the matching table data-lock intent in
  // `fp_slots_` with ZERO `KeyShard::mu` contention when uncontended.
  {
    std::lock_guard<std::mutex> txn_lock(txn_shard.mu);
    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    auto txn_it = txn_shard.txns.find(txn_id);
    if (txn_it != txn_shard.txns.end()) {
      if (const auto info_it = txn_it->second.row_locks_by_table.find(table_id);
          info_it != txn_it->second.row_locks_by_table.end()) {
        if ((info_it->second.escalated_mode_mask & LockDominatedByMask(mode)) !=
            0) {
          // Already hold a dominating escalated table data lock: O(1) grant!
          return LockAcquireOutcome::ACQUIRED;
        }
        prev_intent_mask = info_it->second.intent_mask;
      }
    }

    if ((prev_intent_mask & LockDominatedByMask(intent_mode)) == 0) {
      table_data_key = EncodeTableDataLockKey(table_id);
      const size_t strong_bucket = StrongLockBucketIndex(table_data_key);
      const bool strong_idle = (state_->strong_lock_counts_[strong_bucket].load(
                                    std::memory_order_seq_cst) == 0);

      if (strong_idle) {
        TxnLockState& txn = (txn_it != txn_shard.txns.end())
                                ? txn_it->second
                                : txn_shard.txns[txn_id];
        if (session_pid != 0) {
          txn.session_pid = session_pid;
        }

        if (!txn.held_locks.contains(table_data_key)) {
          if (auto fp_idx = txn.FindFastPathSlotIndex(table_data_key);
              fp_idx.has_value()) {
            txn.fp_slots_[*fp_idx].mode_mask = static_cast<uint8_t>(
                txn.fp_slots_[*fp_idx].mode_mask | intent_bit);
            txn.row_locks_by_table[table_id].intent_mask =
                static_cast<uint8_t>(prev_intent_mask | intent_bit);
            AddShardStatLocked(txn_shard.stat_fast_path_acquires, 1);
            intent_acquired_here = true;
          } else if (txn.fp_count_ < kFastPathSlots) {
            txn.fp_slots_[txn.fp_count_++] =
                FastPathSlot{table_data_key, table_id,
                             LockResourceKind::RELATION, intent_bit};
            txn.row_locks_by_table[table_id].intent_mask =
                static_cast<uint8_t>(prev_intent_mask | intent_bit);
            AddShardStatLocked(txn_shard.stat_fast_path_acquires, 1);
            intent_acquired_here = true;
          } else {
            need_slow_intent = true;
          }
        } else {
          need_slow_intent = true;
        }
      } else {
        need_slow_intent = true;
      }
    }
  }

  // Step 2B: Slow-path table data-lock intent acquisition when another
  // transaction holds/attempts an escalated lock (or all 16 fast-path slots
  // are occupied), providing full WFG deadlock detection and timeout handling.
  if (need_slow_intent) {
    auto intent_res = AcquireInternal(
        txn_id, session_pid, table_id, table_data_key, intent_mode, wait_policy,
        activity, lock_timeout_ms, LockResourceKind::RELATION,
        /*record_undo=*/false, /*intent_table_id=*/0, /*prev_intent_mask=*/0,
        /*should_escalate_out=*/nullptr, /*escalate_target_out=*/nullptr,
        delegating_owner_id);
    if (!intent_res.ok() || intent_res.value() == LockAcquireOutcome::SKIPPED) {
      return intent_res;
    }

    {
      std::lock_guard<std::mutex> txn_lock(txn_shard.mu);
      txn_shard.txns[txn_id].row_locks_by_table[table_id].intent_mask =
          static_cast<uint8_t>(prev_intent_mask | intent_bit);
    }
    intent_acquired_here = true;
  }

  // Step 3: Acquire the individual `TUPLE` lock, attaching any Step-2 intent
  // delta directly to the tuple's `LockUndoEntry` so `undo_log.back().key`
  // remains `logical_key` for `RollbackUncommittedLock()`.
  bool should_escalate = false;
  RowLockMode escalate_target_mode = RowLockMode::ACCESS_EXCLUSIVE;
  auto tuple_res = AcquireInternal(
      txn_id, session_pid, table_id, logical_key, mode, wait_policy, activity,
      lock_timeout_ms, LockResourceKind::TUPLE, /*record_undo=*/true,
      /*intent_table_id=*/intent_acquired_here ? table_id : 0,
      /*prev_intent_mask=*/prev_intent_mask, &should_escalate,
      &escalate_target_mode, delegating_owner_id);

  if (!tuple_res.ok() || tuple_res.value() == LockAcquireOutcome::SKIPPED) {
    // Unwind any Step-2 intent acquired/upgraded for this failed or skipped
    // tuple lock so no stale `ROW_EXCLUSIVE` intent leaks.
    if (intent_acquired_here) {
      std::vector<ContendedKeyRef> contended_keys;
      std::vector<size_t> strong_decrements;
      {
        std::lock_guard<std::mutex> txn_lock(txn_shard.mu);
        if (const auto txn_it = txn_shard.txns.find(txn_id);
            txn_it != txn_shard.txns.end()) {
          RestoreTableDataIntentLocked(*state_, txn_it->second, txn_id,
                                       table_id, prev_intent_mask,
                                       &contended_keys, &strong_decrements);
          if (txn_it->second.IsEmpty()) {
            txn_shard.txns.erase(txn_it);
          }
        }
      }
      ApplyStrongBucketDecrements(*state_, strong_decrements);
      RefreshWfgAndNotifyContended(std::move(contended_keys));
    }
    return tuple_res;
  }

  // Step 4: Non-blocking escalation trigger strictly outside all mutexes.
  if (should_escalate) {
    TryEscalateTableDataLock(txn_id, session_pid, table_id,
                             escalate_target_mode);
  }

  return LockAcquireOutcome::ACQUIRED;
}

Result<LockAcquireOutcome> LockManager::AcquireInternal(
    uint64_t txn_id, uint32_t session_pid, uint32_t table_id,
    std::string_view logical_key, RowLockMode mode, LockWaitPolicy wait_policy,
    SessionActivity* activity, uint64_t lock_timeout_ms, LockResourceKind kind,
    bool record_undo, uint32_t intent_table_id, uint8_t prev_intent_mask,
    bool* should_escalate_out, RowLockMode* escalate_target_out,
    uint64_t delegating_owner_id) {
  const size_t txn_shard_idx = TxnShardIndex(txn_id);
  const size_t key_shard_idx = KeyShardIndex(logical_key);
  TxnShard& txn_shard = state_->txn_shards[txn_shard_idx];
  KeyShard& key_shard = state_->key_shards[key_shard_idx];

  const bool is_weak_fast_path_mdl =
      IsFastPathMdlKind(kind) && IsWeakFastPathMode(mode);
  const bool is_strong_fast_path_mdl =
      IsFastPathMdlKind(kind) && IsStrongFastPathMode(mode);

  // ---------------------------------------------------------------------------
  // Phase 0: Weak MDL Fast Path (`RELATION` + `OBJECT`, `TxnShard::mu` L1 ONLY)
  // ---------------------------------------------------------------------------
  // Both `RELATION` (`mdl:tbl:...`) and `OBJECT` (`mdl:sch:...`, `mdl:idx:...`,
  // `mdl:seq:...`, `mdl:typ:...`, `mdl:stx:...`) weak locks (`ACCESS_SHARE`,
  // `ROW_EXCLUSIVE`) are eligible whenever no strong locker (`SHARE_LOCK`,
  // `SHARE_ROW_EXCLUSIVE`, `ACCESS_EXCLUSIVE`) holds/requests `strong_bucket`.
  // `FastPathSlot::kind` preserves `RELATION` vs `OBJECT` verbatim across
  // `Snapshot()` and lazy `TransferFastPathLocksForKey()`.
  if (is_weak_fast_path_mdl) {
    const size_t strong_bucket = StrongLockBucketIndex(logical_key);
    std::lock_guard<std::mutex> txn_lock(txn_shard.mu);

    if (activity != nullptr) {
      if (Status st = activity->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    if (state_->strong_lock_counts_[strong_bucket].load(
            std::memory_order_seq_cst) == 0) {
      auto txn_it = txn_shard.txns.find(txn_id);
      const bool already_in_held =
          (txn_it != txn_shard.txns.end() &&
           txn_it->second.held_locks.contains(logical_key));

      if (!already_in_held) {
        TxnLockState& txn = (txn_it != txn_shard.txns.end())
                                ? txn_it->second
                                : txn_shard.txns[txn_id];
        if (session_pid != 0) {
          txn.session_pid = session_pid;
        }

        const uint8_t req_bit = LockModeBit(mode);
        if (auto fp_idx = txn.FindFastPathSlotIndex(logical_key);
            fp_idx.has_value()) {
          FastPathSlot& slot = txn.fp_slots_[*fp_idx];
          if (slot.table_id == 0 && table_id != 0) {
            slot.table_id = table_id;
          }
          if ((slot.mode_mask & LockDominatedByMask(mode)) == 0) {
            const uint8_t prev_mask = slot.mode_mask;
            slot.mode_mask = static_cast<uint8_t>(prev_mask | req_bit);
            if (record_undo) {
              LockUndoEntry undo;
              undo.prev_mask = prev_mask;
              undo.fp_slot_idx = static_cast<uint8_t>(*fp_idx);
              txn.undo_log.push_back(std::move(undo));
            }
          }
          AddShardStatLocked(txn_shard.stat_fast_path_acquires, 1);
          return LockAcquireOutcome::ACQUIRED;
        }

        if (txn.fp_count_ < kFastPathSlots) {
          const uint8_t slot_idx = txn.fp_count_++;
          txn.fp_slots_[slot_idx] =
              FastPathSlot{std::string(logical_key), table_id, kind, req_bit};
          if (record_undo) {
            LockUndoEntry undo;
            undo.prev_mask = 0;
            undo.fp_slot_idx = slot_idx;
            txn.undo_log.push_back(std::move(undo));
          }
          AddShardStatLocked(txn_shard.stat_fast_path_acquires, 1);
          return LockAcquireOutcome::ACQUIRED;
        }
      }
    }
  }

  // ---------------------------------------------------------------------------
  // Strong MDL Lock Preparation: Pin `strong_lock_counts_[b]` & Transfer
  // ---------------------------------------------------------------------------
  // Declared strictly before any Phase 1 / Phase 2 mutexes so error exits
  // always unlock `KeyShard::mu`, `TxnShard::mu`, and `wfg_mu` BEFORE
  // decrementing `strong_lock_counts_[b]`.
  std::optional<ScopedStrongBucketGuard> strong_guard;
  if (is_strong_fast_path_mdl) {
    strong_guard.emplace(*state_, StrongLockBucketIndex(logical_key));
    TransferFastPathLocksForKey(*state_, logical_key);
  }

  const GrantContext grant_ctx{
      .strong_guard = strong_guard.has_value() ? &(*strong_guard) : nullptr,
      .record_undo = record_undo,
      .intent_table_id = intent_table_id,
      .prev_intent_mask = prev_intent_mask,
      .should_escalate_out = should_escalate_out,
      .escalate_target_out = escalate_target_out,
  };

  // Helper ensuring this transaction never holds `logical_key` simultaneously
  // in `fp_slots_` and `held_locks` (caller holds L1 `txn_shard.mu` and L2
  // `key_shard.mu`).
  auto ensure_self_fp_transferred_locked = [&]() {
    if (const auto t_it = txn_shard.txns.find(txn_id);
        t_it != txn_shard.txns.end()) {
      if (auto fp_idx = t_it->second.FindFastPathSlotIndex(logical_key);
          fp_idx.has_value()) {
        TransferSingleFastPathSlotLocked(txn_shard, t_it->second, txn_id,
                                         *fp_idx, key_shard);
      }
    }
  };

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

    ensure_self_fp_transferred_locked();

    auto bucket_it = key_shard.table.find(logical_key);
    if (bucket_it == key_shard.table.end()) {
      auto [inserted_it, inserted] = key_shard.table.emplace(
          std::string(logical_key), LockBucket{table_id, kind, {}, {}});
      (void)inserted;
      (void)GrantLockLocked(*state_, txn_shard, inserted_it->second, txn_id,
                            session_pid, table_id, kind, logical_key, mode,
                            grant_ctx);
      return LockAcquireOutcome::ACQUIRED;
    }

    if (CanGrantLocked(bucket_it->second, txn_id, mode)) {
      hot_upgrade_with_waiters = GrantLockLocked(
          *state_, txn_shard, bucket_it->second, txn_id, session_pid, table_id,
          kind, logical_key, mode, grant_ctx);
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
          { std::lock_guard<std::mutex> g(shard.mu); }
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

  ensure_self_fp_transferred_locked();

  // Re-check availability after acquiring full L0 -> L1 -> L2 order (holder
  // may have released while `wait_guard` was installed).
  auto initial_it = key_shard.table.find(logical_key);
  if (initial_it == key_shard.table.end()) {
    auto [inserted_it, inserted] = key_shard.table.emplace(
        std::string(logical_key), LockBucket{table_id, kind, {}, {}});
    (void)inserted;
    (void)GrantLockLocked(*state_, txn_shard, inserted_it->second, txn_id,
                          session_pid, table_id, kind, logical_key, mode,
                          grant_ctx);
    return LockAcquireOutcome::ACQUIRED;
  }

  if (initial_it->second.table_id == 0 && table_id != 0) {
    initial_it->second.table_id = table_id;
  }

  if (CanGrantLocked(initial_it->second, txn_id, mode)) {
    const bool expanded = GrantLockLocked(
        *state_, txn_shard, initial_it->second, txn_id, session_pid, table_id,
        kind, logical_key, mode, grant_ctx);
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
  if (HasCycleLocked(*state_, txn_id, recorded_blockers, delegating_owner_id)) {
    const uint64_t first_blocker =
        recorded_blockers.empty() ? 0u : *recorded_blockers.begin();
    const size_t blocker_count = recorded_blockers.size();
    // Release L2 -> L1 -> L0 strictly before logging.
    key_lock.unlock();
    txn_lock.unlock();
    wfg_lock.unlock();
    RecordFlightEvent(LogComp::TXN, FlightEvent::DEADLOCK_DETECTED,
                      static_cast<int64_t>(table_id),
                      static_cast<int64_t>(first_blocker),
                      static_cast<int64_t>(blocker_count));
    RSQL_LOG(TXN, WARN, "deadlock_detected", KV("victim_txn_id", txn_id),
             KV("victim_pid", session_pid), KV("table_id", table_id),
             KV("mode", RowLockModeName(mode)),
             KV("blocker_txn_id", first_blocker),
             KV("blocker_count", blocker_count));
    return Status::Error(SqlState::DEADLOCK_DETECTED, "deadlock detected");
  }

  if (lock_deadline_ns != 0 && NowSteadyNs() >= lock_deadline_ns) {
    const uint64_t first_blocker =
        recorded_blockers.empty() ? 0u : *recorded_blockers.begin();
    key_lock.unlock();
    txn_lock.unlock();
    wfg_lock.unlock();
    RecordFlightEvent(LogComp::TXN, FlightEvent::LOCK_TIMEOUT,
                      static_cast<int64_t>(table_id),
                      static_cast<int64_t>(lock_timeout_ms),
                      static_cast<int64_t>(first_blocker));
    RSQL_LOG(
        TXN, WARN, "lock_timeout", KV("txn_id", txn_id), KV("pid", session_pid),
        KV("table_id", table_id), KV("mode", RowLockModeName(mode)),
        KV("timeout_ms", lock_timeout_ms), KV("blocker_txn_id", first_blocker));
    return Status::Error(SqlState::LOCK_NOT_AVAILABLE,
                         "canceling statement due to lock timeout");
  }

  initial_it->second.waiters.push_back(
      WaitEntry{txn_id, session_pid, mode, wait_start_pg_usecs});
  state_->wait_for[txn_id] = recorded_blockers;
  if (delegating_owner_id != 0 && delegating_owner_id != txn_id) {
    state_->wait_for[delegating_owner_id].insert(txn_id);
  }

  auto erase_delegated_edge_locked = [&]() {
    if (delegating_owner_id == 0 || delegating_owner_id == txn_id) {
      return;
    }
    if (auto del_it = state_->wait_for.find(delegating_owner_id);
        del_it != state_->wait_for.end()) {
      del_it->second.erase(txn_id);
      if (del_it->second.empty()) {
        state_->wait_for.erase(del_it);
      }
    }
  };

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
    erase_delegated_edge_locked();

    if (const auto txn_it = txn_shard.txns.find(txn_id);
        txn_it != txn_shard.txns.end()) {
      txn_it->second.waiting_key.clear();
      if (txn_it->second.IsEmpty()) {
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
      erase_delegated_edge_locked();
      if (const auto txn_it = txn_shard.txns.find(txn_id);
          txn_it != txn_shard.txns.end()) {
        txn_it->second.waiting_key.clear();
      }
      auto [inserted_it, inserted] = key_shard.table.emplace(
          std::string(logical_key), LockBucket{table_id, kind, {}, {}});
      (void)inserted;
      (void)GrantLockLocked(*state_, txn_shard, inserted_it->second, txn_id,
                            session_pid, table_id, kind, logical_key, mode,
                            grant_ctx);
      return LockAcquireOutcome::ACQUIRED;
    }

    if (CanGrantLocked(it->second, txn_id, mode)) {
      std::erase_if(it->second.waiters,
                    [&](const WaitEntry& w) { return w.txn_id == txn_id; });
      state_->wait_for.erase(txn_id);
      erase_delegated_edge_locked();
      if (const auto txn_it = txn_shard.txns.find(txn_id);
          txn_it != txn_shard.txns.end()) {
        txn_it->second.waiting_key.clear();
      }
      (void)GrantLockLocked(*state_, txn_shard, it->second, txn_id, session_pid,
                            table_id, kind, logical_key, mode, grant_ctx);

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
      const uint64_t first_blocker =
          recorded_blockers.empty() ? 0u : *recorded_blockers.begin();
      bool notify = false;
      cleanup_waiter_locked(&notify);
      key_lock.unlock();
      txn_lock.unlock();
      wfg_lock.unlock();
      if (notify) {
        key_shard.cv.notify_all();
      }
      RecordFlightEvent(LogComp::TXN, FlightEvent::LOCK_TIMEOUT,
                        static_cast<int64_t>(table_id),
                        static_cast<int64_t>(lock_timeout_ms),
                        static_cast<int64_t>(first_blocker));
      RSQL_LOG(TXN, WARN, "lock_timeout", KV("txn_id", txn_id),
               KV("pid", session_pid), KV("table_id", table_id),
               KV("mode", RowLockModeName(mode)),
               KV("timeout_ms", lock_timeout_ms),
               KV("blocker_txn_id", first_blocker));
      return Status::Error(SqlState::LOCK_NOT_AVAILABLE,
                           "canceling statement due to lock timeout");
    }

    // Still blocked: recompute direct blockers and check for dynamic cycles.
    recorded_blockers = ComputeDirectBlockersLocked(it->second, txn_id, mode);
    if (HasCycleLocked(*state_, txn_id, recorded_blockers,
                       delegating_owner_id)) {
      const uint64_t first_blocker =
          recorded_blockers.empty() ? 0u : *recorded_blockers.begin();
      const size_t blocker_count = recorded_blockers.size();
      bool notify = false;
      cleanup_waiter_locked(&notify);
      key_lock.unlock();
      txn_lock.unlock();
      wfg_lock.unlock();
      if (notify) {
        key_shard.cv.notify_all();
      }
      RecordFlightEvent(LogComp::TXN, FlightEvent::DEADLOCK_DETECTED,
                        static_cast<int64_t>(table_id),
                        static_cast<int64_t>(first_blocker),
                        static_cast<int64_t>(blocker_count));
      RSQL_LOG(TXN, WARN, "deadlock_detected", KV("victim_txn_id", txn_id),
               KV("victim_pid", session_pid), KV("table_id", table_id),
               KV("mode", RowLockModeName(mode)),
               KV("blocker_txn_id", first_blocker),
               KV("blocker_count", blocker_count));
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
  for (auto& [table_id, info] : txn.row_locks_by_table) {
    (void)table_id;
    info.committed_stmt_count = info.count;
    if (info.escalated_mode_mask != 0) {
      info.retain_escalated_for_txn = true;
      info.has_stmt_escalation = false;
    }
  }

  if (txn.savepoint_undo_marks.empty()) {
    // Zero-growth fast path when no savepoints are active: earlier statement
    // locks remain in `held_locks` / `fp_slots_` until `ReleaseAll()`.
    txn.undo_log.clear();
    txn.stmt_undo_mark = 0;
  } else {
    txn.stmt_undo_mark = txn.undo_log.size();
  }
}

void LockManager::RollbackToUndoMarkLocked(
    State& state, TxnShard& txn_shard, uint64_t txn_id, size_t mark,
    std::vector<ContendedKeyRef>* contended_keys,
    std::vector<size_t>* strong_decrements) {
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
    UndoEntryLocked(state, txn_shard, txn, txn_id, rec, contended_keys,
                    strong_decrements);
  }

  // Release any non-retained single-statement escalated table data lock ONLY
  // when `effective_mark` unwound to or past the earliest tuple entry it
  // replaced (`effective_mark <= stmt_escalation_base_mark`). Partial undo
  // marks (`effective_mark > stmt_escalation_base_mark`) preserve the escalated
  // lock so earlier accepted rows remain protected until full statement
  // rollback or transaction end.
  std::vector<uint32_t> escalated_tables_to_release;
  for (const auto& [table_id, info] : txn.row_locks_by_table) {
    if (info.has_stmt_escalation && !info.retain_escalated_for_txn &&
        effective_mark <= info.stmt_escalation_base_mark) {
      escalated_tables_to_release.push_back(table_id);
    }
  }
  for (uint32_t table_id : escalated_tables_to_release) {
    ReleaseEscalatedTableLockLocked(state, txn, txn_id, table_id,
                                    contended_keys, strong_decrements);
  }

  if (txn.IsEmpty()) {
    txn_shard.txns.erase(it);
  }
}

void LockManager::RollbackStatement(uint64_t txn_id) {
  std::vector<ContendedKeyRef> contended_keys;
  std::vector<size_t> strong_decrements;
  {
    TxnShard& txn_shard = state_->txn_shards[TxnShardIndex(txn_id)];
    std::lock_guard<std::mutex> lk(txn_shard.mu);
    RollbackToUndoMarkLocked(*state_, txn_shard, txn_id, /*mark=*/0,
                             &contended_keys, &strong_decrements);
  }

  ApplyStrongBucketDecrements(*state_, strong_decrements);
  RefreshWfgAndNotifyContended(std::move(contended_keys));
}

void LockManager::Savepoint(uint64_t txn_id) {
  TxnShard& txn_shard = state_->txn_shards[TxnShardIndex(txn_id)];
  std::lock_guard<std::mutex> lk(txn_shard.mu);

  // Always create `TxnLockState` so `savepoint_undo_marks` stays in 1:1
  // index lockstep with `TxnWriteBuffer::savepoints_`, even before any lock
  // has been acquired. Any table already escalated before this savepoint is
  // promoted to transaction-lifetime retention so subsequent rollbacks cannot
  // drop it.
  TxnLockState& txn = txn_shard.txns[txn_id];
  for (auto& [table_id, info] : txn.row_locks_by_table) {
    (void)table_id;
    if (info.escalated_mode_mask != 0) {
      info.retain_escalated_for_txn = true;
      info.has_stmt_escalation = false;
    }
  }
  txn.savepoint_undo_marks.push_back(txn.undo_log.size());
}

void LockManager::RollbackToSavepoint(uint64_t txn_id, size_t target_depth) {
  std::vector<ContendedKeyRef> contended_keys;
  std::vector<size_t> strong_decrements;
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
      UndoEntryLocked(*state_, txn_shard, txn, txn_id, rec, &contended_keys,
                      &strong_decrements);
    }

    // PostgreSQL semantics: keep the target savepoint active for subsequent
    // rollbacks while destroying any inner savepoints created after it.
    txn.savepoint_undo_marks.resize(target_depth + 1);
    txn.stmt_undo_mark = txn.undo_log.size();
  }

  ApplyStrongBucketDecrements(*state_, strong_decrements);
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
  if (txn.IsEmpty()) {
    txn_shard.txns.erase(it);
  }
}

void LockManager::RollbackUncommittedLock(uint64_t txn_id,
                                          std::string_view logical_key) {
  std::vector<ContendedKeyRef> contended_keys;
  std::vector<size_t> strong_decrements;
  {
    TxnShard& txn_shard = state_->txn_shards[TxnShardIndex(txn_id)];
    std::lock_guard<std::mutex> lk(txn_shard.mu);

    const auto it = txn_shard.txns.find(txn_id);
    if (it == txn_shard.txns.end()) {
      return;
    }

    TxnLockState& txn = it->second;
    if (!txn.undo_log.empty() && txn.undo_log.size() > txn.stmt_undo_mark &&
        !txn.undo_log.back().skipped &&
        txn.UndoEntryKey(txn.undo_log.back()) == logical_key) {
      LockUndoEntry rec = std::move(txn.undo_log.back());
      txn.undo_log.pop_back();
      UndoEntryLocked(*state_, txn_shard, txn, txn_id, rec, &contended_keys,
                      &strong_decrements);
      if (txn.IsEmpty()) {
        txn_shard.txns.erase(it);
      }
    }
  }

  ApplyStrongBucketDecrements(*state_, strong_decrements);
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
  std::vector<size_t> strong_decrements;
  {
    TxnShard& txn_shard = state_->txn_shards[TxnShardIndex(txn_id)];
    std::lock_guard<std::mutex> lk(txn_shard.mu);
    RollbackToUndoMarkLocked(*state_, txn_shard, txn_id, mark, &contended_keys,
                             &strong_decrements);
  }

  ApplyStrongBucketDecrements(*state_, strong_decrements);
  RefreshWfgAndNotifyContended(std::move(contended_keys));
}

void LockManager::ReleaseAll(uint64_t txn_id) {
  std::vector<ContendedKeyRef> contended_keys;
  std::vector<std::pair<size_t, uint32_t>> strong_decrements;
  {
    TxnShard& txn_shard = state_->txn_shards[TxnShardIndex(txn_id)];
    std::lock_guard<std::mutex> txn_lock(txn_shard.mu);

    const auto txn_it = txn_shard.txns.find(txn_id);
    if (txn_it == txn_shard.txns.end()) {
      return;
    }

    TxnLockState& txn = txn_it->second;
    strong_decrements.reserve(txn.strong_bucket_counts.size());
    for (const auto& [bucket, cnt] : txn.strong_bucket_counts) {
      strong_decrements.emplace_back(bucket, cnt);
    }

    uint64_t tuple_count = 0;
    uint64_t tuple_bytes = 0;

    // Release each materialized held lock by acquiring its `KeyShard::mu` (L2)
    // one shard at a time while holding `TxnShard::mu` (L1), strictly
    // respecting L1 -> L2 and never touching `wfg_mu` on the uncontended path.
    // Remaining `fp_slots_` release with ZERO `KeyShard::mu` locks!
    for (const auto& [key, held] : txn.held_locks) {
      if (held.kind == LockResourceKind::TUPLE) {
        ++tuple_count;
        tuple_bytes += EstimateRowLockBytes(key.size());
      }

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

    if (tuple_count > 0) {
      SubShardStatLocked(txn_shard.stat_row_lock_count, tuple_count);
      SubShardStatLocked(txn_shard.stat_row_lock_memory_bytes, tuple_bytes);
    }

    txn.fp_count_ = 0;
    txn_shard.txns.erase(txn_it);
  }

  for (const auto& [bucket, cnt] : strong_decrements) {
    state_->strong_lock_counts_[bucket].fetch_sub(cnt,
                                                  std::memory_order_seq_cst);
  }

  RefreshWfgAndNotifyContended(std::move(contended_keys));
}

std::vector<LockSnapshotEntry> LockManager::Snapshot() const {
  struct SortableEntry {
    std::string key;
    LockSnapshotEntry entry;
  };

  std::vector<SortableEntry> items;
  ankerl::unordered_dense::set<std::string> seen_granted_txn_keys;

  auto make_seen_tag = [](uint64_t txn_id, std::string_view key) {
    std::string tag;
    tag.reserve(sizeof(uint64_t) + key.size());
    for (int shift = 56; shift >= 0; shift -= 8) {
      tag.push_back(static_cast<char>((txn_id >> shift) & 0xFFu));
    }
    tag.append(key);
    return tag;
  };

  auto append_granted_modes = [&](std::string_view key, uint32_t table_id,
                                  uint64_t txn_id, uint32_t session_pid,
                                  LockResourceKind kind, uint8_t mode_mask) {
    const bool is_table_data_key = IsTableDataLockKey(key);
    for (uint8_t m = 1; m <= 6; ++m) {
      const auto mode = static_cast<RowLockMode>(m);
      const uint8_t bit = LockModeBit(mode);
      if ((mode_mask & bit) == 0) {
        continue;
      }
      const uint8_t strictly_stronger = static_cast<uint8_t>(
          LockDominatedByMask(mode) & static_cast<uint8_t>(~bit));
      if ((mode_mask & strictly_stronger) != 0) {
        continue;
      }

      // Hide un-escalated granted internal table data-lock intent locks so
      // `pg_locks` / `Snapshot()` counts remain exact and noise-free; escalated
      // table data locks (`SHARE_LOCK` / `ACCESS_EXCLUSIVE`) remain visible.
      if (is_table_data_key && !IsEscalatedTableMode(mode)) {
        continue;
      }

      items.push_back(SortableEntry{
          std::string(key),
          LockSnapshotEntry{
              table_id,
              txn_id,
              session_pid,
              mode,
              /*granted=*/true,
              /*wait_start_pg_usecs=*/std::nullopt,
              kind,
          },
      });
    }
  };

  // Pass 1: Scan each `KeyShard` one at a time (L2 only — `HolderInfo` carries
  // `session_pid`) to eliminate 64-shard stop-the-world stalls during
  // `SELECT * FROM pg_locks` under high OLTP concurrency.
  for (size_t i = 0; i < kNumKeyShards; ++i) {
    std::lock_guard<std::mutex> key_lock(state_->key_shards[i].mu);

    for (const auto& [key, bucket] : state_->key_shards[i].table) {
      for (const auto& [txn_id, holder_info] : bucket.holders) {
        seen_granted_txn_keys.insert(make_seen_tag(txn_id, key));
        append_granted_modes(key, bucket.table_id, txn_id,
                             holder_info.session_pid, bucket.kind,
                             holder_info.mode_mask);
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

  // Pass 2: Scan each `TxnShard` one at a time (L1 only) to surface live
  // fast-path weak `RELATION` and `OBJECT` locks that have never been
  // transferred to a `KeyShard`, skipping internal table data-lock intents and
  // any slot already seen in Pass 1 due to a concurrent transfer.
  for (size_t i = 0; i < kNumTxnShards; ++i) {
    std::lock_guard<std::mutex> txn_lock(state_->txn_shards[i].mu);

    for (const auto& [txn_id, txn_state] : state_->txn_shards[i].txns) {
      for (size_t slot_idx = 0; slot_idx < txn_state.fp_count_; ++slot_idx) {
        const FastPathSlot& slot = txn_state.fp_slots_[slot_idx];
        if (IsTableDataLockKey(slot.key)) {
          continue;
        }
        if (seen_granted_txn_keys.contains(make_seen_tag(txn_id, slot.key))) {
          continue;
        }
        append_granted_modes(slot.key, slot.table_id, txn_id,
                             txn_state.session_pid, slot.kind, slot.mode_mask);
      }
    }
  }

  // Harmonize placeholder `table_id == 0` entries when another holder or waiter
  // on the exact same lock key carries a resolved non-zero `table_id`.
  ankerl::unordered_dense::map<std::string_view, uint32_t> resolved_table_ids;
  for (const SortableEntry& item : items) {
    if (item.entry.table_id != 0) {
      resolved_table_ids.try_emplace(item.key, item.entry.table_id);
    }
  }
  if (!resolved_table_ids.empty()) {
    for (SortableEntry& item : items) {
      if (item.entry.table_id == 0) {
        if (const auto it = resolved_table_ids.find(item.key);
            it != resolved_table_ids.end()) {
          item.entry.table_id = it->second;
        }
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

bool LockManager::OwnerHoldsConflictingMode(uint64_t owner_id,
                                            LockResourceKind kind,
                                            std::string_view logical_key,
                                            RowLockMode requested_mode) const {
  if (owner_id == 0) {
    return false;
  }

  const uint8_t conflict_mask = LockConflictMask(requested_mode);
  const TxnShard& txn_shard = state_->txn_shards[TxnShardIndex(owner_id)];
  std::lock_guard<std::mutex> txn_lock(txn_shard.mu);

  const auto txn_it = txn_shard.txns.find(owner_id);
  if (txn_it == txn_shard.txns.end()) {
    return false;
  }

  const TxnLockState& txn = txn_it->second;
  if (auto fp_idx = txn.FindFastPathSlotIndex(logical_key);
      fp_idx.has_value()) {
    const FastPathSlot& slot = txn.fp_slots_[*fp_idx];
    if (slot.kind == kind && (slot.mode_mask & conflict_mask) != 0) {
      return true;
    }
  }

  if (const auto held_it = txn.held_locks.find(logical_key);
      held_it != txn.held_locks.end()) {
    if (held_it->second.kind == kind &&
        (held_it->second.mode_mask & conflict_mask) != 0) {
      return true;
    }
  }

  return false;
}

Status LockManager::DowngradeAndCoGrant(
    uint64_t from_owner_id, uint64_t to_owner_id, uint32_t to_session_pid,
    uint32_t table_id, LockResourceKind kind, std::string_view logical_key,
    RowLockMode co_mode) {
  if (from_owner_id == 0 || to_owner_id == 0 || from_owner_id == to_owner_id) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "DowngradeAndCoGrant requires distinct owners");
  }
  if (!IsWeakFastPathMode(co_mode)) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "DowngradeAndCoGrant target mode must be weak");
  }

  const size_t from_shard_idx = TxnShardIndex(from_owner_id);
  const size_t to_shard_idx = TxnShardIndex(to_owner_id);
  const size_t key_shard_idx = KeyShardIndex(logical_key);
  TxnShard& from_shard = state_->txn_shards[from_shard_idx];
  TxnShard& to_shard = state_->txn_shards[to_shard_idx];
  KeyShard& key_shard = state_->key_shards[key_shard_idx];

  std::vector<size_t> strong_decrements;
  std::vector<ContendedKeyRef> contended_keys;

  {
    // Obey strict L1(asc) -> L2 lock hierarchy across both TxnShards.
    std::unique_lock<std::mutex> lk1(
        state_->txn_shards[std::min(from_shard_idx, to_shard_idx)].mu);
    std::unique_lock<std::mutex> lk2;
    if (from_shard_idx != to_shard_idx) {
      lk2 = std::unique_lock<std::mutex>(
          state_->txn_shards[std::max(from_shard_idx, to_shard_idx)].mu);
    }
    std::lock_guard<std::mutex> key_lock(key_shard.mu);

    const uint8_t ae_bit = LockModeBit(RowLockMode::ACCESS_EXCLUSIVE);
    const auto from_txn_it = from_shard.txns.find(from_owner_id);
    if (from_txn_it == from_shard.txns.end()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "DowngradeAndCoGrant source owner holds no locks");
    }

    TxnLockState& from_txn = from_txn_it->second;
    const auto from_held_it = from_txn.held_locks.find(logical_key);
    const auto bucket_it = key_shard.table.find(logical_key);
    if (from_held_it == from_txn.held_locks.end() ||
        (from_held_it->second.mode_mask & ae_bit) == 0 ||
        bucket_it == key_shard.table.end()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "DowngradeAndCoGrant requires source owner to hold ACCESS_EXCLUSIVE");
    }

    LockBucket& bucket = bucket_it->second;
    const auto from_holder_it = bucket.holders.find(from_owner_id);
    if (from_holder_it == bucket.holders.end() ||
        (from_holder_it->second.mode_mask & ae_bit) == 0) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "DowngradeAndCoGrant source holder missing ACCESS_EXCLUSIVE");
    }

    // Materialize any fast-path slot on `to_owner_id` so the key never exists
    // simultaneously in `fp_slots_` and `held_locks`.
    TxnLockState& to_txn = to_shard.txns[to_owner_id];
    if (to_session_pid != 0) {
      to_txn.session_pid = to_session_pid;
    }
    if (auto fp_idx = to_txn.FindFastPathSlotIndex(logical_key);
        fp_idx.has_value()) {
      TransferSingleFastPathSlotLocked(to_shard, to_txn, to_owner_id, *fp_idx,
                                       key_shard);
    }

    // 1. Downgrade `from_owner_id` from ACCESS_EXCLUSIVE -> `co_mode`.
    const uint8_t co_bit = LockModeBit(co_mode);
    from_held_it->second.mode_mask = co_bit;
    from_holder_it->second.mode_mask = co_bit;
    if (from_held_it->second.has_strong_ref) {
      from_held_it->second.has_strong_ref = false;
      RecordStrongBucketDecrementLocked(
          from_txn, StrongLockBucketIndex(logical_key), &strong_decrements);
    }

    // 2. Co-grant `co_mode` to `to_owner_id` with undo-log tracking so
    //    `RollbackToUndoMark` / `RollbackStatement` / `ReleaseAll` unwinds it.
    if (bucket.table_id == 0 && table_id != 0) {
      bucket.table_id = table_id;
    }
    auto& to_held = to_txn.held_locks[std::string(logical_key)];
    const uint8_t prev_mask = to_held.mode_mask;
    if (prev_mask == 0) {
      to_held.kind = kind;
      to_held.table_id = table_id;
    } else if (to_held.table_id == 0 && table_id != 0) {
      to_held.table_id = table_id;
    }

    if ((prev_mask & LockDominatedByMask(co_mode)) == 0) {
      const uint8_t new_mask = static_cast<uint8_t>(prev_mask | co_bit);
      to_held.mode_mask = new_mask;
      auto& to_holder = bucket.holders[to_owner_id];
      to_holder.mode_mask = new_mask;
      if (to_holder.session_pid == 0 && to_session_pid != 0) {
        to_holder.session_pid = to_session_pid;
      }
      to_txn.undo_log.push_back(LockUndoEntry{.key = std::string(logical_key),
                                              .prev_mask = prev_mask});
    }

    if (!bucket.waiters.empty()) {
      contended_keys.push_back(
          ContendedKeyRef{std::string(logical_key), key_shard_idx});
    }
  }

  ApplyStrongBucketDecrements(*state_, strong_decrements);
  if (!contended_keys.empty()) {
    RefreshWfgAndNotifyContended(std::move(contended_keys));
  }
  return Status::Ok();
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
