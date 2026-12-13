// =============================================================================
// txn/txn_manager_internal.hpp — Private Commit-Pipeline Types for TxnManager
// =============================================================================
//
// Strictly private to `src/txn/txn_{manager,commit_pipeline,commit_barrier}.cpp`
// (enforced by `scripts/check_layer_deps.py` Rule 2ac). Never included by
// `txn_manager.hpp`, upper layers, or tests.
//
// Defines the internal commit-queue / staging structs forward-declared on
// `TxnManager` plus tiny big-endian timestamp encoding helpers shared across
// the DML group-commit pipeline and barrier/large-txn commit paths.
// =============================================================================

#pragma once

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {

namespace txn_detail {

// Encodes a 64-bit unsigned commit timestamp in big-endian byte order for
// `cf_sys` persistence (`txn:next_commit_ts`).
[[nodiscard]] inline std::string EncodeUint64BE(uint64_t value) {
  std::string out;
  out.reserve(8);
  binary_codec::AppendU64Be(&out, value);
  return out;
}

// Decodes a big-endian 64-bit unsigned commit timestamp from `cf_sys`.
[[nodiscard]] inline uint64_t DecodeUint64BE(std::string_view bytes) {
  return binary_codec::DecodeU64Be(bytes.data());
}

}  // namespace txn_detail

// Stack-allocated request node queued onto `TxnManager::commit_queue_`.
// Zero heap allocation on the hot commit path; lifetime is guaranteed by
// holding `req->mu` across `req->cv.notify_one()` so a spuriously woken
// Follower can never exit `Commit()` and unwind its stack before `notify_one()`
// completes.
struct TxnManager::CommitRequest {
  enum class Role {
    FOLLOWER,
    LEADER,
    DONE,
  };

  Transaction* txn = nullptr;
  SessionActivity* activity = nullptr;
  bool is_barrier = false;
  bool force_solo = false;
  bool is_large_chunked = false;
  size_t estimated_bytes = 0;

  std::mutex mu;
  std::condition_variable cv;
  Role role = Role::FOLLOWER;

  Status status = Status::Ok();
  uint64_t commit_ts = 0;
  bool bumped_ts = false;
};

// Tracks the latest intra-batch commit state for a logical key during Stage-1
// conflict detection across transactions batched into a single `WriteBatch`.
struct TxnManager::InBatchKeyState {
  uint64_t commit_ts = 0;
  bool is_tombstone = false;
};

// Accumulated per-transaction write, SSI, stats, and change-stream metadata
// produced by `StageAndValidateTxnWrites` and published in Stage 3.
struct TxnManager::StagedTxnWrites {
  bool has_surviving_data_writes = false;
  std::vector<StagedMetaWrite> meta_writes;
  std::unordered_map<uint32_t, std::vector<std::string>> written_keys_by_table;
  std::unordered_set<uint32_t> escalated_write_tables;
  std::unordered_map<uint32_t, TableCommitStatsDelta> table_mutations;
  std::unordered_set<uint32_t> written_table_ids;
  std::vector<std::pair<std::string, bool>> pending_in_batch_updates;
  std::vector<ChangeEvent> change_events;
  size_t change_approx_bytes = 0;
  bool change_events_oversized = false;
  bool has_uncaptured_table_writes = false;
};

}  // namespace rocksql
