#pragma once

// =============================================================================
// common/base/table_stats_delta.hpp — Post-Commit Per-Table Stats Delta Payload
// =============================================================================
//
// Defines `TableCommitStatsDelta`, the lightweight per-table summary produced
// by `TxnManager` during commit validation and consumed by `StatsManager` to
// maintain 64-shard `AUTO-ANALYZE` counters, online incremental row-count
// deltas (`live_row_delta`), and leading-PK min/max key watermarks without
// coupling `src/txn/` to `src/catalog/`.
//
// Dependency Invariant:
//   Depends ONLY on C++ standard library headers.
// =============================================================================

#include <cstdint>
#include <string>

namespace rocksql {

struct TableCommitStatsDelta {
  // Commit timestamp establishing this transaction (or the maximum commit
  // timestamp in an atomically published group-commit batch).
  uint64_t commit_ts = 0;

  // Total committed row modifications (`INSERT` + `UPDATE` + `DELETE`) on
  // `0x01` table row keys driving `AUTO-ANALYZE` and cold-patch compaction.
  uint64_t total_modifications = 0;

  // Approximate committed key + value bytes written to `0x01` table row keys
  // driving Stage 2B cold `S_patch` and Stage 2C `S_stage` byte thresholds.
  uint64_t written_bytes = 0;

  // Committed rows inserted directly into authoritative `.pax` segments via
  // `TxnPaxWriteBuffer` (Stage 2C Direct-to-PAX). Contributes to cumulative
  // `AUTO-ANALYZE` modifications and online `live_row_delta` WITHOUT touching
  // `writes_since_storage_swap` / `bytes_since_storage_swap` staging counters.
  uint64_t pax_direct_rows = 0;

  // Signed net row-count change (+1 per `INSERT`, -1 per `DELETE` targeting a
  // previously live committed row, 0 per in-place `UPDATE` or same-transaction
  // `INSERT -> DELETE`).
  int64_t net_row_delta = 0;

  // Optional raw ascending primary-key suffix bytes (`logical_key.substr(6)`)
  // observed across non-delete `0x01` table row writes in this commit.
  std::string min_pk_prefix;
  std::string max_pk_prefix;

  // Merges another commit's delta for the same table into `*this` (used when
  // coalescing an atomically published group-commit batch).
  void MergeFrom(const TableCommitStatsDelta& other) {
    if (other.commit_ts > commit_ts) {
      commit_ts = other.commit_ts;
    }
    total_modifications += other.total_modifications;
    written_bytes += other.written_bytes;
    pax_direct_rows += other.pax_direct_rows;
    net_row_delta += other.net_row_delta;

    if (!other.min_pk_prefix.empty() &&
        (min_pk_prefix.empty() || other.min_pk_prefix < min_pk_prefix)) {
      min_pk_prefix = other.min_pk_prefix;
    }
    if (!other.max_pk_prefix.empty() &&
        (max_pk_prefix.empty() || other.max_pk_prefix > max_pk_prefix)) {
      max_pk_prefix = other.max_pk_prefix;
    }
  }

  [[nodiscard]] bool Empty() const noexcept {
    return total_modifications == 0 && written_bytes == 0 &&
           pax_direct_rows == 0 && net_row_delta == 0 &&
           min_pk_prefix.empty() && max_pk_prefix.empty();
  }
};

}  // namespace rocksql
