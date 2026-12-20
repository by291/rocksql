#pragma once

// =============================================================================
// txn/txn_cagg_dirty_tracker.hpp — Savepoint-Aware Continuous Aggregate Dirty
//                                  Range Staging Buffer
// =============================================================================
//
// Two-tier (statement + committed) transactional dirty-range buffer owned by
// `Transaction` for Stage 3C Incremental Continuous Aggregates.
//
// Design & Durability Invariants:
//   - DML write hooks (`CaggDirtyHook`) record observed source timestamps
//     `(cagg_id, ts)` into the active statement tier (`stmt_entries_`).
//   - On `Transaction::CommitStatement()`, statement entries promote into
//     `committed_entries_`, preserving PostgreSQL savepoint watermarks so
//     `RollbackStatement()` and `ROLLBACK TO SAVEPOINT` unwind cleanly.
//   - At `COMMIT` across ALL three commit paths (`ExecuteDmlGroupBatch`,
//     `ExecuteLargeTxnChunkedCommit`, `ExecuteBarrierDdlCommit`),
//     `BuildMergedEntries()` coalesces `committed_entries_` into at most ONE
//     `CaggDirtyEntry` per `cagg_id` and persists it atomically into
//     `cf_sys["cagg_dirty:<cagg_id:4B BE>:<commit_ts:8B BE>"]` in the exact
//     same RocksDB `WriteBatch` as the transaction's row/PAX writes.
//
// Layer Boundary Invariant:
//   Strictly confined to `src/txn/` with ZERO `catalog/`, `execution/`,
//   `columnar/`, or `server/` dependencies.
// =============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rocksql {

// Coalesced dirty timestamp range (or `full_resync` sentinel on `TRUNCATE`)
// targeting one Continuous Aggregate (`cagg_id == matview_id`).
struct CaggDirtyEntry {
  uint32_t cagg_id = 0;
  int64_t min_ts = 0;
  int64_t max_ts = 0;
  bool full_resync = false;

  bool operator==(const CaggDirtyEntry&) const = default;
};

class TxnCaggDirtyTracker {
 public:
  TxnCaggDirtyTracker() = default;

  // Records a single touched timestamp `ts` (microseconds for temporal columns
  // or raw `int64_t` for `INT8` buckets) into the active statement tier.
  void RecordTimestamp(uint32_t cagg_id, int64_t ts) {
    RecordRange(cagg_id, ts, ts);
  }

  // Records an inclusive touched timestamp range `[min_ts, max_ts]` into the
  // active statement tier, coalescing into any existing entry for `cagg_id`.
  void RecordRange(uint32_t cagg_id, int64_t min_ts, int64_t max_ts) {
    if (cagg_id == 0) {
      return;
    }
    if (min_ts > max_ts) {
      std::swap(min_ts, max_ts);
    }

    for (CaggDirtyEntry& cur : stmt_entries_) {
      if (cur.cagg_id == cagg_id) {
        if (!cur.full_resync) {
          cur.min_ts = std::min(cur.min_ts, min_ts);
          cur.max_ts = std::max(cur.max_ts, max_ts);
        }
        return;
      }
    }

    stmt_entries_.push_back(CaggDirtyEntry{
        .cagg_id = cagg_id,
        .min_ts = min_ts,
        .max_ts = max_ts,
        .full_resync = false,
    });
  }

  // Records a `full_resync` sentinel (emitted on root/standalone `TRUNCATE
  // TABLE`), superseding any narrower range for `cagg_id` in this statement.
  void RecordFullResync(uint32_t cagg_id) {
    if (cagg_id == 0) {
      return;
    }

    for (CaggDirtyEntry& cur : stmt_entries_) {
      if (cur.cagg_id == cagg_id) {
        cur.full_resync = true;
        return;
      }
    }

    stmt_entries_.push_back(CaggDirtyEntry{
        .cagg_id = cagg_id,
        .min_ts = 0,
        .max_ts = 0,
        .full_resync = true,
    });
  }

  // Records a committed-tier entry directly (used by DDL operations such as
  // `TRUNCATE` or `ATTACH PARTITION` that apply straight into the transaction's
  // committed tier under active savepoint watermarks).
  void RecordCommittedRange(uint32_t cagg_id, int64_t min_ts, int64_t max_ts) {
    if (cagg_id == 0) {
      return;
    }
    if (min_ts > max_ts) {
      std::swap(min_ts, max_ts);
    }
    MergeAboveFloor(committed_entries_, CurrentSavepointFloor(),
                    CaggDirtyEntry{cagg_id, min_ts, max_ts, false});
  }

  void RecordCommittedFullResync(uint32_t cagg_id) {
    if (cagg_id == 0) {
      return;
    }
    MergeAboveFloor(committed_entries_, CurrentSavepointFloor(),
                    CaggDirtyEntry{cagg_id, 0, 0, true});
  }

  // Promotes all active statement entries into `committed_entries_`,
  // coalescing strictly above the active savepoint floor so `ROLLBACK TO
  // SAVEPOINT` unwinds cleanly without losing outer-savepoint bounds.
  void CommitStatement() {
    if (stmt_entries_.empty()) {
      return;
    }

    const size_t floor = CurrentSavepointFloor();
    for (const CaggDirtyEntry& entry : stmt_entries_) {
      MergeAboveFloor(committed_entries_, floor, entry);
    }
    stmt_entries_.clear();
  }

  // Discards all uncommitted entries from the active statement.
  void RollbackStatement() noexcept { stmt_entries_.clear(); }

  // Records a savepoint watermark over `committed_entries_`.
  void PushSavepoint() { savepoints_.push_back(committed_entries_.size()); }

  // Unwinds `stmt_entries_` and `committed_entries_` back to `sp_idx`, keeping
  // `savepoints_[sp_idx]` active per PostgreSQL savepoint semantics.
  void RollbackToSavepoint(size_t sp_idx) noexcept {
    stmt_entries_.clear();
    if (sp_idx >= savepoints_.size()) {
      return;
    }
    committed_entries_.resize(savepoints_[sp_idx]);
    savepoints_.resize(sp_idx + 1u);
  }

  // Releases savepoint `sp_idx` and all nested savepoints created after it.
  void ReleaseSavepoint(size_t sp_idx) noexcept {
    if (sp_idx >= savepoints_.size()) {
      return;
    }
    savepoints_.resize(sp_idx);
  }

  // Folds all `committed_entries_` into at most one coalesced `CaggDirtyEntry`
  // per `cagg_id`, sorted ascending by `cagg_id` for deterministic `cf_sys`
  // batch staging.
  [[nodiscard]] std::vector<CaggDirtyEntry> BuildMergedEntries() const {
    if (committed_entries_.empty()) {
      return {};
    }

    std::vector<CaggDirtyEntry> merged;
    merged.reserve(committed_entries_.size());
    for (const CaggDirtyEntry& e : committed_entries_) {
      MergeAboveFloor(merged, /*floor=*/0u, e);
    }
    std::sort(merged.begin(), merged.end(),
              [](const CaggDirtyEntry& a, const CaggDirtyEntry& b) noexcept {
                return a.cagg_id < b.cagg_id;
              });
    return merged;
  }

  void Clear() noexcept {
    stmt_entries_.clear();
    committed_entries_.clear();
    savepoints_.clear();
  }

  [[nodiscard]] bool HasUncommittedStatementEntries() const noexcept {
    return !stmt_entries_.empty();
  }

  [[nodiscard]] bool HasCommittedEntries() const noexcept {
    return !committed_entries_.empty();
  }

  [[nodiscard]] bool Empty() const noexcept {
    return stmt_entries_.empty() && committed_entries_.empty();
  }

 private:
  [[nodiscard]] size_t CurrentSavepointFloor() const noexcept {
    return savepoints_.empty() ? 0u : savepoints_.back();
  }

  static void MergeAboveFloor(std::vector<CaggDirtyEntry>& vec, size_t floor,
                              const CaggDirtyEntry& incoming) {
    for (size_t i = vec.size(); i > floor; --i) {
      CaggDirtyEntry& cur = vec[i - 1u];
      if (cur.cagg_id == incoming.cagg_id) {
        if (incoming.full_resync) {
          cur.full_resync = true;
        } else if (!cur.full_resync) {
          cur.min_ts = std::min(cur.min_ts, incoming.min_ts);
          cur.max_ts = std::max(cur.max_ts, incoming.max_ts);
        }
        return;
      }
    }
    vec.push_back(incoming);
  }

  std::vector<CaggDirtyEntry> stmt_entries_;
  std::vector<CaggDirtyEntry> committed_entries_;
  std::vector<size_t> savepoints_;
};

}  // namespace rocksql
