#pragma once

// =============================================================================
// catalog/pax_segment_ledger.hpp — Authoritative `cf_sys` PAX Segment Ledger
// =============================================================================
//
// Owns the transactional metadata ledger for authoritative `.pax` segments
// (Stage 2A foundation for `TIERED` `COLD` partitions in Stage 2B and
// `APPEND_ONLY` `USING pax` tables in Stage 2C):
//
//   - On-disk persistence: `cf_sys["pax_seg:<20-digit artifact_id>:<20-digit
//     segment_id>"]` -> Protobuf `PaxLedgerEntryPb`, written atomically inside
//     RocksDB Group Commit / Barrier / Chunked WAL batches with ZERO custom
//     WAL, ZERO 2PC, and ZERO `src/columnar/` includes inside `rocksql_storage`.
//   - In-memory index: 64 cache-line-aligned striped `std::shared_mutex`
//     buckets (`artifact_id -> segment_id-sorted vector<PaxLedgerEntry>`).
//   - Lock hierarchy invariant: `stripes_[i].mu` is a **strict leaf mutex**
//     acquired in ascending stripe index order when touching multiple
//     artifacts; NEVER held across disk I/O, RocksDB writes, `LockManager`,
//     `CatalogStore::snapshot_lock_`, or `TxnManager` locks.
//   - MVCC visibility invariant: a ledger segment `seg` is visible to a
//     snapshot at `read_ts` iff:
//       `seg.created_commit_ts <= read_ts &&
//        (seg.retired_commit_ts == 0 || seg.retired_commit_ts > read_ts)`.
// =============================================================================

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "txn/txn_pax_write_buffer.hpp"

namespace rocksql {

class RocksEngine;
class StorageWriteBatch;

class PaxSegmentLedger {
 public:
  static constexpr size_t kNumStripes = 64;
  static constexpr std::string_view kKeyPrefix = "pax_seg:";

  PaxSegmentLedger(RocksEngine* engine, bool sync_wal) noexcept
      : engine_(engine), sync_wal_(sync_wal) {}

  PaxSegmentLedger(const PaxSegmentLedger&) = delete;
  PaxSegmentLedger& operator=(const PaxSegmentLedger&) = delete;
  PaxSegmentLedger(PaxSegmentLedger&&) = delete;
  PaxSegmentLedger& operator=(PaxSegmentLedger&&) = delete;

  // Formats `"pax_seg:%020llu:%020llu"` for deterministic lexicographical
  // ordering across the full `uint64_t` ID space.
  [[nodiscard]] static std::string EncodeKey(uint64_t artifact_id,
                                             uint64_t segment_id);

  // Parses a `cf_sys` ledger key back into `(artifact_id, segment_id)`.
  [[nodiscard]] static bool ParseKey(std::string_view key,
                                     uint64_t* artifact_id_out,
                                     uint64_t* segment_id_out) noexcept;

  // Scans all `cf_sys["pax_seg:*"]` entries into the 64-stripe in-memory map
  // during `Catalog::Load()`. Fail-closed on corrupt keys or protobuf payloads.
  [[nodiscard]] Status Load();

  // Returns the maximum `segment_id` observed across all loaded entries
  // (used during startup to harmonize `SequenceManager`'s segment ID floor).
  [[nodiscard]] uint64_t MaxSegmentId() const noexcept;

  // Returns committed entries for `artifact_id` visible at `read_ts`, sorted
  // ascending by `segment_id`:
  //   `created_commit_ts <= read_ts &&
  //    (retired_commit_ts == 0 || retired_commit_ts > read_ts)`.
  [[nodiscard]] std::vector<PaxLedgerEntry> GetActiveSegments(
      uint64_t artifact_id, uint64_t read_ts) const;

  // Returns all entries (active and retired) for `artifact_id`, sorted
  // ascending by `segment_id` (used by `RecoverOnOpen()` and diagnostics).
  [[nodiscard]] std::vector<PaxLedgerEntry> GetAllEntries(
      uint64_t artifact_id) const;

  // Returns all distinct `artifact_id`s currently present in the ledger.
  [[nodiscard]] std::vector<uint64_t> GetAllArtifactIds() const;

  // Returns the count of currently active (`retired_commit_ts == 0`) entries
  // for `artifact_id` (telemetry fast path).
  [[nodiscard]] size_t ActiveSegmentCount(uint64_t artifact_id) const;

  // Encodes `ops` into `cf_sys["pax_seg:..."]` puts inside `batch` with
  // `commit_ts`:
  //   - `REGISTER_SEGMENT`: validates `(artifact_id, segment_id)` does not
  //     already exist in the ledger and writes `created_commit_ts = commit_ts,
  //     retired_commit_ts = 0`.
  //   - `RETIRE_SEGMENT`: verifies the target entry exists and is currently
  //     active (`retired_commit_ts == 0`, else fails with `40001
  //     SERIALIZATION_FAILURE` to prevent double-compaction races), and writes
  //     the updated entry with `retired_commit_ts = commit_ts`.
  //   - Intra-batch `REGISTER_SEGMENT` followed by `RETIRE_SEGMENT` for the
  //     same `(artifact_id, segment_id)` cancels cleanly (neither entry is
  //     persisted to `cf_sys`).
  [[nodiscard]] Status StageOpsIntoBatch(
      std::span<const StagedPaxSegmentOp> ops, uint64_t commit_ts,
      StorageWriteBatch* batch) const;

  // Publishes durably committed `ops` into the 64-stripe in-memory cache.
  // Acquires affected stripes in strictly ascending stripe order. MUST be
  // invoked strictly AFTER WAL write/sync succeeds and strictly BEFORE
  // `watermark_->Complete()`.
  void PublishCommittedOps(std::span<const StagedPaxSegmentOp> ops,
                           uint64_t commit_ts);

  // Purges all ledger entries with `retired_commit_ts > 0 && retired_commit_ts
  // <= safe_gc_ts` (or ALL `retired_commit_ts > 0` when `reclaim_all_retired`
  // is true during startup recovery):
  //   1. Durably deletes their `cf_sys["pax_seg:..."]` keys via one batch.
  //   2. Removes them from the in-memory stripes.
  //   3. Invokes `unlink_cb(artifact_id, segment_id, pax_filename)` strictly
  //      AFTER step 1 & 2 (crash-safe: a crash between step 1 and step 3
  //      leaves an unregistered orphan `.pax` file swept on next reopen).
  [[nodiscard]] Result<size_t> ReclaimRetiredSegments(
      uint64_t safe_gc_ts,
      const std::function<void(uint64_t artifact_id, uint64_t segment_id,
                               std::string_view pax_filename)>& unlink_cb,
      bool reclaim_all_retired = false);

  // Returns true iff at least one retired segment satisfies
  // `retired_commit_ts > 0 && retired_commit_ts <= safe_gc_ts` (used by
  // background MVCC GC to avoid skipping pending PAX reclamation when no other
  // GC watermark has advanced).
  [[nodiscard]] bool HasReclaimableRetired(uint64_t safe_gc_ts) const;

  // Builds `RETIRE_SEGMENT` ops for every currently active (`retired_commit_ts
  // == 0`) segment belonging to `artifact_id` (helper for `DROP TABLE`,
  // `TRUNCATE`, and Stage 2B `COLD -> HOT` thawing).
  [[nodiscard]] std::vector<StagedPaxSegmentOp> BuildRetireAllOpsForArtifact(
      uint64_t artifact_id) const;

 private:
  [[nodiscard]] static constexpr size_t StripeIndex(
      uint64_t artifact_id) noexcept {
    return static_cast<size_t>(artifact_id & (kNumStripes - 1));
  }

  struct alignas(64) Stripe {
    mutable std::shared_mutex mu;
    ankerl::unordered_dense::map<uint64_t, std::vector<PaxLedgerEntry>>
        by_artifact;
  };

  RocksEngine* engine_ = nullptr;
  bool sync_wal_ = true;
  std::array<Stripe, kNumStripes> stripes_;
};

}  // namespace rocksql
