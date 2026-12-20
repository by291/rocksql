#pragma once

// =============================================================================
// txn/txn_pax_write_buffer.hpp — Non-Barrier Transactional PAX Segment Buffer
// =============================================================================
//
// Defines the plain-POD transactional staging structures for authoritative PAX
// segment ledger operations (`cf_sys["pax_seg:<artifact_id>:<segment_id>"]`):
//
//   - `PaxLedgerOpKind`: `REGISTER_SEGMENT` (publish pre-written, fsync'd
//     `.pax` file at COMMIT) vs `RETIRE_SEGMENT` (mark an existing committed
//     segment retired at COMMIT).
//   - `StagedPaxSegmentOp`: compact, self-contained descriptor carrying both
//     ledger metadata (`artifact_id`, `segment_id`, `table_id`, `storage_id`,
//     `pax_filename`, `row_count`, `file_size_bytes`, `is_sorted`,
//     `uses_ledger_commit_ts`, `order_by_col_id`, `min_order_key`,
//     `max_order_key`, `schema_version`) and the local `staging_file_path` for
//     immediate orphan `unlink()` on statement rollback, savepoint rollback,
//     or transaction abort.
//   - `TxnPaxWriteBuffer`: two-tier statement/committed staging buffer with
//     PostgreSQL savepoint watermarks owned by `Transaction` for pure DML
//     `REGISTER_SEGMENT` writes that coalesce inside `ExecuteDmlGroupBatch()`
//     without entering the global DDL barrier.
//
// Layer Boundary Invariant:
//   `src/txn/` MUST NEVER include `src/catalog/` or `src/columnar/`. All types
//   here are pure POD/value types using numeric IDs and strings only.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace rocksql {

// Lifecycle mutation recorded in the `cf_sys` PAX Segment Ledger at COMMIT.
enum class PaxLedgerOpKind : uint8_t {
  REGISTER_SEGMENT = 0,  // Publish a pre-written, fsync'd `.pax` file
  RETIRE_SEGMENT = 1,    // Mark an existing committed segment retired
};

// Plain-POD descriptor for one staged authoritative PAX ledger operation.
struct StagedPaxSegmentOp {
  PaxLedgerOpKind op = PaxLedgerOpKind::REGISTER_SEGMENT;
  uint64_t artifact_id = 0;
  uint64_t segment_id = 0;
  uint32_t table_id = 0;
  uint32_t storage_id = 0;
  std::string pax_filename;

  // Absolute filesystem path to the pre-written `.pax` file for immediate
  // best-effort orphan `unlink()` when unwound by `RollbackStatement()`,
  // `RollbackToSavepoint()`, `Abort()`, or same-txn table drop. Empty for
  // `RETIRE_SEGMENT` ops.
  std::string staging_file_path;

  uint64_t row_count = 0;
  uint64_t file_size_bytes = 0;
  bool is_sorted = false;
  bool uses_ledger_commit_ts = false;

  // Persistent `ColumnDef::col_id` whose ascending MemComparable bounds are
  // stored in `min_order_key` / `max_order_key` (`0` when unsorted or no
  // valid ZoneMap exists on the leading sort column).
  uint32_t order_by_col_id = 0;
  std::string min_order_key;
  std::string max_order_key;
  uint32_t schema_version = 1;
};

// Two-tier (statement + committed) transactional staging buffer for non-barrier
// DML PAX segment registrations (`append_only` bulk `INSERT` / `COPY`).
//
// Invariants:
//   - Ops staged via `StageOp()` live in `stmt_ops_` (invisible to same-txn
//     RYOW scans until `CommitStatement()`, preventing Halloween anomalies).
//   - `RollbackStatement()` and `RollbackToSavepoint()` collect every unwound
//     `REGISTER_SEGMENT` `staging_file_path` so the caller unlinks orphaned
//     `.pax` files immediately without leaking disk space.
//   - `Empty()` returns true iff both `stmt_ops_` and `committed_ops_` are
//     empty (fast O(1) check on non-PAX OLTP transactions).
class TxnPaxWriteBuffer {
 public:
  TxnPaxWriteBuffer() = default;

  // Appends an uncommitted PAX segment op into the active statement tier.
  void StageOp(StagedPaxSegmentOp op) { stmt_ops_.push_back(std::move(op)); }

  // Promotes all ops in the statement tier into the committed-statement tier.
  void CommitStatement() {
    if (stmt_ops_.empty()) {
      return;
    }
    committed_ops_.reserve(committed_ops_.size() + stmt_ops_.size());
    for (StagedPaxSegmentOp& op : stmt_ops_) {
      committed_ops_.push_back(std::move(op));
    }
    stmt_ops_.clear();
  }

  // Discards all ops in the active statement tier, appending any unwound
  // `REGISTER_SEGMENT` `staging_file_path`s into `orphan_paths_out`.
  void RollbackStatement(std::vector<std::string>* orphan_paths_out) {
    CollectRegisterPaths(stmt_ops_, /*start_idx=*/0, orphan_paths_out);
    stmt_ops_.clear();
  }

  // Records a savepoint watermark over `committed_ops_` (matching
  // `TxnWriteBuffer::Savepoint()` / `TxnDdlJournal::PushSavepoint()`).
  void PushSavepoint() { savepoints_.push_back(committed_ops_.size()); }

  // Unwinds `stmt_ops_` and `committed_ops_` back to savepoint `sp_idx`,
  // preserving `savepoints_[sp_idx]` per PostgreSQL semantics and appending
  // all unwound `REGISTER_SEGMENT` `staging_file_path`s into
  // `orphan_paths_out`.
  void RollbackToSavepoint(size_t sp_idx,
                           std::vector<std::string>* orphan_paths_out) {
    RollbackStatement(orphan_paths_out);
    if (sp_idx >= savepoints_.size()) {
      return;
    }
    const size_t wm = savepoints_[sp_idx];
    if (wm < committed_ops_.size()) {
      CollectRegisterPaths(committed_ops_, wm, orphan_paths_out);
      committed_ops_.resize(wm);
    }
    savepoints_.resize(sp_idx + 1);
  }

  // Releases savepoint `sp_idx` and all nested savepoints created after it.
  void ReleaseSavepoint(size_t sp_idx) noexcept {
    if (sp_idx >= savepoints_.size()) {
      return;
    }
    savepoints_.resize(sp_idx);
  }

  // Collects all uncommitted `REGISTER_SEGMENT` `staging_file_path`s across
  // both tiers (invoked on `TxnManager::Abort()` and RAII `~Transaction()`)
  // and clears the buffer.
  void TakeAllUncommittedOrphanPaths(
      std::vector<std::string>* orphan_paths_out) {
    CollectRegisterPaths(stmt_ops_, /*start_idx=*/0, orphan_paths_out);
    CollectRegisterPaths(committed_ops_, /*start_idx=*/0, orphan_paths_out);
    Clear();
  }

  // Clears all staged state without collecting orphan paths (invoked strictly
  // after durable `COMMIT`).
  void Clear() noexcept {
    stmt_ops_.clear();
    committed_ops_.clear();
    savepoints_.clear();
  }

  [[nodiscard]] bool HasUncommittedStatementOps() const noexcept {
    return !stmt_ops_.empty();
  }

  [[nodiscard]] bool Empty() const noexcept {
    return stmt_ops_.empty() && committed_ops_.empty();
  }

  [[nodiscard]] std::span<const StagedPaxSegmentOp> CommittedOps()
      const noexcept {
    return committed_ops_;
  }

  [[nodiscard]] size_t CommittedCount() const noexcept {
    return committed_ops_.size();
  }

 private:
  static void CollectRegisterPaths(const std::vector<StagedPaxSegmentOp>& ops,
                                   size_t start_idx,
                                   std::vector<std::string>* out) {
    if (out == nullptr || start_idx >= ops.size()) {
      return;
    }
    for (size_t i = start_idx; i < ops.size(); ++i) {
      if (ops[i].op == PaxLedgerOpKind::REGISTER_SEGMENT &&
          !ops[i].staging_file_path.empty()) {
        out->push_back(ops[i].staging_file_path);
      }
    }
  }

  std::vector<StagedPaxSegmentOp> stmt_ops_;
  std::vector<StagedPaxSegmentOp> committed_ops_;
  std::vector<size_t> savepoints_;
};

}  // namespace rocksql
