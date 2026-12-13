#pragma once

// =============================================================================
// execution/operators/dml_target_pk_set.hpp — Spillable DML Target PK Dedup Set
// =============================================================================
//
// Enforces PostgreSQL's "update/delete each target row at most once" semantics
// for multi-table `UPDATE ... FROM` and `DELETE ... USING` statements under
// bounded memory:
//   - Fast path (small/OLTP batches): O(1) in-memory `std::unordered_set`,
//     tracked against `RootMemoryPool` via `OperatorMemoryPool`.
//   - Overflow path (large analytical/bulk DML): once `tracker_.ShouldSpill()`
//     triggers and a `spill_dir` is available, flushes keys as sorted runs into
//     `SortedSpillFile`, releases hash-bucket heap memory via swap-clear,
//     probes disk runs via `SortedSpillFile::Contains()`, and auto-compacts
//     when run count reaches `kMaxRunsBeforeCompaction`.
//
// Visibility Invariant:
//   `dml_operators.hpp` holds `DmlTargetPkSet` strictly via an opaque
//   `std::unique_ptr<DmlTargetPkSet>` PIMPL so `dml_operators.hpp` remains
//   decoupled from `runtime/resource/sorted_spill_file.hpp`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "common/base/status.hpp"

namespace rocksql {

struct ExecContext;
class Transaction;

class DmlTargetPkSet {
 public:
  // Creates a deduplication set governed by `exec_ctx->services.memory_pool` /
  // `work_mem_bytes` and falling back to `txn->spill_config()` for `spill_dir`
  // and `max_write_bytes`.
  DmlTargetPkSet(const ExecContext* exec_ctx, const Transaction* txn);
  ~DmlTargetPkSet() noexcept;

  DmlTargetPkSet(const DmlTargetPkSet&) = delete;
  DmlTargetPkSet& operator=(const DmlTargetPkSet&) = delete;

  // Returns `true` iff `pk_key` has NOT been seen before in this statement (and
  // records it); returns `false` if `pk_key` was already processed. Spills to
  // disk transparently when memory exceeds the cooperative budget.
  [[nodiscard]] Result<bool> MarkAndCheckFirstSeen(std::string_view pk_key);

  [[nodiscard]] uint32_t spill_count() const noexcept;
  [[nodiscard]] uint64_t resident_bytes() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace rocksql
