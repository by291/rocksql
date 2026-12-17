#pragma once

// =============================================================================
// execution/operators/update_plan_buffer.hpp — Spillable Update Slow-Path Buffer
// =============================================================================
//
// Internal helper module for `PhysicalUpdate`'s PK / UNIQUE-shifting slow
// path (`PhysicalUpdate::UpdatePlanBuffer`). Stages compact `RowMutationPlan`
// records, vacated keys, and target keys in memory up to `txn_buffer_spill_bytes`
// and spills overflow runs to `<data_dir>/tmp/upd_<txn_id>_*.spill`, enforcing
// `txn_max_write_bytes` fail-fast `53400` and linear K-Way intra-statement
// duplicate detection (`23505`).
//
// Visibility Invariant:
//   This internal header MUST NEVER be included by `dml_operators.hpp` or
//   external modules; `PhysicalUpdate` holds `UpdatePlanBuffer` via an opaque
//   `std::unique_ptr` PIMPL so `dml_operators.hpp` remains decoupled from
//   `runtime/sorted_spill_file.hpp`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/value.hpp"
#include "execution/operators/dml_operators.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/sorted_spill_file.hpp"
#include "runtime/spill_engine.hpp"

namespace rocksql {

struct TableCatalogEntry;
class Transaction;

struct PhysicalUpdate::UpdatePlanBuffer {
  struct RowMutationPlan {
    std::string old_pk_key;
    std::string new_pk_key;
    std::string old_encoded_row;  // Populated iff `has_affected_gin_indexes_`
    std::string new_encoded_row;
    // Encoded extra `FROM` columns needed by `UPDATE ... FROM ... RETURNING`
    // when the PK/UNIQUE-shifting slow path stages or spills rows before
    // emitting `RETURNING` output in `FinalizeSlowPath()` Step C2. Empty for
    // plain single-table `UPDATE` or statements without `FROM` `RETURNING`.
    std::string returning_extra_encoded;
    // Optional old/new encoded records for each affected inline index.
    // `std::nullopt` represents a row excluded by a partial index `WHERE`
    // predicate, supporting all 4 boundary transitions (`FALSE->FALSE`,
    // `TRUE->FALSE`, `FALSE->TRUE`, `TRUE->TRUE`).
    std::vector<std::optional<detail::EncodedIndexRecord>> old_idx;
    std::vector<std::optional<detail::EncodedIndexRecord>> new_idx;
    // External `cf_blob` keys replaced by this row update, tombstoned in
    // `FinalizeSlowPath()` Step C1 after uniqueness checks pass.
    std::vector<std::string> old_blob_keys_to_delete;
    // Non-zero iff this row was refreshed via READ COMMITTED EPQ (`commit_ts >
    // txn->read_ts()`), allowing `FinalizeSlowPath()` to resolve preserved
    // post-snapshot external TOAST pointers.
    uint64_t epq_commit_ts = 0;
  };

  UpdatePlanBuffer(
      const TableCatalogEntry* table, Transaction* txn, bool modifies_pk,
      std::span<const size_t> affected_index_indices,
      SpillCompressionCodec spill_compression = SpillCompressionCodec::LZ4,
      const ExecContext* exec_ctx = nullptr,
      std::span<const CompiledInlineIndex> inline_indexes = {},
      std::span<const LogicalType> user_schema_types = {});

  ~UpdatePlanBuffer() noexcept;

  UpdatePlanBuffer(const UpdatePlanBuffer&) = delete;
  UpdatePlanBuffer& operator=(const UpdatePlanBuffer&) = delete;

  [[nodiscard]] Status Append(
      std::span<const Value> old_row, std::span<const Value> new_row,
      std::vector<Value>* old_pk_vals, std::vector<Value>* new_pk_vals,
      std::span<const Value> extra_returning_vals = {},
      std::string_view old_raw_row = {},
      std::span<const PreservedToastCell> preserved_toast = {},
      std::span<const std::string> old_blob_keys_to_delete = {},
      uint64_t epq_commit_ts = 0);

  // Step B0: Detect cross-run duplicate target PKs / non-NULL unique index
  // keys via a single linear K-Way merge before Step B1 acquires destination
  // PK locks.
  [[nodiscard]] Status CheckIntraStatementDuplicates() const;

  [[nodiscard]] Result<bool> VacatedContains(std::string_view key) const;

  // Streams every staged `RowMutationPlan` sequentially (spilled plans first,
  // then any remaining in-memory tail) with O(1) memory overhead.
  template <typename Fn>
  [[nodiscard]] Status ForEachPlan(Fn&& fn) {
    if (plans_spill_.RecordCount() > 0) {
      SpillStream::Reader reader = plans_spill_.NewReader();
      RowMutationPlan decoded;
      while (reader.Valid()) {
        if (Status dec_st = DecodePlan(reader.Payload(), &decoded);
            !dec_st.ok()) {
          return dec_st;
        }
        if (Status st = fn(decoded); !st.ok()) {
          return st;
        }
        reader.Next();
      }
      if (!reader.status().ok()) {
        return reader.status();
      }
    }

    for (RowMutationPlan& plan : plans_mem_) {
      if (Status st = fn(plan); !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  void Reset() noexcept;

  [[nodiscard]] uint64_t row_count() const noexcept { return row_count_; }
  [[nodiscard]] bool modifies_pk() const noexcept { return modifies_pk_; }
  [[nodiscard]] bool has_affected_gin_indexes() const noexcept {
    return has_affected_gin_indexes_;
  }
  [[nodiscard]] const std::vector<size_t>& affected_index_indices()
      const noexcept {
    return affected_index_indices_;
  }
  [[nodiscard]] const std::vector<size_t>& unique_affected_positions()
      const noexcept {
    return unique_affected_positions_;
  }

 private:
  [[nodiscard]] size_t ResidentMemBytes() const noexcept {
    return plans_mem_bytes_ + vacated_mem_bytes_ + target_mem_bytes_;
  }

  [[nodiscard]] static size_t ComputePlanMemBytes(
      const RowMutationPlan& plan) noexcept;

  [[nodiscard]] uint32_t ConstraintTagForKey(
      std::string_view key) const noexcept;
  [[nodiscard]] Status BuildUniqueViolationFromTag(uint32_t tag) const;
  [[nodiscard]] Status BuildUniqueViolationFromEncodedTag(
      std::string_view encoded_tag) const;
  [[nodiscard]] Status EncodePlan(const RowMutationPlan& plan,
                                  std::string* out) const;
  [[nodiscard]] Status DecodePlan(std::string_view payload,
                                  RowMutationPlan* out) const;
  [[nodiscard]] Status MaybeSpill();
  [[nodiscard]] Status FlushPlans();
  [[nodiscard]] Status FlushVacated();
  [[nodiscard]] Status FlushTargets();
  void SyncTracker() noexcept;

  OperatorMemoryPool tracker_;
  OperatorMemoryPool spill_scratch_pool_;
  const TableCatalogEntry* table_ = nullptr;
  Transaction* txn_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  bool modifies_pk_ = false;
  bool has_affected_gin_indexes_ = false;
  std::vector<size_t> affected_index_indices_;
  std::vector<size_t> unique_affected_positions_;
  std::span<const CompiledInlineIndex> inline_indexes_;
  std::span<const LogicalType> user_schema_types_;
  uint64_t spill_bytes_ = 0;
  uint64_t max_write_bytes_ = 0;

  std::vector<RowMutationPlan> plans_mem_;
  size_t plans_mem_bytes_ = 0;
  SpillStream plans_spill_;

  std::set<std::string, std::less<>> vacated_mem_;
  size_t vacated_mem_bytes_ = 0;
  SortedSpillFile vacated_spill_;

  std::set<std::string, std::less<>> target_mem_;
  size_t target_mem_bytes_ = 0;
  SortedSpillFile target_spill_;

  uint64_t projected_write_bytes_ = 0;
  uint64_t row_count_ = 0;
};

}  // namespace rocksql
