#pragma once

// =============================================================================
// execution/operators/ordered_agg_tracker.hpp — Spillable Per-Aggregate ORDER BY
// =============================================================================
//
// Provides `OrderedAggTracker`, a `work_mem`-bounded external sort-merge buffer
// shared by `HashAgg` (ungrouped global + grouped) and `PhysicalStreamAgg` for
// aggregates carrying an `ORDER BY` clause (including combined `DISTINCT` +
// `ORDER BY`, e.g. `array_agg(DISTINCT x ORDER BY x DESC)` and
// `JSON_ARRAYAGG(v ORDER BY k DESC)`).
//
// Tuple Layout:
//   When `is_distinct == false`:
//     [col 0: INT8 group_id]
//     [cols 1..S: order_by[0..S-1] sort keys]
//     [col 1+S: INT8 seq_no (monotonic arrival sequence for stability)]
//     [cols 2+S..2+S+A-1: arg_0..arg_{A-1}]
//   When `is_distinct == true`:
//     [col 0: INT8 group_id]
//     [cols 1..S: order_by[0..S-1] sort keys]
//     [cols 1+S..1+S+A-1: arg_0..arg_{A-1} (tie-break keys before seq_no)]
//     [col 1+S+A: INT8 seq_no]
//
// External Spill Invariants:
//   - All in-memory tuples live in a `TupleDataCollection` tracked by the
//     enclosing operator's `OperatorMemoryPool`.
//   - Whenever `tracker_->ShouldSpill()` fires, the resident tuples are sorted
//     and flushed as one sorted run into a SINGLE shared `SpillStream` (strictly
//     1 OS fd per tracker regardless of run count).
//   - If more than `kMaxMergeFanIn` (`32`) runs accumulate, `DrainInto()`
//     compacts them in bounded 32-way passes into a replacement `SpillStream`
//     before streaming merged batches directly into `AggregateFunction::update`.
//   - When `is_distinct == true`, all argument columns are appended as tie-break
//     sort keys before `seq_no` so identical `(group_id, arg_0..arg_{A-1})` rows
//     are guaranteed contiguous and deduplicated in O(1) memory during `DrainInto`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/exec_context.hpp"
#include "plan/physical_expr.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "runtime/tuple_data_collection.hpp"

namespace rocksql {

class OrderedAggTracker {
 public:
  static constexpr size_t kMaxMergeFanIn = 32;

  struct KeySpec {
    LogicalType type;
    bool is_desc = false;
    bool nulls_first = false;
  };

  struct Run {
    uint64_t start_offset = 0;
    uint64_t end_offset = 0;
    uint64_t row_count = 0;
    uint32_t run_id = 0;
  };

  struct MergeCursor {
    uint32_t run_id = 0;
    uint64_t seq_in_run = 0;
    SpillStream::Reader reader;
    RowLayout::RowBuffer current;
  };

  // Callback invoked in sorted `(group_id, order_by..., seq_no)` order during
  // `DrainInto()`. `arg_ptrs` points directly into a batch `DataChunk` column
  // vector for row `batch_row_idx`.
  using ApplyRowFn = std::function<Status(
      int64_t group_id, const std::vector<const Vector*>& arg_ptrs,
      size_t batch_row_idx)>;

  OrderedAggTracker(std::vector<LogicalType> arg_types,
                    std::span<const KeySpec> order_keys, bool is_distinct,
                    OperatorMemoryPool* tracker,
                    OperatorMemoryPool* spill_scratch_pool,
                    const ExecContext* exec_ctx, std::string spill_dir,
                    std::string spill_prefix);
  OrderedAggTracker(std::vector<LogicalType> arg_types,
                    const std::vector<PhysicalOrderByItem>& order_by,
                    bool is_distinct, OperatorMemoryPool* tracker,
                    OperatorMemoryPool* spill_scratch_pool,
                    const ExecContext* exec_ctx, std::string spill_dir,
                    std::string spill_prefix);
  ~OrderedAggTracker() noexcept;

  OrderedAggTracker(const OrderedAggTracker&) = delete;
  OrderedAggTracker& operator=(const OrderedAggTracker&) = delete;

  // Appends one row's `(group_id, order_keys..., seq_no, args...)`, spilling
  // a sorted run into `spill_file_` whenever `work_mem` is exceeded.
  [[nodiscard]] Status AppendRow(int64_t group_id,
                                 std::span<const Vector* const> order_vecs,
                                 std::span<const Vector* const> arg_vecs,
                                 size_t row_idx);

  // Sorts (or externally K-way merges) all buffered/spilled rows in ascending
  // `(group_id, order_by..., seq_no)` order, applying optional `DISTINCT`
  // adjacent deduplication, and streams them into `apply_row`. Releases all
  // memory and unlinks any `.spill` file before returning.
  [[nodiscard]] Status DrainInto(const ApplyRowFn& apply_row);

  // Releases all in-memory tuples and unlinks any backing spill file.
  void Reset() noexcept;

  [[nodiscard]] bool Empty() const noexcept {
    return runs_.empty() &&
           (in_mem_tuples_ == nullptr || in_mem_tuples_->RowCount() == 0);
  }

  [[nodiscard]] bool HasSpilled() const noexcept { return !runs_.empty(); }

 private:
  [[nodiscard]] Status FlushInMemoryRun();
  [[nodiscard]] Status CompactRunsIfNeeded();

  // Returns true iff compact rows `lhs` and `rhs` have equal `group_id` and
  // equal `arg_0..arg_{A-1}` columns (PG `IS NOT DISTINCT FROM` semantics).
  [[nodiscard]] bool SameDistinctKey(const uint8_t* lhs,
                                     const uint8_t* rhs) const noexcept;

  RowLayout layout_;
  std::vector<LogicalType> arg_types_;
  std::vector<SortOrderSpec> sort_specs_;
  size_t num_sort_keys_ = 0;
  size_t num_args_ = 0;
  size_t arg_src_offset_ = 0;
  bool is_distinct_ = false;

  OperatorMemoryPool* tracker_ = nullptr;
  OperatorMemoryPool* spill_scratch_pool_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  std::string spill_dir_;
  std::string spill_prefix_;

  std::unique_ptr<TupleDataCollection> in_mem_tuples_;
  std::unique_ptr<SpillStream> spill_file_;
  std::vector<Run> runs_;
  uint64_t next_seq_no_ = 0;

  // Reusable scratch buffers (cleared after every `AppendRow` so upstream
  // chunk `VectorBuffer`s are never pinned across calls).
  std::vector<Vector> append_vecs_;
  std::string spill_rec_buf_;
};

}  // namespace rocksql
