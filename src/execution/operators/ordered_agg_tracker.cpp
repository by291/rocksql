// =============================================================================
// execution/operators/ordered_agg_tracker.cpp — Spillable Per-Aggregate ORDER BY
// =============================================================================
//
// Implements `OrderedAggTracker`:
//   - Compact `TupleDataCollection` buffering of `[group_id, order_keys...,
//     seq_no, args...]` tracked against the operator's `OperatorMemoryPool`.
//   - Single-FD multi-run `SpillStream` spilling whenever `ShouldSpill()`
//     triggers, with bounded-fan-in (`kMaxMergeFanIn = 32`) compaction passes.
//   - Zero-`Value`-boxing batch materialization via
//     `RowLayout::WriteCompactRowToChunkAt` and O(1) adjacent deduplication
//     when combined with `DISTINCT`.
// =============================================================================

#include "execution/operators/ordered_agg_tracker.hpp"

#include <algorithm>
#include <numeric>
#include <utility>

#include "execution/spill_partition_set.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = 4096;

std::vector<OrderedAggTracker::KeySpec> ExtractKeySpecs(
    const std::vector<PhysicalOrderByItem>& order_by) {
  std::vector<OrderedAggTracker::KeySpec> keys;
  keys.reserve(order_by.size());
  for (const PhysicalOrderByItem& ob : order_by) {
    keys.push_back(OrderedAggTracker::KeySpec{
        .type = ob.expr ? ob.expr->return_type : LogicalType{TypeId::SQL_NULL},
        .is_desc = ob.is_desc,
        .nulls_first = ob.nulls_first,
    });
  }
  return keys;
}

RowLayout BuildOrderedAggLayout(
    std::span<const OrderedAggTracker::KeySpec> order_keys,
    const std::vector<LogicalType>& arg_types, bool is_distinct) {
  std::vector<LogicalType> types;
  types.reserve(2u + order_keys.size() + arg_types.size());
  types.push_back(LogicalType{TypeId::INT8});  // col 0: group_id
  for (const OrderedAggTracker::KeySpec& ob : order_keys) {
    types.push_back(ob.type);
  }
  if (is_distinct) {
    // Place `args...` before `seq_no` so `RowLayout::CompareRows` over the
    // leading prefix compares `(group_id, order_by..., args..., seq_no)`.
    for (const LogicalType& at : arg_types) {
      types.push_back(at);
    }
    types.push_back(LogicalType{TypeId::INT8});  // seq_no
  } else {
    types.push_back(LogicalType{TypeId::INT8});  // seq_no
    for (const LogicalType& at : arg_types) {
      types.push_back(at);
    }
  }
  return RowLayout(std::move(types));
}

std::vector<SortOrderSpec> BuildOrderedAggSortSpecs(
    std::span<const OrderedAggTracker::KeySpec> order_keys, size_t num_args,
    bool is_distinct) {
  std::vector<SortOrderSpec> specs;
  specs.reserve(2u + order_keys.size() + (is_distinct ? num_args : 0u));

  // Primary key (col 0): `group_id ASC` so all rows of a group drain
  // contiguously.
  specs.push_back(SortOrderSpec{
      .is_desc = false,
      .nulls_first = false,
  });

  // Secondary keys (cols 1..S): user-specified per-aggregate `ORDER BY`
  // expressions.
  for (const OrderedAggTracker::KeySpec& ob : order_keys) {
    specs.push_back(SortOrderSpec{
        .is_desc = ob.is_desc,
        .nulls_first = ob.nulls_first,
    });
  }

  // When combined with `DISTINCT`, compare all argument columns before
  // `seq_no` so identical `(group_id, arg_0..arg_{A-1})` tuples are guaranteed
  // contiguous even on multi-arg aggregates.
  if (is_distinct) {
    for (size_t a = 0; a < num_args; ++a) {
      specs.push_back(SortOrderSpec{
          .is_desc = false,
          .nulls_first = false,
      });
    }
  }

  // Final tie-breaker: monotonic arrival `seq_no ASC` for exact stability.
  specs.push_back(SortOrderSpec{
      .is_desc = false,
      .nulls_first = false,
  });
  return specs;
}

struct OrderedMergeHeapGreater {
  const RowLayout* layout = nullptr;
  std::span<const SortOrderSpec> sort_specs;
  const std::vector<std::unique_ptr<OrderedAggTracker::MergeCursor>>* cursors =
      nullptr;

  [[nodiscard]] bool operator()(size_t lhs_idx, size_t rhs_idx) const {
    const OrderedAggTracker::MergeCursor& lhs = *(*cursors)[lhs_idx];
    const OrderedAggTracker::MergeCursor& rhs = *(*cursors)[rhs_idx];
    const int cmp = layout->CompareRows(lhs.current.Data(), rhs.current.Data(),
                                        sort_specs);
    if (cmp != 0) {
      return cmp > 0;
    }
    if (lhs.run_id != rhs.run_id) {
      return lhs.run_id > rhs.run_id;
    }
    return lhs.seq_in_run > rhs.seq_in_run;
  }
};

Result<bool> InitOrderedCursor(SpillStream* spill_file,
                               const OrderedAggTracker::Run& run,
                               const RowLayout& layout,
                               OrderedAggTracker::MergeCursor* cursor) {
  cursor->run_id = run.run_id;
  cursor->seq_in_run = 0;
  cursor->reader = spill_file->NewRangeReader(run.start_offset, run.end_offset);
  if (!cursor->reader.status().ok()) {
    return cursor->reader.status();
  }
  if (!cursor->reader.Valid()) {
    return false;
  }
  if (Status st = layout.DeserializeRowToBuffer(cursor->reader.Payload(),
                                                &cursor->current);
      !st.ok()) {
    return st;
  }
  return true;
}

}  // namespace

OrderedAggTracker::OrderedAggTracker(
    std::vector<LogicalType> arg_types, std::span<const KeySpec> order_keys,
    bool is_distinct, OperatorMemoryPool* tracker,
    OperatorMemoryPool* spill_scratch_pool, const ExecContext* exec_ctx,
    std::string spill_dir, std::string spill_prefix)
    : layout_(BuildOrderedAggLayout(order_keys, arg_types, is_distinct)),
      arg_types_(std::move(arg_types)),
      sort_specs_(BuildOrderedAggSortSpecs(order_keys, arg_types_.size(),
                                           is_distinct)),
      num_sort_keys_(order_keys.size()),
      num_args_(arg_types_.size()),
      arg_src_offset_(is_distinct ? (1u + order_keys.size())
                                  : (2u + order_keys.size())),
      is_distinct_(is_distinct),
      tracker_(tracker),
      spill_scratch_pool_(spill_scratch_pool),
      exec_ctx_(exec_ctx),
      spill_dir_(std::move(spill_dir)),
      spill_prefix_(std::move(spill_prefix)),
      in_mem_tuples_(std::make_unique<TupleDataCollection>(layout_, tracker_)) {}

OrderedAggTracker::OrderedAggTracker(
    std::vector<LogicalType> arg_types,
    const std::vector<PhysicalOrderByItem>& order_by, bool is_distinct,
    OperatorMemoryPool* tracker, OperatorMemoryPool* spill_scratch_pool,
    const ExecContext* exec_ctx, std::string spill_dir,
    std::string spill_prefix)
    : OrderedAggTracker(std::move(arg_types), ExtractKeySpecs(order_by),
                        is_distinct, tracker, spill_scratch_pool, exec_ctx,
                        std::move(spill_dir), std::move(spill_prefix)) {}

OrderedAggTracker::~OrderedAggTracker() noexcept {
  Reset();
}

void OrderedAggTracker::Reset() noexcept {
  append_vecs_.clear();
  if (in_mem_tuples_ != nullptr) {
    in_mem_tuples_->Reset();
  }
  runs_.clear();
  spill_file_.reset();
  next_seq_no_ = 0;
}

bool OrderedAggTracker::SameDistinctKey(const uint8_t* lhs,
                                        const uint8_t* rhs) const noexcept {
  if (!layout_.EqualCompactRowRanges(lhs, rhs, /*start_col=*/0u,
                                     /*col_count=*/1u)) {
    return false;
  }
  if (num_args_ == 0u) {
    return true;
  }
  return layout_.EqualCompactRowRanges(lhs, rhs, arg_src_offset_, num_args_);
}

Status OrderedAggTracker::AppendRow(int64_t group_id,
                                    std::span<const Vector* const> order_vecs,
                                    std::span<const Vector* const> arg_vecs,
                                    size_t row_idx) {
  if (order_vecs.size() != num_sort_keys_ || arg_vecs.size() != num_args_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "OrderedAggTracker::AppendRow column arity mismatch");
  }

  // Construct lightweight shallow vector view and clear immediately before
  // returning so no upstream chunk buffer stays pinned.
  struct ClearGuard {
    std::vector<Vector>* vecs;
    ~ClearGuard() noexcept { vecs->clear(); }
  } guard{&append_vecs_};

  append_vecs_.clear();
  append_vecs_.reserve(2u + num_sort_keys_ + num_args_);
  append_vecs_.emplace_back(Value::MakeInt8(group_id));
  for (const Vector* ov : order_vecs) {
    append_vecs_.push_back(*ov);
  }
  if (is_distinct_) {
    for (const Vector* av : arg_vecs) {
      append_vecs_.push_back(*av);
    }
    append_vecs_.emplace_back(
        Value::MakeInt8(static_cast<int64_t>(next_seq_no_++)));
  } else {
    append_vecs_.emplace_back(
        Value::MakeInt8(static_cast<int64_t>(next_seq_no_++)));
    for (const Vector* av : arg_vecs) {
      append_vecs_.push_back(*av);
    }
  }

  (void)in_mem_tuples_->AppendRowFromVectors(append_vecs_, row_idx);

  if (!spill_dir_.empty() && tracker_ != nullptr &&
      in_mem_tuples_->RowCount() > 0 && tracker_->ShouldSpill()) {
    return FlushInMemoryRun();
  }
  return Status::Ok();
}

Status OrderedAggTracker::FlushInMemoryRun() {
  const uint64_t n = in_mem_tuples_->RowCount();
  if (n == 0) {
    return Status::Ok();
  }

  std::vector<uint64_t> row_ids(static_cast<size_t>(n));
  std::iota(row_ids.begin(), row_ids.end(), uint64_t{0});

  const std::span<const SortOrderSpec> specs(sort_specs_);
  std::sort(row_ids.begin(), row_ids.end(), [&](uint64_t a, uint64_t b) {
    return layout_.CompareRows(in_mem_tuples_->RowPtr(a),
                               in_mem_tuples_->RowPtr(b), specs) < 0;
  });

  if (spill_file_ == nullptr) {
    spill_file_ = std::make_unique<SpillStream>(
        spill_dir_, spill_prefix_, SpillCompressionForExec(exec_ctx_),
        SpillEngineForExec(exec_ctx_), spill_scratch_pool_);
  }

  const uint64_t start_offset = spill_file_->CurrentWriteOffset();
  const uint64_t start_uncompressed = spill_file_->TotalUncompressedBytes();

  for (size_t i = 0; i < row_ids.size(); ++i) {
    if ((i % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (Status st = layout_.SerializeRow(in_mem_tuples_->RowPtr(row_ids[i]),
                                         &spill_rec_buf_);
        !st.ok()) {
      return st;
    }
    if (Status st = spill_file_->AppendRecord(spill_rec_buf_); !st.ok()) {
      return st;
    }
  }

  if (Status st = spill_file_->Flush(); !st.ok()) {
    return st;
  }

  const uint64_t end_offset = spill_file_->CurrentWriteOffset();
  const uint64_t end_uncompressed = spill_file_->TotalUncompressedBytes();
  if (tracker_ != nullptr) {
    tracker_->RecordSpill(end_offset - start_offset,
                          end_uncompressed - start_uncompressed,
                          /*runs=*/1u);
  }

  runs_.push_back(Run{
      .start_offset = start_offset,
      .end_offset = end_offset,
      .row_count = n,
      .run_id = static_cast<uint32_t>(runs_.size()),
  });

  in_mem_tuples_->Reset();
  return Status::Ok();
}

Status OrderedAggTracker::CompactRunsIfNeeded() {
  const std::span<const SortOrderSpec> specs(sort_specs_);

  while (runs_.size() > kMaxMergeFanIn) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    auto replacement = std::make_unique<SpillStream>(
        spill_dir_, spill_prefix_ + "_c", SpillCompressionForExec(exec_ctx_),
        SpillEngineForExec(exec_ctx_), spill_scratch_pool_);
    std::vector<Run> next_runs;
    next_runs.reserve((runs_.size() + kMaxMergeFanIn - 1u) / kMaxMergeFanIn);

    for (size_t gs = 0; gs < runs_.size(); gs += kMaxMergeFanIn) {
      const size_t ge = std::min(gs + kMaxMergeFanIn, runs_.size());

      std::vector<std::unique_ptr<MergeCursor>> cursors;
      cursors.reserve(ge - gs);
      std::vector<size_t> heap;
      heap.reserve(ge - gs);
      const OrderedMergeHeapGreater comp{&layout_, specs, &cursors};

      for (size_t i = gs; i < ge; ++i) {
        auto cur = std::make_unique<MergeCursor>();
        auto init_res =
            InitOrderedCursor(spill_file_.get(), runs_[i], layout_, cur.get());
        if (!init_res.ok()) {
          return init_res.status();
        }
        if (init_res.value()) {
          const size_t slot = cursors.size();
          cursors.push_back(std::move(cur));
          heap.push_back(slot);
          std::push_heap(heap.begin(), heap.end(), comp);
        }
      }

      const uint64_t start_offset = replacement->CurrentWriteOffset();
      const uint64_t start_uncompressed = replacement->TotalUncompressedBytes();
      uint64_t merged_rows = 0;

      while (!heap.empty()) {
        if ((merged_rows % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            return st;
          }
        }

        std::pop_heap(heap.begin(), heap.end(), comp);
        const size_t slot = heap.back();
        heap.pop_back();

        MergeCursor& cur = *cursors[slot];
        if (Status st = replacement->AppendRecord(cur.reader.Payload());
            !st.ok()) {
          return st;
        }
        ++merged_rows;

        cur.reader.Next();
        if (!cur.reader.status().ok()) {
          return cur.reader.status();
        }
        if (cur.reader.Valid()) {
          if (Status st = layout_.DeserializeRowToBuffer(cur.reader.Payload(),
                                                         &cur.current);
              !st.ok()) {
            return st;
          }
          ++cur.seq_in_run;
          heap.push_back(slot);
          std::push_heap(heap.begin(), heap.end(), comp);
        }
      }

      if (Status st = replacement->Flush(); !st.ok()) {
        return st;
      }

      const uint64_t end_offset = replacement->CurrentWriteOffset();
      const uint64_t end_uncompressed = replacement->TotalUncompressedBytes();
      if (tracker_ != nullptr) {
        tracker_->RecordSpill(end_offset - start_offset,
                              end_uncompressed - start_uncompressed,
                              /*runs=*/1u);
      }

      next_runs.push_back(Run{
          .start_offset = start_offset,
          .end_offset = end_offset,
          .row_count = merged_rows,
          .run_id = static_cast<uint32_t>(next_runs.size()),
      });
    }

    spill_file_ = std::move(replacement);
    runs_ = std::move(next_runs);
  }

  return Status::Ok();
}

Status OrderedAggTracker::DrainInto(const ApplyRowFn& apply_row) {
  struct ResetGuard {
    OrderedAggTracker* self;
    ~ResetGuard() noexcept { self->Reset(); }
  } guard{this};

  if (Empty()) {
    return Status::Ok();
  }

  // Prepare reusable emission batch `[group_id, arg_0..arg_{A-1}]`.
  std::vector<LogicalType> batch_types;
  batch_types.reserve(1u + num_args_);
  batch_types.push_back(LogicalType{TypeId::INT8});
  for (const LogicalType& at : arg_types_) {
    batch_types.push_back(at);
  }

  DataChunk batch;
  batch.Initialize(batch_types, kStandardVectorSize);
  std::vector<const Vector*> arg_ptrs;
  arg_ptrs.reserve(num_args_);
  for (size_t a = 0; a < num_args_; ++a) {
    arg_ptrs.push_back(&batch.data(1u + a));
  }

  const size_t arg_src_offset = arg_src_offset_;

  auto flush_batch = [&](size_t batch_len) -> Status {
    batch.SetCardinality(batch_len);
    for (size_t r = 0; r < batch_len; ++r) {
      const int64_t gid = batch.data(0).GetInt8(r);
      if (Status st = apply_row(gid, arg_ptrs, r); !st.ok()) {
        return st;
      }
    }
    batch.Reset();
    return Status::Ok();
  };

  const std::span<const SortOrderSpec> specs(sort_specs_);

  // Fast path: zero spilled runs — sort `in_mem_tuples_` once and stream.
  if (runs_.empty()) {
    const uint64_t n = in_mem_tuples_->RowCount();
    std::vector<uint64_t> row_ids(static_cast<size_t>(n));
    std::iota(row_ids.begin(), row_ids.end(), uint64_t{0});

    std::sort(row_ids.begin(), row_ids.end(), [&](uint64_t a, uint64_t b) {
      return layout_.CompareRows(in_mem_tuples_->RowPtr(a),
                                 in_mem_tuples_->RowPtr(b), specs) < 0;
    });

    const uint8_t* prev_ptr = nullptr;
    size_t batch_len = 0;

    for (size_t i = 0; i < row_ids.size(); ++i) {
      if ((i % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      const uint8_t* cur_ptr = in_mem_tuples_->RowPtr(row_ids[i]);
      if (is_distinct_ && prev_ptr != nullptr &&
          SameDistinctKey(prev_ptr, cur_ptr)) {
        continue;
      }
      prev_ptr = cur_ptr;

      layout_.WriteCompactRowToChunkAt(cur_ptr, /*src_col_offset=*/0u,
                                       /*col_count=*/1u, &batch, batch_len,
                                       /*dst_col_offset=*/0u);
      if (num_args_ > 0u) {
        layout_.WriteCompactRowToChunkAt(cur_ptr, arg_src_offset, num_args_,
                                         &batch, batch_len,
                                         /*dst_col_offset=*/1u);
      }
      ++batch_len;
      if (batch_len == kStandardVectorSize) {
        if (Status st = flush_batch(batch_len); !st.ok()) {
          return st;
        }
        batch_len = 0;
      }
    }

    if (batch_len > 0) {
      if (Status st = flush_batch(batch_len); !st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  }

  // External K-way merge path: flush any trailing resident rows first, compact
  // fan-in to `<= kMaxMergeFanIn`, and stream merged records into `apply_row`.
  if (in_mem_tuples_->RowCount() > 0) {
    if (Status st = FlushInMemoryRun(); !st.ok()) {
      return st;
    }
  }
  if (Status st = CompactRunsIfNeeded(); !st.ok()) {
    return st;
  }

  std::vector<std::unique_ptr<MergeCursor>> cursors;
  cursors.reserve(runs_.size());
  std::vector<size_t> heap;
  heap.reserve(runs_.size());
  const OrderedMergeHeapGreater comp{&layout_, specs, &cursors};

  for (const Run& run : runs_) {
    auto cur = std::make_unique<MergeCursor>();
    auto init_res =
        InitOrderedCursor(spill_file_.get(), run, layout_, cur.get());
    if (!init_res.ok()) {
      return init_res.status();
    }
    if (init_res.value()) {
      const size_t slot = cursors.size();
      cursors.push_back(std::move(cur));
      heap.push_back(slot);
      std::push_heap(heap.begin(), heap.end(), comp);
    }
  }

  RowLayout::RowBuffer prev_distinct_buf;
  bool has_prev_distinct = false;
  size_t batch_len = 0;
  uint64_t emitted = 0;

  while (!heap.empty()) {
    if ((emitted % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    std::pop_heap(heap.begin(), heap.end(), comp);
    const size_t slot = heap.back();
    heap.pop_back();

    MergeCursor& cur = *cursors[slot];
    const uint8_t* cur_ptr = cur.current.Data();

    bool skip_dup = false;
    if (is_distinct_) {
      if (has_prev_distinct &&
          SameDistinctKey(prev_distinct_buf.Data(), cur_ptr)) {
        skip_dup = true;
      } else {
        // Save current row payload into `prev_distinct_buf` before advancing
        // `cur.reader`.
        if (Status st = layout_.DeserializeRowToBuffer(cur.reader.Payload(),
                                                       &prev_distinct_buf);
            !st.ok()) {
          return st;
        }
        has_prev_distinct = true;
      }
    }

    if (!skip_dup) {
      layout_.WriteCompactRowToChunkAt(cur_ptr, /*src_col_offset=*/0u,
                                       /*col_count=*/1u, &batch, batch_len,
                                       /*dst_col_offset=*/0u);
      if (num_args_ > 0u) {
        layout_.WriteCompactRowToChunkAt(cur_ptr, arg_src_offset, num_args_,
                                         &batch, batch_len,
                                         /*dst_col_offset=*/1u);
      }
      ++batch_len;
      ++emitted;

      if (batch_len == kStandardVectorSize) {
        if (Status st = flush_batch(batch_len); !st.ok()) {
          return st;
        }
        batch_len = 0;
      }
    }

    cur.reader.Next();
    if (!cur.reader.status().ok()) {
      return cur.reader.status();
    }
    if (cur.reader.Valid()) {
      if (Status st = layout_.DeserializeRowToBuffer(cur.reader.Payload(),
                                                     &cur.current);
          !st.ok()) {
        return st;
      }
      ++cur.seq_in_run;
      heap.push_back(slot);
      std::push_heap(heap.begin(), heap.end(), comp);
    }
  }

  if (batch_len > 0) {
    if (Status st = flush_batch(batch_len); !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

}  // namespace rocksql
