// =============================================================================
// execution/operators/topn.cpp — Bounded Max-Heap TopN with Spill Fallback
// =============================================================================
//
// Implements `TopNState`, `TopNSink`, and `TopNSource`:
//   - Zero-limit fast path (`limit == 0`): short-circuits the child pipeline on
//     the first `Consume()` with zero memory allocated.
//   - Bounded max-heap path (`0 < limit && offset + limit <= kMaxTopNHeapRows`,
//     checked without signed `int64_t` overflow UB):
//       * Retains at most `K = offset + limit` compact rows in a non-movable
//         `RowBuffer` slot pool governed by `MemoryTracker`.
//       * Zero-allocation fast-reject compares incoming `Vector` keys directly
//         against `heap.front()` via `RowLayout::CompareVectorsToCompactRow`
//         before packing or reserving bytes.
//       * Ties break by arrival `seq` (`lhs.seq < rhs.seq` in max-heap) so
//         evictions and final ascending output match `std::stable_sort`.
//       * If `MemoryTracker::TryReserve` fails mid-stream (`work_mem` exceeded),
//         sorts the current heap ascending, flushes it to `fallback_sort` as
//         `SortRun 0` (`run_id = 0`), releases ALL heap memory BEFORE feeding
//         the triggering and remaining rows into `SortSink` (`run_id >= 1`),
//         guaranteeing exact stability with zero 2x peak memory spike.
//   - Large-`K` / NULL-`limit` fallback path: delegates directly to internal
//     `SortState` (`telemetry = nullptr`) and applies overflow-safe `(offset,
//     limit)` slicing in `TopNSource::GetData()`.
// =============================================================================

#include "execution/analytics_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = 4096;

// Computes tracked resident memory footprint of one `TopNState::HeapEntry`.
uint64_t ComputeEntryTrackedBytes(const RowLayout::RowBuffer& row) noexcept {
  return static_cast<uint64_t>(sizeof(TopNState::HeapEntry) + sizeof(size_t) +
                               row.fixed_slot.size() +
                               row.varlen_arena.size());
}

// Max-heap comparator over slot indices (`heap.front()` is ALWAYS the worst
// element: largest key by `CompareRows`, or largest arrival `seq` on tie).
struct TopNMaxHeapLess {
  const RowLayout* layout = nullptr;
  std::span<const SortOrderSpec> order_specs;
  const std::vector<std::unique_ptr<TopNState::HeapEntry>>* slots = nullptr;

  [[nodiscard]] bool operator()(size_t lhs_idx, size_t rhs_idx) const {
    const TopNState::HeapEntry& lhs = *(*slots)[lhs_idx];
    const TopNState::HeapEntry& rhs = *(*slots)[rhs_idx];

    const int cmp = layout->CompareRows(lhs.row.Data(), rhs.row.Data(),
                                        order_specs);
    if (cmp != 0) {
      return cmp < 0;
    }
    return lhs.seq < rhs.seq;
  }
};

// Ascending final-output comparator (`CompareRows < 0`, tie-break `seq` asc).
struct TopNAscendingLess {
  const RowLayout* layout = nullptr;
  std::span<const SortOrderSpec> order_specs;
  const std::vector<std::unique_ptr<TopNState::HeapEntry>>* slots = nullptr;

  [[nodiscard]] bool operator()(size_t lhs_idx, size_t rhs_idx) const {
    const TopNState::HeapEntry& lhs = *(*slots)[lhs_idx];
    const TopNState::HeapEntry& rhs = *(*slots)[rhs_idx];

    const int cmp = layout->CompareRows(lhs.row.Data(), rhs.row.Data(),
                                        order_specs);
    if (cmp != 0) {
      return cmp < 0;
    }
    return lhs.seq < rhs.seq;
  }
};

}  // namespace

// =============================================================================
// TopNState
// =============================================================================

TopNState::TopNState(std::optional<int64_t> limit_val,
                     std::optional<int64_t> off_val, const ExecContext* ctx,
                     detail::PipelineTelemetryTable* tel,
                     const PhysicalPlanNode* node)
    : tracker((ctx != nullptr) ? ctx->memory_manager : nullptr,
              (ctx != nullptr) ? ctx->work_mem_bytes : kDefaultWorkMemBytes),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      limit_opt(limit_val),
      offset_val(off_val.value_or(0)) {
  if (limit_opt.has_value() && *limit_opt == 0) {
    mode = Mode::ZERO_LIMIT;
    heap_capacity = 0;
    return;
  }

  // Overflow-safe check strictly BEFORE computing `offset_val + *limit_opt`:
  // prevents signed `int64_t` overflow UB on `LIMIT INT64_MAX OFFSET 1`.
  const bool use_heap =
      limit_opt.has_value() && *limit_opt > 0 &&
      offset_val <= kMaxTopNHeapRows &&
      *limit_opt <= kMaxTopNHeapRows - offset_val;

  if (use_heap) {
    mode = Mode::HEAP;
    heap_capacity = static_cast<size_t>(offset_val + *limit_opt);
  } else {
    mode = Mode::FALLBACK_SORT;
    heap_capacity = 0;
  }
}

TopNState::~TopNState() noexcept { Cleanup(); }

void TopNState::ReleaseHeapMemory() noexcept {
  uint64_t total_tracked = 0;
  for (const auto& entry : slots) {
    if (entry != nullptr) {
      total_tracked += entry->tracked_bytes;
    }
  }
  heap.clear();
  std::vector<size_t>().swap(heap);
  slots.clear();
  std::vector<std::unique_ptr<HeapEntry>>().swap(slots);
  if (total_tracked > 0) {
    tracker.Release(total_tracked);
  }
}

void TopNState::ReportTelemetry() noexcept {
  if (telemetry == nullptr || plan_node == nullptr) {
    return;
  }

  uint64_t peak = tracker.peak_bytes();
  uint64_t total_spilled = tracker.spilled_bytes();
  uint32_t total_runs = tracker.spill_count();

  if (fallback_sort != nullptr) {
    peak = std::max(peak, fallback_sort->tracker.peak_bytes());
    total_spilled += fallback_sort->tracker.spilled_bytes();
    total_runs += fallback_sort->tracker.spill_count();
  }

  const uint64_t spilled_delta = (total_spilled >= reported_spilled_bytes)
                                     ? (total_spilled - reported_spilled_bytes)
                                     : 0;
  const uint32_t runs_delta = (total_runs >= reported_spill_runs)
                                  ? (total_runs - reported_spill_runs)
                                  : 0;

  if (peak > 0 || spilled_delta > 0 || runs_delta > 0) {
    telemetry->RecordMemoryStats(plan_node, peak, spilled_delta, runs_delta);
  }

  reported_spilled_bytes = total_spilled;
  reported_spill_runs = total_runs;
}

void TopNState::Cleanup() noexcept {
  ReleaseHeapMemory();

  if (fallback_source != nullptr) {
    fallback_source->Close();
    fallback_source.reset();
  }
  if (fallback_sort != nullptr) {
    fallback_sort->Cleanup();
  }

  ReportTelemetry();
  closed = true;
}

// =============================================================================
// TopNSink
// =============================================================================

TopNSink::TopNSink(std::shared_ptr<TopNState> state,
                   std::vector<BoundOrderByItem> order_by,
                   std::vector<LogicalType> schema_types,
                   const ExecContext* exec_ctx)
    : state_(std::move(state)),
      order_by_(std::move(order_by)),
      schema_types_(std::move(schema_types)),
      exec_ctx_(exec_ctx) {
  if (state_ == nullptr) {
    return;
  }

  state_->num_keys = order_by_.size();
  state_->num_payload = schema_types_.size();
  state_->order_specs.clear();
  state_->order_specs.reserve(order_by_.size());

  std::vector<LogicalType> combined_types;
  combined_types.reserve(order_by_.size() + schema_types_.size());
  for (const BoundOrderByItem& ob : order_by_) {
    state_->order_specs.push_back(SortOrderSpec{ob.is_desc, ob.nulls_first});
    combined_types.push_back((ob.expr != nullptr)
                                 ? ob.expr->return_type
                                 : LogicalType{TypeId::SQL_NULL});
  }
  for (const LogicalType& t : schema_types_) {
    combined_types.push_back(t);
  }
  state_->layout = RowLayout(std::move(combined_types));

  // If `K` is unbounded or exceeds `kMaxTopNHeapRows`, initialize internal
  // fallback `SortState` immediately (`telemetry = nullptr`).
  if (state_->mode == TopNState::Mode::FALLBACK_SORT) {
    state_->fallback_sort = std::make_shared<SortState>(
        exec_ctx_, /*tel=*/nullptr, /*node=*/nullptr);
    fallback_sink_ = std::make_unique<SortSink>(
        state_->fallback_sort, CloneOrderByForFallback(), schema_types_,
        exec_ctx_);
  }
}

std::vector<BoundOrderByItem> TopNSink::CloneOrderByForFallback() const {
  std::vector<BoundOrderByItem> cloned;
  cloned.reserve(order_by_.size());
  for (const BoundOrderByItem& ob : order_by_) {
    cloned.push_back(BoundOrderByItem{
        ob.expr ? ob.expr->Clone() : nullptr, ob.is_desc, ob.nulls_first});
  }
  return cloned;
}

Result<SinkResult> TopNSink::TransitionToSpillFallback(const DataChunk& chunk,
                                                       size_t trigger_row) {
  // 1. Construct internal `SortState` (`telemetry = nullptr`) + `SortSink`
  //    (zero resident memory allocated yet; configures `spill_file`).
  state_->fallback_sort = std::make_shared<SortState>(
      exec_ctx_, /*tel=*/nullptr, /*node=*/nullptr);
  fallback_sink_ = std::make_unique<SortSink>(
      state_->fallback_sort, CloneOrderByForFallback(), schema_types_,
      exec_ctx_);

  // 2. Sort the currently buffered heap entries ascending by `(key, seq)` and
  //    flush them directly into `fallback_sort->spill_file` as `SortRun 0`
  //    (`run_id = 0`, `next_run_id = 1`). Every subsequent row consumed by
  //    `fallback_sink_` will carry `run_id >= 1`, preserving exact arrival
  //    stability across the handoff!
  if (!state_->heap.empty()) {
    const TopNAscendingLess asc_comp{
        &state_->layout, state_->order_specs, &state_->slots};
    std::sort(state_->heap.begin(), state_->heap.end(), asc_comp);

    const uint64_t start_offset =
        state_->fallback_sort->spill_file.CurrentWriteOffset();
    std::string rec_buf;
    rec_buf.reserve(state_->layout.row_width() + 64);

    for (size_t i = 0; i < state_->heap.size(); ++i) {
      if ((i % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }
      const size_t slot_idx = state_->heap[i];
      if (Status st = state_->layout.SerializeRow(
              state_->slots[slot_idx]->row.Data(), &rec_buf);
          !st.ok()) {
        return st;
      }
      if (Status st = state_->fallback_sort->spill_file.AppendRecord(rec_buf);
          !st.ok()) {
        return st;
      }
    }

    if (Status st = state_->fallback_sort->spill_file.Flush(); !st.ok()) {
      return st;
    }

    const uint64_t end_offset =
        state_->fallback_sort->spill_file.CurrentWriteOffset();
    state_->fallback_sort->runs.push_back(SortState::SortRun{
        .start_offset = start_offset,
        .end_offset = end_offset,
        .row_count = static_cast<uint64_t>(state_->heap.size()),
        .run_id = state_->fallback_sort->next_run_id++,
    });
    state_->fallback_sort->tracker.RecordSpill(end_offset - start_offset, 1);
  }

  // 3. Free ALL TopN heap memory BEFORE feeding remaining rows to
  //    `fallback_sink_` so peak memory never doubles across the transition!
  state_->ReleaseHeapMemory();
  state_->mode = TopNState::Mode::FALLBACK_SORT;

  // 4. Zero-copy slice `[trigger_row .. chunk.size())` and delegate to
  //    `fallback_sink_`.
  const size_t rem_count = chunk.size() - trigger_row;
  if (rem_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  DataChunk rem;
  rem.Reference(chunk);
  if (trigger_row > 0) {
    SelectionVector sel;
    sel.resize(rem_count);
    for (size_t i = 0; i < rem_count; ++i) {
      sel.indices[i] = static_cast<uint32_t>(trigger_row + i);
    }
    rem.Slice(sel, rem_count);
  }

  return fallback_sink_->Consume(rem);
}

Result<SinkResult> TopNSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TopNSink::Consume called with null state");
  }

  if (state_->mode == TopNState::Mode::ZERO_LIMIT) {
    return SinkResult::FINISHED;
  }

  if (state_->mode == TopNState::Mode::FALLBACK_SORT) {
    return fallback_sink_->Consume(chunk);
  }

  const size_t col_count = chunk.column_count();
  if (col_count != schema_types_.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TopNSink::Consume: chunk column count mismatch");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  // Evaluate all `ORDER BY` key expressions once across the incoming batch.
  std::vector<Vector> combined_cols;
  combined_cols.reserve(order_by_.size() + col_count);
  for (const BoundOrderByItem& ob : order_by_) {
    if (ob.expr == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "TopNSink::Consume encountered null order_by expr");
    }
    combined_cols.emplace_back(ob.expr->return_type, row_count);
    if (Status st = ExpressionExecutor::Evaluate(
            *ob.expr, chunk, &combined_cols.back(), exec_ctx_);
        !st.ok()) {
      return st;
    }
  }

  // Append zero-copy shared payload `Vector` handles right behind keys.
  for (size_t c = 0; c < col_count; ++c) {
    combined_cols.push_back(chunk.data(c));
  }

  const std::span<const Vector> all_vecs(combined_cols);
  const std::span<const Vector> key_vecs(combined_cols.data(),
                                         state_->num_keys);
  const std::span<const SortOrderSpec> specs(state_->order_specs);
  const TopNMaxHeapLess heap_comp{&state_->layout, specs, &state_->slots};

  const bool can_spill =
      (exec_ctx_ != nullptr && !exec_ctx_->spill_dir.empty());

  for (size_t r = 0; r < row_count; ++r) {
    if ((r % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    if (state_->slots.size() < state_->heap_capacity) {
      auto entry = std::make_unique<TopNState::HeapEntry>();
      state_->layout.PackVectorTupleToBuffer(all_vecs, r, &entry->row);
      const uint64_t need_bytes = ComputeEntryTrackedBytes(entry->row);

      if (can_spill && state_->tracker.ShouldSpill(need_bytes)) {
        entry.reset();
        return TransitionToSpillFallback(chunk, r);
      }
      state_->tracker.Reserve(need_bytes);

      entry->seq = state_->next_seq++;
      entry->tracked_bytes = need_bytes;

      const size_t slot_idx = state_->slots.size();
      state_->slots.push_back(std::move(entry));
      state_->heap.push_back(slot_idx);
      std::push_heap(state_->heap.begin(), state_->heap.end(), heap_comp);
      continue;
    }

    // Heap is full (`size == K`): fast-reject without packing or allocation!
    // Because arrival `seq` strictly increases, any row with `cmp >= 0` (even
    // `cmp == 0`!) is strictly worse than `heap.front()` and is skipped!
    const size_t worst_slot = state_->heap.front();
    const int cmp = state_->layout.CompareVectorsToCompactRow(
        key_vecs, r, state_->slots[worst_slot]->row.Data(), specs);
    if (cmp >= 0) {
      continue;
    }

    // Incoming row strictly beats `worst_slot`: pack and adjust memory tracking.
    auto replacement = std::make_unique<TopNState::HeapEntry>();
    state_->layout.PackVectorTupleToBuffer(all_vecs, r, &replacement->row);
    const uint64_t new_bytes = ComputeEntryTrackedBytes(replacement->row);
    const uint64_t old_bytes = state_->slots[worst_slot]->tracked_bytes;

    if (new_bytes > old_bytes) {
      const uint64_t delta = new_bytes - old_bytes;
      if (can_spill && state_->tracker.ShouldSpill(delta)) {
        replacement.reset();
        return TransitionToSpillFallback(chunk, r);
      }
      state_->tracker.Reserve(delta);
    } else if (old_bytes > new_bytes) {
      state_->tracker.Release(old_bytes - new_bytes);
    }

    replacement->seq = state_->next_seq++;
    replacement->tracked_bytes = new_bytes;

    // Pop `worst_slot` to the back of `heap`, swap in `replacement`, and sift
    // back into the max-heap in `O(log K)`.
    std::pop_heap(state_->heap.begin(), state_->heap.end(), heap_comp);
    state_->slots[worst_slot] = std::move(replacement);
    std::push_heap(state_->heap.begin(), state_->heap.end(), heap_comp);
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status TopNSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TopNSink::Finalize called with null state");
  }

  if (state_->mode == TopNState::Mode::ZERO_LIMIT) {
    state_->finalized = true;
    state_->ReportTelemetry();
    return Status::Ok();
  }

  if (state_->mode == TopNState::Mode::FALLBACK_SORT) {
    if (Status st = fallback_sink_->Finalize(); !st.ok()) {
      return st;
    }
    state_->fallback_source =
        std::make_unique<SortSource>(state_->fallback_sort, schema_types_);
    state_->finalized = true;
    state_->ReportTelemetry();
    return Status::Ok();
  }

  // Sort the bounded `<= K` heap ascending by `(key, seq)` and compute the
  // `[offset .. size)` output slice.
  if (!state_->heap.empty()) {
    const TopNAscendingLess asc_comp{
        &state_->layout, state_->order_specs, &state_->slots};
    std::sort(state_->heap.begin(), state_->heap.end(), asc_comp);
  }

  state_->sorted_cursor = std::min<size_t>(
      state_->heap.size(), static_cast<size_t>(state_->offset_val));
  state_->sorted_end = state_->heap.size();

  state_->finalized = true;
  state_->ReportTelemetry();
  return Status::Ok();
}

// =============================================================================
// TopNSource
// =============================================================================

TopNSource::TopNSource(std::shared_ptr<TopNState> state,
                       std::vector<LogicalType> output_types)
    : state_(std::move(state)),
      output_types_(std::move(output_types)),
      remaining_offset_((state_ != nullptr) ? state_->offset_val : 0),
      remaining_limit_((state_ != nullptr) ? state_->limit_opt : std::nullopt) {
}

Result<SourceResult> TopNSource::GetData(DataChunk* chunk) {
  if (state_ == nullptr || !state_->finalized || chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TopNSource::GetData called on unfinalized state");
  }

  chunk->Reset();

  if (state_->mode == TopNState::Mode::ZERO_LIMIT) {
    state_->ReportTelemetry();
    return SourceResult::FINISHED;
  }

  if (state_->mode == TopNState::Mode::HEAP) {
    if (state_->sorted_cursor >= state_->sorted_end) {
      state_->ReportTelemetry();
      return SourceResult::FINISHED;
    }

    const size_t remaining = state_->sorted_end - state_->sorted_cursor;
    const size_t batch = std::min(kStandardVectorSize, remaining);
    const size_t num_keys = state_->num_keys;
    const size_t num_payload = state_->num_payload;

    for (size_t i = 0; i < batch; ++i) {
      const size_t slot_idx = state_->heap[state_->sorted_cursor + i];
      state_->layout.WriteCompactRowToChunk(
          state_->slots[slot_idx]->row.Data(), num_keys, num_payload, chunk, i);
    }

    state_->sorted_cursor += batch;
    chunk->SetCardinality(batch);
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  // `Mode::FALLBACK_SORT`: pull sorted chunks from `fallback_source` while
  // applying overflow-safe `(remaining_offset_, remaining_limit_)` slicing.
  if (state_->fallback_source == nullptr) {
    state_->ReportTelemetry();
    return SourceResult::FINISHED;
  }

  if (remaining_limit_.has_value() && *remaining_limit_ <= 0) {
    state_->ReportTelemetry();
    return SourceResult::FINISHED;
  }

  if (!fallback_chunk_init_) {
    fallback_chunk_.Initialize(output_types_, kStandardVectorSize);
    fallback_chunk_init_ = true;
  }

  while (true) {
    auto res = state_->fallback_source->GetData(&fallback_chunk_);
    if (!res.ok()) {
      return res.status();
    }

    const size_t n = fallback_chunk_.size();
    if (n == 0) {
      if (res.value() == SourceResult::FINISHED) {
        state_->ReportTelemetry();
        return SourceResult::FINISHED;
      }
      continue;
    }

    // Skip rows covered by `OFFSET` without overflowing `int64_t`.
    size_t start_row = 0;
    if (remaining_offset_ > 0) {
      const size_t skip = static_cast<size_t>(
          std::min<int64_t>(remaining_offset_, static_cast<int64_t>(n)));
      remaining_offset_ -= static_cast<int64_t>(skip);
      start_row = skip;
      if (start_row >= n) {
        if (res.value() == SourceResult::FINISHED) {
          state_->ReportTelemetry();
          return SourceResult::FINISHED;
        }
        continue;
      }
    }

    size_t emit_count = n - start_row;
    if (remaining_limit_.has_value()) {
      emit_count = static_cast<size_t>(std::min<int64_t>(
          *remaining_limit_, static_cast<int64_t>(emit_count)));
      *remaining_limit_ -= static_cast<int64_t>(emit_count);
    }

    if (emit_count == 0) {
      state_->ReportTelemetry();
      return SourceResult::FINISHED;
    }

    chunk->Reference(fallback_chunk_);
    if (start_row > 0 || emit_count < n) {
      SelectionVector sel;
      sel.resize(emit_count);
      for (size_t i = 0; i < emit_count; ++i) {
        sel.indices[i] = static_cast<uint32_t>(start_row + i);
      }
      chunk->Slice(sel, emit_count);
    }

    return SourceResult::HAVE_MORE_OUTPUT;
  }
}

void TopNSource::Close() noexcept {
  if (state_ != nullptr) {
    state_->Cleanup();
  }
}

}  // namespace rocksql
