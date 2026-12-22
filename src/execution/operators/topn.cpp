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
//         `RowBuffer` slot pool governed by `OperatorMemoryPool`.
//       * Zero-allocation fast-reject compares incoming `Vector` keys directly
//         against `heap.front()` via `RowLayout::CompareVectorsToCompactRow`
//         before packing or reserving bytes.
//       * Ties break by arrival `seq` (`lhs.seq < rhs.seq` in max-heap) so
//         evictions and final ascending output match `std::stable_sort`.
//       * If `OperatorMemoryPool::TryReserve` fails mid-stream (`work_mem`
//         exceeded),
//         sorts the current heap ascending, flushes it to `fallback_sort` as
//         `SortRun 0` (`run_id = 0`), releases ALL heap memory BEFORE feeding
//         the triggering and remaining rows into `SortSink` (`run_id >= 1`),
//         guaranteeing exact stability with zero 2x peak memory spike.
//   - Large-`K` / NULL-`limit` fallback path: delegates directly to internal
//     `SortState` (`telemetry = nullptr`) and applies overflow-safe `(offset,
//     limit)` slicing in `TopNSource::GetData()`.
// =============================================================================

#include "execution/operators/sort_topn_operators.hpp"
#include "execution/spill_partition_set.hpp"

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
                               row.fixed_slot.size() + row.varlen_arena.size());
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

    const int cmp =
        layout->CompareRows(lhs.row.Data(), rhs.row.Data(), order_specs);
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

    const int cmp =
        layout->CompareRows(lhs.row.Data(), rhs.row.Data(), order_specs);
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
    : tracker(MakeOperatorPool(
          ctx,
          (ctx != nullptr) ? ctx->config.work_mem_bytes : kDefaultWorkMemBytes,
          ((ctx != nullptr) ? ctx->config.work_mem_bytes
                            : kDefaultWorkMemBytes) > 0)),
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
  const bool use_heap = limit_opt.has_value() && *limit_opt > 0 &&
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

TopNState::~TopNState() noexcept {
  Cleanup();
}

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

  uint64_t peak = tracker.PeakBytes();
  uint64_t total_spilled = tracker.SpilledBytesDisk();
  uint64_t total_uncompressed = tracker.SpilledBytesRaw();
  uint32_t total_runs = tracker.SpillCount();

  if (fallback_sort != nullptr) {
    peak = std::max(peak, fallback_sort->tracker.PeakBytes());
    total_spilled += fallback_sort->tracker.SpilledBytesDisk();
    total_uncompressed += fallback_sort->tracker.SpilledBytesRaw();
    total_runs += fallback_sort->tracker.SpillCount();
  }

  const uint64_t spilled_delta = (total_spilled >= reported_spilled_bytes)
                                     ? (total_spilled - reported_spilled_bytes)
                                     : 0;
  const uint64_t uncompressed_delta =
      (total_uncompressed >= reported_spilled_uncompressed_bytes)
          ? (total_uncompressed - reported_spilled_uncompressed_bytes)
          : 0;
  const uint32_t runs_delta = (total_runs >= reported_spill_runs)
                                  ? (total_runs - reported_spill_runs)
                                  : 0;

  if (peak > 0 || spilled_delta > 0 || runs_delta > 0 ||
      uncompressed_delta > 0) {
    telemetry->RecordMemoryStats(plan_node, peak, spilled_delta, runs_delta,
                                 uncompressed_delta);
  }

  reported_spilled_bytes = total_spilled;
  reported_spilled_uncompressed_bytes = total_uncompressed;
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
                   std::vector<PhysicalOrderByItem> order_by,
                   std::vector<LogicalType> schema_types,
                   const ExecContext* exec_ctx)
    : state_(std::move(state)),
      order_by_(std::move(order_by)),
      schema_types_(std::move(schema_types)),
      exec_ctx_(exec_ctx),
      key_exec_(exec_ctx) {
  key_vecs_.reserve(order_by_.size());
  for (const PhysicalOrderByItem& ob : order_by_) {
    if (ob.expr == nullptr) {
      key_exec_valid_ = false;
      key_exec_.ClearExpressions();
      key_vecs_.clear();
      break;
    }
    key_exec_.AddExpression(*ob.expr);
    key_vecs_.emplace_back(ob.expr->return_type, kStandardVectorSize);
  }

  if (state_ == nullptr) {
    return;
  }

  state_->num_keys = order_by_.size();
  state_->num_payload = schema_types_.size();
  state_->order_specs.clear();
  state_->order_specs.reserve(order_by_.size());

  std::vector<LogicalType> combined_types;
  combined_types.reserve(order_by_.size() + schema_types_.size());
  for (const PhysicalOrderByItem& ob : order_by_) {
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
    state_->fallback_sort->tracker.AttachStageGroup(
        state_->tracker.EnsureStageGroup());
    fallback_sink_ = std::make_unique<SortSink>(state_->fallback_sort,
                                                CloneOrderByForFallback(),
                                                schema_types_, exec_ctx_);
  }
}

std::vector<PhysicalOrderByItem> TopNSink::CloneOrderByForFallback() const {
  std::vector<PhysicalOrderByItem> cloned;
  cloned.reserve(order_by_.size());
  for (const PhysicalOrderByItem& ob : order_by_) {
    cloned.push_back(PhysicalOrderByItem{ob.expr ? ob.expr->Clone() : nullptr,
                                         ob.is_desc, ob.nulls_first});
  }
  return cloned;
}

Status TopNSink::FlushHeapToSortRun(SortState* dst_sort, TopNState* src_topn) {
  if (dst_sort == nullptr || src_topn == nullptr || src_topn->heap.empty()) {
    return Status::Ok();
  }

  // Filter out any slots already moved into a parent heap during mid-combine
  // spill transitions so we never dereference a null `HeapEntry`.
  std::vector<size_t> live_heap;
  live_heap.reserve(src_topn->heap.size());
  for (size_t idx : src_topn->heap) {
    if (idx < src_topn->slots.size() && src_topn->slots[idx] != nullptr) {
      live_heap.push_back(idx);
    }
  }
  if (live_heap.empty()) {
    return Status::Ok();
  }

  const TopNAscendingLess asc_comp{&src_topn->layout, src_topn->order_specs,
                                   &src_topn->slots};
  std::sort(live_heap.begin(), live_heap.end(), asc_comp);

  SpillStream& sf = dst_sort->ActiveSpillFile();
  const uint64_t start_offset = sf.CurrentWriteOffset();
  const uint64_t start_uncompressed = sf.TotalUncompressedBytes();
  std::string rec_buf;
  rec_buf.reserve(src_topn->layout.row_width() + 64);

  for (size_t i = 0; i < live_heap.size(); ++i) {
    if ((i % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    const size_t slot_idx = live_heap[i];
    if (Status st = src_topn->layout.SerializeRow(
            src_topn->slots[slot_idx]->row.Data(), &rec_buf);
        !st.ok()) {
      return st;
    }
    if (Status st = sf.AppendRecord(rec_buf); !st.ok()) {
      return st;
    }
  }

  if (Status st = sf.Flush(); !st.ok()) {
    return st;
  }

  const uint64_t end_offset = sf.CurrentWriteOffset();
  const uint64_t end_uncompressed = sf.TotalUncompressedBytes();
  dst_sort->runs.push_back(SortState::SortRun{
      .file_idx = 0,
      .start_offset = start_offset,
      .end_offset = end_offset,
      .row_count = static_cast<uint64_t>(live_heap.size()),
      .run_id = dst_sort->next_run_id++,
  });
  dst_sort->tracker.RecordSpill(end_uncompressed - start_uncompressed,
                                end_offset - start_offset, /*runs=*/1);
  return Status::Ok();
}

Result<SinkResult> TopNSink::TransitionToSpillFallback(const DataChunk& chunk,
                                                       size_t trigger_row) {
  // Drop all shallow shared references held by `TopNSink` into `chunk` BEFORE
  // handing off to `fallback_sink_` so upstream buffers are never pinned.
  combined_cols_.clear();
  for (Vector& kv : key_vecs_) {
    kv.ReleaseSharedRef();
  }

  // 1. Construct internal `SortState` (`telemetry = nullptr`) + `SortSink`
  //    (zero resident memory allocated yet), sharing the TopN stage group.
  state_->fallback_sort =
      std::make_shared<SortState>(exec_ctx_, /*tel=*/nullptr, /*node=*/nullptr);
  state_->fallback_sort->tracker.AttachStageGroup(
      state_->tracker.EnsureStageGroup());
  fallback_sink_ = std::make_unique<SortSink>(state_->fallback_sort,
                                              CloneOrderByForFallback(),
                                              schema_types_, exec_ctx_);

  // 2. Sort the currently buffered heap entries ascending by `(key, seq)` and
  //    flush them directly into `fallback_sort->ActiveSpillFile()` as
  //    `SortRun 0` (`run_id = 0`, `next_run_id = 1`).
  if (Status st = FlushHeapToSortRun(state_->fallback_sort.get(), state_.get());
      !st.ok()) {
    return st;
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

  // RAII guard ensures reusable `key_vecs_` and `combined_cols_` release any
  // shallow shared references into `chunk` on every exit path.
  struct TopNKeyRefGuard {
    std::vector<Vector>* keys;
    std::vector<Vector>* combined;
    ~TopNKeyRefGuard() noexcept {
      combined->clear();
      for (Vector& kv : *keys) {
        kv.ReleaseSharedRef();
      }
    }
  } ref_guard{&key_vecs_, &combined_cols_};

  // Evaluate all `ORDER BY` key expressions once across the incoming batch.
  if (!key_exec_valid_ || key_exec_.expression_count() != order_by_.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "TopNSink::Consume encountered null order_by expr");
  }

  combined_cols_.clear();
  combined_cols_.reserve(order_by_.size() + col_count);
  for (size_t i = 0; i < order_by_.size(); ++i) {
    if (Status st = key_exec_.EvaluateExpression(i, chunk, &key_vecs_[i]);
        !st.ok()) {
      return st;
    }
    combined_cols_.push_back(key_vecs_[i]);
  }

  // Append zero-copy shared payload `Vector` handles right behind keys.
  for (size_t c = 0; c < col_count; ++c) {
    combined_cols_.push_back(chunk.data(c));
  }

  const std::span<const Vector> all_vecs(combined_cols_);
  const std::span<const Vector> key_vecs(combined_cols_.data(),
                                         state_->num_keys);
  const std::span<const SortOrderSpec> specs(state_->order_specs);
  const TopNMaxHeapLess heap_comp{&state_->layout, specs, &state_->slots};

  const bool can_spill = (exec_ctx_ != nullptr &&
                          !exec_ctx_->config.effective_spill_dir().empty());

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
    const TopNAscendingLess asc_comp{&state_->layout, state_->order_specs,
                                     &state_->slots};
    std::sort(state_->heap.begin(), state_->heap.end(), asc_comp);
  }

  state_->sorted_cursor = std::min<size_t>(
      state_->heap.size(), static_cast<size_t>(state_->offset_val));
  state_->sorted_end = state_->heap.size();

  state_->finalized = true;
  state_->ReportTelemetry();
  return Status::Ok();
}

std::unique_ptr<PhysicalSink> TopNSink::CreateWorkerSink() const {
  auto local_state = std::make_shared<TopNState>(
      state_->limit_opt,
      (state_->offset_val > 0) ? std::optional<int64_t>(state_->offset_val)
                               : std::nullopt,
      exec_ctx_, /*tel=*/nullptr, /*node=*/nullptr);
  if (state_ != nullptr) {
    local_state->tracker.AttachStageGroup(state_->tracker.EnsureStageGroup());
  }
  return std::make_unique<TopNSink>(std::move(local_state),
                                    CloneOrderByForFallback(), schema_types_,
                                    exec_ctx_);
}

Status TopNSink::CombineTypedWorkers(std::span<TopNSink*> worker_sinks) {
  if (state_ == nullptr || state_->mode == TopNState::Mode::ZERO_LIMIT) {
    return Status::Ok();
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      for (TopNSink* w : worker_sinks) {
        if (w->state_) {
          w->state_->Cleanup();
        }
      }
      state_->Cleanup();
      return st;
    }
  }

  bool any_fallback = (state_->mode == TopNState::Mode::FALLBACK_SORT);
  for (TopNSink* w : worker_sinks) {
    if (w->state_ != nullptr) {
      if (w->state_->mode == TopNState::Mode::FALLBACK_SORT) {
        any_fallback = true;
      }
      if (state_->telemetry != nullptr && state_->plan_node != nullptr) {
        uint64_t worker_peak = w->state_->tracker.PeakBytes();
        if (w->state_->fallback_sort != nullptr) {
          worker_peak = std::max(worker_peak,
                                 w->state_->fallback_sort->tracker.PeakBytes());
        }
        if (worker_peak > 0) {
          state_->telemetry->RecordMemoryStats(state_->plan_node, worker_peak,
                                               0, 0);
        }
      }
    }
  }

  auto ensure_fallback_ready = [&]() -> Status {
    if (state_->mode == TopNState::Mode::FALLBACK_SORT) {
      return Status::Ok();
    }
    state_->fallback_sort = std::make_shared<SortState>(
        exec_ctx_, /*tel=*/nullptr, /*node=*/nullptr);
    state_->fallback_sort->tracker.AttachStageGroup(
        state_->tracker.EnsureStageGroup());
    fallback_sink_ = std::make_unique<SortSink>(state_->fallback_sort,
                                                CloneOrderByForFallback(),
                                                schema_types_, exec_ctx_);
    if (!state_->heap.empty()) {
      if (Status st =
              FlushHeapToSortRun(state_->fallback_sort.get(), state_.get());
          !st.ok()) {
        return st;
      }
    }
    state_->ReleaseHeapMemory();
    state_->mode = TopNState::Mode::FALLBACK_SORT;
    return Status::Ok();
  };

  auto merge_worker_into_fallback = [&](TopNSink* w) -> Status {
    if (w == nullptr || w->state_ == nullptr) {
      return Status::Ok();
    }
    if (Status st = ensure_fallback_ready(); !st.ok()) {
      return st;
    }

    if (w->state_->mode == TopNState::Mode::HEAP) {
      if (!w->state_->heap.empty()) {
        if (Status st = FlushHeapToSortRun(state_->fallback_sort.get(),
                                           w->state_.get());
            !st.ok()) {
          return st;
        }
      }
      w->state_->Cleanup();
      return Status::Ok();
    }

    // Worker ran in `FALLBACK_SORT`: delegate directly to `SortSink::Combine`!
    std::vector<std::unique_ptr<PhysicalSink>> single_sort;
    single_sort.push_back(std::move(w->fallback_sink_));
    Status st = fallback_sink_->CombineWorkerSinks(&single_sort);
    w->state_->Cleanup();
    return st;
  };

  if (any_fallback) {
    for (TopNSink* w : worker_sinks) {
      if (Status st = merge_worker_into_fallback(w); !st.ok()) {
        for (TopNSink* rw : worker_sinks) {
          if (rw->state_) {
            rw->state_->Cleanup();
          }
        }
        state_->Cleanup();
        return st;
      }
    }
    return Status::Ok();
  }

  // All workers stayed in `Mode::HEAP`: merge each worker's <= K entries into
  // global bounded heap (falling back to `FALLBACK_SORT` cleanly if global
  // `work_mem` is exceeded on wide rows).
  const TopNMaxHeapLess heap_comp{&state_->layout, state_->order_specs,
                                  &state_->slots};
  const bool can_spill = (exec_ctx_ != nullptr &&
                          !exec_ctx_->config.effective_spill_dir().empty());

  for (TopNSink* w : worker_sinks) {
    if (w->state_ == nullptr) {
      continue;
    }
    if (state_->mode == TopNState::Mode::FALLBACK_SORT) {
      if (Status st = merge_worker_into_fallback(w); !st.ok()) {
        state_->Cleanup();
        return st;
      }
      continue;
    }

    // Sort worker's bounded heap ascending by `(key, seq)` before merging so
    // ties within a worker preserve exact original arrival order AND we can
    // early-break as soon as `cmp >= 0` against the full global heap.
    if (!w->state_->heap.empty()) {
      const TopNAscendingLess w_asc{&w->state_->layout, w->state_->order_specs,
                                    &w->state_->slots};
      std::sort(w->state_->heap.begin(), w->state_->heap.end(), w_asc);
    }

    for (size_t i = 0; i < w->state_->heap.size(); ++i) {
      const size_t w_slot = w->state_->heap[i];
      auto& src_entry = w->state_->slots[w_slot];
      if (!src_entry) {
        continue;
      }

      const uint64_t need_bytes = src_entry->tracked_bytes;
      const uint64_t stage_wm = state_->tracker.StageWorkMemBytes();
      if (state_->slots.size() < state_->heap_capacity) {
        // `need_bytes` is already reserved in `w->state_->tracker` and is
        // transferred zero-sum via `TransferTo`, so compare coordinator
        // heap bytes against `stage_wm` without double-counting in
        // `WouldExceedLimit` or dividing by `W`.
        if (can_spill && stage_wm > 0 &&
            (state_->tracker.UsedBytes() > stage_wm ||
             need_bytes > (stage_wm - state_->tracker.UsedBytes()))) {
          if (Status st = ensure_fallback_ready(); !st.ok()) {
            w->state_->Cleanup();
            state_->Cleanup();
            return st;
          }
          // Remaining entries of `w` (including `i`..end) flush via fallback!
          if (Status st = FlushHeapToSortRun(state_->fallback_sort.get(),
                                             w->state_.get());
              !st.ok()) {
            w->state_->Cleanup();
            state_->Cleanup();
            return st;
          }
          break;
        }
        // Zero-spike ownership transfer from worker to coordinator within the
        // shared `SpillableStageGroup`.
        w->state_->tracker.TransferTo(state_->tracker, need_bytes);
        src_entry->seq = state_->next_seq++;
        const size_t dst_slot = state_->slots.size();
        state_->slots.push_back(std::move(src_entry));
        state_->heap.push_back(dst_slot);
        std::push_heap(state_->heap.begin(), state_->heap.end(), heap_comp);
        continue;
      }

      const size_t worst_slot = state_->heap.front();
      const int cmp = state_->layout.CompareRows(
          src_entry->row.Data(), state_->slots[worst_slot]->row.Data(),
          state_->order_specs);
      if (cmp >= 0) {
        break;
      }

      const uint64_t old_bytes = state_->slots[worst_slot]->tracked_bytes;
      // Release evicted coordinator slot bytes FIRST (safe against 0-dip while
      // `w->state_->tracker` still holds `need_bytes > 0` in the shared stage
      // group), then transfer `need_bytes` zero-spike from worker to coordinator.
      if (need_bytes > old_bytes) {
        const uint64_t delta = need_bytes - old_bytes;
        if (can_spill && stage_wm > 0 &&
            (state_->tracker.UsedBytes() > stage_wm ||
             delta > (stage_wm - state_->tracker.UsedBytes()))) {
          if (Status st = ensure_fallback_ready(); !st.ok()) {
            w->state_->Cleanup();
            state_->Cleanup();
            return st;
          }
          if (Status st = FlushHeapToSortRun(state_->fallback_sort.get(),
                                             w->state_.get());
              !st.ok()) {
            w->state_->Cleanup();
            state_->Cleanup();
            return st;
          }
          break;
        }
      }
      state_->tracker.Release(old_bytes);
      w->state_->tracker.TransferTo(state_->tracker, need_bytes);
      src_entry->seq = state_->next_seq++;
      std::pop_heap(state_->heap.begin(), state_->heap.end(), heap_comp);
      state_->slots[worst_slot] = std::move(src_entry);
      std::push_heap(state_->heap.begin(), state_->heap.end(), heap_comp);
    }

    w->state_->Cleanup();
  }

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
      state_->layout.WriteCompactRowToChunk(state_->slots[slot_idx]->row.Data(),
                                            num_keys, num_payload, chunk, i);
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
