// =============================================================================
// execution/operators/sort.cpp — External K-Way Merge Sort Breaker
// =============================================================================
//
// Implements `SortState`, `SortSink`, and `SortSource`:
//   - Packs `[sort_keys..., payload_cols...]` into a single compact block-
//     allocated `TupleDataCollection` tracked by `MemoryTracker`.
//   - Fast in-memory & run-flush path: encodes 16-byte PG-exact normalized
//     sort prefixes (`RowLayout::EncodeSortPrefix16`) and sorts `SortKeyEntry`
//     via stable MSD 8-bit Radix Sort (`SortTupleIdsRadix`) with exact tie-
//     breaking fallback, then gathers payload columns column-major into output
//     `DataChunk`s with zero `Value` boxing.
//   - External spill path: whenever resident memory exceeds `work_mem` (or
//     `MemoryManager::max_query_memory_bytes`), sorts and flushes an immutable
//     run into a single `SequentialSpillFile` (1 OS fd across arbitrary run
//     counts). When more than `kMaxMergeFanIn` (`32`) runs accumulate,
//     `Finalize()` compacts ALL runs in contiguous groups of up to 32 into a
//     replacement file before opening the final streaming K-way min-heap.
//   - Exact stability preservation: min-heap ties break by `(run_id,
//     seq_in_run)` ascending, matching `std::stable_sort` across arbitrary
//     multi-pass external merges.
//   - Deterministic teardown: `SortSource::Close()` and `~SortState()` destroy
//     all merge cursors, unlink `.spill` files, release `MemoryTracker` bytes,
//     and flush delta-only telemetry on completion, early `LIMIT`, cancellation,
//     or error.
// =============================================================================

#include "execution/operators/sort_topn_operators.hpp"
#include "execution/spill_partition_set.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = 4096;

// Min-heap comparator over indices into `cursors` for `std::push_heap` /
// `std::pop_heap` (which build a max-heap, so returning `true` when `lhs > rhs`
// places the smallest tuple at `heap.front()`).
struct MergeHeapGreater {
  const RowLayout* layout = nullptr;
  std::span<const SortOrderSpec> order_specs;
  const std::vector<std::unique_ptr<SortState::MergeCursor>>* cursors = nullptr;

  [[nodiscard]] bool operator()(size_t lhs_idx, size_t rhs_idx) const {
    const SortState::MergeCursor& lhs = *(*cursors)[lhs_idx];
    const SortState::MergeCursor& rhs = *(*cursors)[rhs_idx];

    const int cmp = layout->CompareRows(lhs.current.Data(), rhs.current.Data(),
                                        order_specs);
    if (cmp != 0) {
      return cmp > 0;
    }

    // Tie-break equal keys by ascending `(run_id, seq_in_run)` so external
    // merges preserve arrival-order stability identically to `std::stable_sort`.
    if (lhs.run_id != rhs.run_id) {
      return lhs.run_id > rhs.run_id;
    }
    return lhs.seq_in_run > rhs.seq_in_run;
  }
};

// Opens a bounded `SequentialSpillFile::Reader` for `run` and preloads its
// first record into `cursor->current`. Returns `false` if the run is empty.
[[nodiscard]] Result<bool> InitMergeCursor(
    SequentialSpillFile* spill_file, const SortState::SortRun& run,
    const RowLayout& layout, SortState::MergeCursor* cursor) {
  cursor->run_id = run.run_id;
  cursor->seq_in_run = 0;
  cursor->reader =
      spill_file->NewRangeReader(run.start_offset, run.end_offset);

  if (!cursor->reader.status().ok()) {
    return cursor->reader.status();
  }
  if (!cursor->reader.Valid()) {
    return false;
  }

  if (Status st =
          layout.DeserializeRowToBuffer(cursor->reader.Payload(),
                                        &cursor->current);
      !st.ok()) {
    return st;
  }

  return true;
}

// =============================================================================
// Stable MSD 8-Bit Radix Sort Over 16-Byte Normalized Prefixes
// =============================================================================

constexpr size_t kRadixSmallNDirectSortCutoff = 64;
constexpr size_t kRadixSmallBucketCutoff = 32;

// RAII memory-accounting guard for transient radix sort buffers so
// `MemoryTracker` peak memory accurately records `2 * N * sizeof(SortKeyEntry)`
// and releases exact bytes on every exit path.
struct TrackerBytesGuard {
  MemoryTracker* tracker = nullptr;
  uint64_t bytes = 0;

  TrackerBytesGuard(MemoryTracker* t, uint64_t b) noexcept
      : tracker(t), bytes(b) {
    if (tracker != nullptr && bytes > 0) {
      tracker->Reserve(bytes);
    }
  }

  ~TrackerBytesGuard() noexcept {
    if (tracker != nullptr && bytes > 0) {
      tracker->Release(bytes);
    }
  }

  TrackerBytesGuard(const TrackerBytesGuard&) = delete;
  TrackerBytesGuard& operator=(const TrackerBytesGuard&) = delete;
};

// Recursively sorts `entries[begin .. end)` stably using 8-bit MSD radix passes
// over normalized prefix bytes `[byte_idx .. active_bytes)` (max recursion
// depth <= 16).
void MsdRadixSort(SortKeyEntry* entries, SortKeyEntry* scratch, size_t begin,
                  size_t end, size_t byte_idx, size_t active_bytes,
                  bool prefix_exact, const TupleDataCollection& tuples,
                  const RowLayout& layout,
                  std::span<const SortOrderSpec> specs) {
  if (end - begin <= 1) {
    return;
  }

  // Fast skip over constant prefix bytes (e.g., identical NULL tags, common
  // high-order integer/timestamp bytes, or shared string prefixes).
  while (byte_idx < active_bytes) {
    const uint8_t first = entries[begin].prefix[byte_idx];
    bool all_same = true;
    for (size_t i = begin + 1; i < end; ++i) {
      if (entries[i].prefix[byte_idx] != first) {
        all_same = false;
        break;
      }
    }
    if (!all_same) {
      break;
    }
    ++byte_idx;
  }

  // Leaf check strictly BEFORE the small-bucket cutoff: guarantees that every
  // entry in `[begin, end)` shares an identical `prefix[0 .. active_bytes)`
  // and that the insertion-sort path below always passes `rem_bytes >= 1` to
  // `std::memcmp`.
  if (byte_idx == active_bytes) {
    if (prefix_exact) {
      // Stable MSD scatter preserves the initial strictly ascending `row_id`
      // order (`0 .. n - 1`), so equal exact keys are already in final order!
      return;
    }

    // Partial prefix tie-breaking: `entries[begin .. end)` already carries
    // ascending arrival order, so `std::stable_sort` preserves exact PG
    // stability with zero extra work for non-colliding buckets.
    std::stable_sort(entries + begin, entries + end,
                     [&](const SortKeyEntry& a, const SortKeyEntry& b) {
                       return layout.CompareRows(tuples.RowPtr(a.row_id),
                                                 tuples.RowPtr(b.row_id),
                                                 specs) < 0;
                     });
    return;
  }

  // Small-bucket cutoff (`<= 32` entries): stable insertion sort comparing the
  // remaining normalized prefix bytes first, only touching `RowPtr` when
  // `!prefix_exact` and normalized prefixes tie.
  const size_t len = end - begin;
  if (len <= kRadixSmallBucketCutoff) {
    const size_t rem_bytes = active_bytes - byte_idx;
    auto entry_less = [&](const SortKeyEntry& a,
                          const SortKeyEntry& b) -> bool {
      const int pcmp =
          std::memcmp(a.prefix + byte_idx, b.prefix + byte_idx, rem_bytes);
      if (pcmp != 0) {
        return pcmp < 0;
      }
      if (prefix_exact) {
        return a.row_id < b.row_id;
      }
      const int rcmp =
          layout.CompareRows(tuples.RowPtr(a.row_id), tuples.RowPtr(b.row_id),
                             specs);
      if (rcmp != 0) {
        return rcmp < 0;
      }
      return a.row_id < b.row_id;
    };

    for (size_t i = begin + 1; i < end; ++i) {
      const SortKeyEntry key = entries[i];
      size_t j = i;
      while (j > begin && entry_less(key, entries[j - 1])) {
        entries[j] = entries[j - 1];
        --j;
      }
      entries[j] = key;
    }
    return;
  }

  // MSD 256-bin counting scatter using overflow-safe `size_t` histograms.
  size_t counts[256] = {};
  for (size_t i = begin; i < end; ++i) {
    ++counts[entries[i].prefix[byte_idx]];
  }

  size_t offsets[256];
  size_t sum = 0;
  for (size_t b = 0; b < 256; ++b) {
    offsets[b] = sum;
    sum += counts[b];
  }

  for (size_t i = begin; i < end; ++i) {
    const uint8_t bucket = entries[i].prefix[byte_idx];
    scratch[offsets[bucket]++] = entries[i];
  }

  std::memcpy(entries + begin, scratch, len * sizeof(SortKeyEntry));

  size_t cur = begin;
  for (size_t b = 0; b < 256; ++b) {
    const size_t cnt = counts[b];
    if (cnt > 1) {
      MsdRadixSort(entries, scratch, cur, cur + cnt, byte_idx + 1, active_bytes,
                   prefix_exact, tuples, layout, specs);
    }
    cur += cnt;
  }
}

// Computes the exact stable sorted permutation `out_perm` over `tuples` using
// 16-byte normalized sort prefixes and MSD 8-bit Radix Sort (falling back to
// direct `std::stable_sort` for tiny runs `<= 64` or 0-byte plans).
void SortTupleIdsRadix(const TupleDataCollection& tuples,
                       const RowLayout& layout,
                       std::span<const SortOrderSpec> specs,
                       MemoryTracker* tracker,
                       std::vector<uint64_t>* out_perm) {
  const size_t n = static_cast<size_t>(tuples.RowCount());
  out_perm->resize(n);
  std::iota(out_perm->begin(), out_perm->end(), uint64_t{0});

  const SortPrefixPlan plan = layout.BuildSortPrefixPlan(specs);

  // O(N) short-circuit for trivial sorts (`<= 1` row, empty ORDER BY, or
  // all-equal `ORDER BY NULL` plans where `active_bytes == 0 && prefix_exact`).
  if (n <= 1 || specs.empty() ||
      (plan.active_bytes == 0 && plan.prefix_exact)) {
    return;
  }

  if (n <= kRadixSmallNDirectSortCutoff || plan.active_bytes == 0) {
    std::stable_sort(out_perm->begin(), out_perm->end(),
                     [&](uint64_t lhs, uint64_t rhs) {
                       return layout.CompareRows(tuples.RowPtr(lhs),
                                                 tuples.RowPtr(rhs), specs) < 0;
                     });
    return;
  }

  const uint64_t radix_bytes =
      static_cast<uint64_t>(2ULL * n * sizeof(SortKeyEntry));
  TrackerBytesGuard mem_guard(tracker, radix_bytes);

  std::vector<SortKeyEntry> entries(n);
  std::vector<SortKeyEntry> scratch(n);

  // Sequential single-pass prefix encoding across contiguous 64 KiB DataBlocks.
  for (size_t i = 0; i < n; ++i) {
    layout.EncodeSortPrefix16(tuples.RowPtr(static_cast<uint64_t>(i)), specs,
                              plan, entries[i].prefix);
    entries[i].row_id = static_cast<uint64_t>(i);
  }

  MsdRadixSort(entries.data(), scratch.data(), /*begin=*/0, /*end=*/n,
               /*byte_idx=*/0, plan.active_bytes, plan.prefix_exact, tuples,
               layout, specs);

  for (size_t i = 0; i < n; ++i) {
    (*out_perm)[i] = entries[i].row_id;
  }
}

}  // namespace

// =============================================================================
// SortState
// =============================================================================

SortState::SortState(const ExecContext* ctx,
                     detail::PipelineTelemetryTable* tel,
                     const PhysicalPlanNode* node)
    : tracker((ctx != nullptr) ? ctx->memory_manager : nullptr,
              (ctx != nullptr) ? ctx->work_mem_bytes : kDefaultWorkMemBytes),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      spill_dir((ctx != nullptr) ? ctx->spill_dir : std::string{}) {}

SortState::~SortState() noexcept { Cleanup(); }

void SortState::ReportTelemetry() noexcept {
  ReportSpillTelemetry(telemetry, plan_node, tracker, &reported_spilled_bytes,
                       &reported_spill_runs,
                       &reported_spilled_uncompressed_bytes);
}

SequentialSpillFile& SortState::ActiveSpillFile() {
  if (spill_files.empty()) {
    spill_files.emplace_back(spill_dir, "sort_runs",
                             SpillCompressionEnabled(exec_ctx));
  }
  return spill_files[0];
}

void SortState::Cleanup() noexcept {
  // Always destroy merge cursors holding raw fd references strictly BEFORE
  // closing and unlinking `spill_files`.
  merge_heap.clear();
  merge_cursors.clear();
  for (SequentialSpillFile& sf : spill_files) {
    sf.Reset();
  }
  spill_files.clear();
  runs.clear();
  std::vector<uint64_t>().swap(sorted_perm);

  if (in_mem_tuples != nullptr) {
    in_mem_tuples->Reset();
  }

  ReportTelemetry();
  closed = true;
}

// =============================================================================
// SortSink
// =============================================================================

SortSink::SortSink(std::shared_ptr<SortState> state,
                   std::vector<BoundOrderByItem> order_by,
                   std::vector<LogicalType> schema_types,
                   const ExecContext* exec_ctx)
    : state_(std::move(state)),
      order_by_(std::move(order_by)),
      schema_types_(std::move(schema_types)),
      exec_ctx_(exec_ctx),
      key_exec_(exec_ctx) {
  key_vecs_.reserve(order_by_.size());
  for (const BoundOrderByItem& ob : order_by_) {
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

  // Build unified compact row layout `[sort_key_0 .. k-1, payload_0 .. m-1]`
  // so sort comparisons read contiguous leading slots and payload emission
  // projects `[num_keys .. num_keys + num_payload)` directly into output chunks.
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
  state_->in_mem_tuples =
      std::make_unique<TupleDataCollection>(state_->layout, &state_->tracker);
}

Status SortSink::FlushInMemoryRun() {
  if (state_->in_mem_tuples == nullptr ||
      state_->in_mem_tuples->RowCount() == 0) {
    return Status::Ok();
  }

  const uint64_t n = state_->in_mem_tuples->RowCount();
  std::vector<uint64_t> perm;

  const TupleDataCollection& tuples = *state_->in_mem_tuples;
  const RowLayout& layout = state_->layout;
  const std::span<const SortOrderSpec> specs(state_->order_specs);

  SortTupleIdsRadix(tuples, layout, specs, &state_->tracker, &perm);

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  SequentialSpillFile& sf = state_->ActiveSpillFile();
  const uint64_t start_offset = sf.CurrentWriteOffset();
  const uint64_t start_uncompressed = sf.TotalUncompressedBytes();
  std::string rec_buf;
  rec_buf.reserve(layout.row_width() + 64);

  for (size_t i = 0; i < perm.size(); ++i) {
    if ((i % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    if (Status st = layout.SerializeRow(tuples.RowPtr(perm[i]), &rec_buf);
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
  state_->runs.push_back(SortState::SortRun{
      .file_idx = 0,
      .start_offset = start_offset,
      .end_offset = end_offset,
      .row_count = n,
      .run_id = state_->next_run_id++,
  });
  state_->tracker.RecordSpill(end_offset - start_offset, 1,
                              end_uncompressed - start_uncompressed);

  // Release all in-memory data and heap blocks immediately after flushing.
  state_->in_mem_tuples->Reset();
  return Status::Ok();
}

Status SortSink::CompactRunsIfNeeded() {
  const RowLayout& layout = state_->layout;
  const std::span<const SortOrderSpec> specs(state_->order_specs);

  while (state_->runs.size() > SortState::kMaxMergeFanIn) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    // Compact ALL existing runs in contiguous groups of at most
    // `kMaxMergeFanIn` (`32`) into a single fresh replacement file. Once every
    // group finishes and all local readers destruct, swapping `spill_file`
    // immediately closes and unlinks the superseded temp file.
    SequentialSpillFile replacement(state_->spill_dir, "sort_compact",
                                    SpillCompressionEnabled(exec_ctx_));
    std::vector<SortState::SortRun> next_runs;
    next_runs.reserve((state_->runs.size() + SortState::kMaxMergeFanIn - 1) /
                      SortState::kMaxMergeFanIn);
    uint32_t next_id = 0;

    for (size_t group_start = 0; group_start < state_->runs.size();
         group_start += SortState::kMaxMergeFanIn) {
      const size_t group_end =
          std::min(group_start + SortState::kMaxMergeFanIn,
                   state_->runs.size());

      std::vector<std::unique_ptr<SortState::MergeCursor>> group_cursors;
      group_cursors.reserve(group_end - group_start);
      std::vector<size_t> heap;
      heap.reserve(group_end - group_start);

      const MergeHeapGreater comp{&layout, specs, &group_cursors};

      for (size_t i = group_start; i < group_end; ++i) {
        auto cursor = std::make_unique<SortState::MergeCursor>();
        const SortState::SortRun& run = state_->runs[i];
        auto init_res = InitMergeCursor(&state_->spill_files[run.file_idx], run,
                                        layout, cursor.get());
        if (!init_res.ok()) {
          return init_res.status();
        }
        if (init_res.value()) {
          const size_t slot = group_cursors.size();
          group_cursors.push_back(std::move(cursor));
          heap.push_back(slot);
          std::push_heap(heap.begin(), heap.end(), comp);
        }
      }

      const uint64_t start_offset = replacement.CurrentWriteOffset();
      const uint64_t start_uncompressed = replacement.TotalUncompressedBytes();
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

        SortState::MergeCursor& cur = *group_cursors[slot];
        if (Status st = replacement.AppendRecord(cur.reader.Payload());
            !st.ok()) {
          return st;
        }
        ++merged_rows;

        cur.reader.Next();
        if (!cur.reader.status().ok()) {
          return cur.reader.status();
        }
        if (cur.reader.Valid()) {
          if (Status st = layout.DeserializeRowToBuffer(cur.reader.Payload(),
                                                        &cur.current);
              !st.ok()) {
            return st;
          }
          ++cur.seq_in_run;
          heap.push_back(slot);
          std::push_heap(heap.begin(), heap.end(), comp);
        }
      }

      if (Status st = replacement.Flush(); !st.ok()) {
        return st;
      }

      const uint64_t end_offset = replacement.CurrentWriteOffset();
      const uint64_t end_uncompressed = replacement.TotalUncompressedBytes();
      next_runs.push_back(SortState::SortRun{
          .file_idx = 0,
          .start_offset = start_offset,
          .end_offset = end_offset,
          .row_count = merged_rows,
          .run_id = next_id++,
      });
      state_->tracker.RecordSpill(end_offset - start_offset, 1,
                                  end_uncompressed - start_uncompressed);
    }

    // All `group_cursors` have exited scope cleanly; safe to replace & unlink
    // all superseded spill files.
    for (SequentialSpillFile& sf : state_->spill_files) {
      sf.Reset();
    }
    state_->spill_files.clear();
    state_->spill_files.push_back(std::move(replacement));
    state_->runs = std::move(next_runs);
    state_->next_run_id = next_id;
  }

  return Status::Ok();
}

Result<SinkResult> SortSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SortSink::Consume called with null state");
  }

  const size_t col_count = chunk.column_count();
  if (col_count != schema_types_.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SortSink::Consume: chunk column count mismatch");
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
  // shallow shared references into `chunk` on every exit path so upstream
  // `source_chunk.Reset()` reuses its buffers without CoW detachment.
  struct SortKeyRefGuard {
    std::vector<Vector>* keys;
    std::vector<Vector>* combined;
    ~SortKeyRefGuard() noexcept {
      combined->clear();
      for (Vector& kv : *keys) {
        kv.ReleaseSharedRef();
      }
    }
  } ref_guard{&key_vecs_, &combined_cols_};

  // Evaluate every `ORDER BY` key expression across the incoming batch once.
  if (!key_exec_valid_ || key_exec_.expression_count() != order_by_.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SortSink::Consume encountered null order_by expr");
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

  // Append zero-copy shared `Vector` handles for payload columns behind keys.
  for (size_t c = 0; c < col_count; ++c) {
    combined_cols_.push_back(chunk.data(c));
  }

  // Check `ShouldSpill()` per row so wide-row chunks spill promptly without
  // buffering an entire 1024-row batch above `work_mem`.
  for (size_t r = 0; r < row_count; ++r) {
    (void)state_->in_mem_tuples->AppendRowFromVectors(combined_cols_, r);

    if (!state_->spill_dir.empty() && state_->tracker.ShouldSpill() &&
        state_->in_mem_tuples->RowCount() > 0) {
      if (Status st = FlushInMemoryRun(); !st.ok()) {
        return st;
      }
    }
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status SortSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SortSink::Finalize called with null state");
  }

  if (state_->finalized) {
    return Status::Ok();
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  const RowLayout& layout = state_->layout;
  const std::span<const SortOrderSpec> specs(state_->order_specs);

  // Fast path: all rows fit within `work_mem` with zero disk spills.
  if (state_->runs.empty()) {
    const uint64_t n =
        (state_->in_mem_tuples != nullptr) ? state_->in_mem_tuples->RowCount()
                                           : 0;
    if (n > 0) {
      SortTupleIdsRadix(*state_->in_mem_tuples, layout, specs, &state_->tracker,
                        &state_->sorted_perm);
    } else {
      state_->sorted_perm.clear();
    }

    state_->total_rows = n;
    state_->ReportTelemetry();
    state_->finalized = true;
    return Status::Ok();
  }

  // External merge path: flush any remaining in-memory tail rows so all data
  // resides in sorted runs, compact down to <= `kMaxMergeFanIn` runs, and open
  // the streaming K-way min-heap consumed by `SortSource::GetData`.
  if (state_->in_mem_tuples != nullptr &&
      state_->in_mem_tuples->RowCount() > 0) {
    if (Status st = FlushInMemoryRun(); !st.ok()) {
      return st;
    }
  }

  if (Status st = CompactRunsIfNeeded(); !st.ok()) {
    return st;
  }

  state_->merge_cursors.clear();
  state_->merge_cursors.reserve(state_->runs.size());
  state_->merge_heap.clear();
  state_->merge_heap.reserve(state_->runs.size());

  const MergeHeapGreater comp{&layout, specs, &state_->merge_cursors};
  for (const SortState::SortRun& run : state_->runs) {
    auto cursor = std::make_unique<SortState::MergeCursor>();
    auto init_res = InitMergeCursor(&state_->spill_files[run.file_idx], run,
                                    layout, cursor.get());
    if (!init_res.ok()) {
      return init_res.status();
    }
    if (init_res.value()) {
      const size_t slot = state_->merge_cursors.size();
      state_->merge_cursors.push_back(std::move(cursor));
      state_->merge_heap.push_back(slot);
      std::push_heap(state_->merge_heap.begin(), state_->merge_heap.end(),
                     comp);
    }
  }

  uint64_t spilled_total = 0;
  for (const SortState::SortRun& run : state_->runs) {
    spilled_total += run.row_count;
  }
  state_->total_rows = spilled_total;
  state_->ReportTelemetry();
  state_->finalized = true;
  return Status::Ok();
}

std::unique_ptr<PhysicalSink> SortSink::CreateWorkerSink() const {
  auto local_state = std::make_shared<SortState>(exec_ctx_, /*tel=*/nullptr,
                                                 /*node=*/nullptr);
  std::vector<BoundOrderByItem> cloned_ob;
  cloned_ob.reserve(order_by_.size());
  for (const BoundOrderByItem& ob : order_by_) {
    cloned_ob.push_back(BoundOrderByItem{
        ob.expr ? ob.expr->Clone() : nullptr, ob.is_desc, ob.nulls_first});
  }
  return std::make_unique<SortSink>(std::move(local_state),
                                    std::move(cloned_ob), schema_types_,
                                    exec_ctx_);
}

Status SortSink::CombineWorkerSinks(
    std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks) {
  if (state_ == nullptr || worker_sinks == nullptr) {
    return Status::Ok();
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      for (auto& s : *worker_sinks) {
        if (auto* w = dynamic_cast<SortSink*>(s.get())) {
          if (w->state_) {
            w->state_->Cleanup();
          }
        }
      }
      state_->Cleanup();
      return st;
    }
  }

  bool any_spilled = !state_->runs.empty();
  for (auto& s : *worker_sinks) {
    if (auto* w = dynamic_cast<SortSink*>(s.get())) {
      if (w->state_ != nullptr) {
        if (!w->state_->runs.empty()) {
          any_spilled = true;
        }
        if (state_->telemetry != nullptr && state_->plan_node != nullptr &&
            w->state_->tracker.peak_bytes() > 0) {
          state_->telemetry->RecordMemoryStats(
              state_->plan_node, w->state_->tracker.peak_bytes(), 0, 0);
        }
      }
    }
  }

  auto absorb_spilled_worker = [&](SortSink* w) -> Status {
    if (w == nullptr || w->state_ == nullptr) {
      return Status::Ok();
    }
    if (w->state_->in_mem_tuples != nullptr &&
        w->state_->in_mem_tuples->RowCount() > 0) {
      if (Status st = w->FlushInMemoryRun(); !st.ok()) {
        return st;
      }
    }
    if (w->state_->runs.empty()) {
      w->state_->Cleanup();
      return Status::Ok();
    }

    const size_t file_offset = state_->spill_files.size();
    for (SequentialSpillFile& sf : w->state_->spill_files) {
      state_->spill_files.push_back(std::move(sf));
    }
    w->state_->spill_files.clear();

    for (SortState::SortRun& run : w->state_->runs) {
      run.file_idx += file_offset;
      run.run_id = state_->next_run_id++;
      state_->runs.push_back(run);
    }
    state_->tracker.RecordSpill(
        w->state_->tracker.spilled_bytes(), w->state_->tracker.spill_count(),
        w->state_->tracker.spilled_uncompressed_bytes());
    w->state_->runs.clear();
    w->state_->Cleanup();
    return Status::Ok();
  };

  if (any_spilled) {
    if (state_->in_mem_tuples != nullptr &&
        state_->in_mem_tuples->RowCount() > 0) {
      if (Status st = FlushInMemoryRun(); !st.ok()) {
        state_->Cleanup();
        return st;
      }
    }
    for (auto& s : *worker_sinks) {
      if (exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          state_->Cleanup();
          return st;
        }
      }
      if (auto* w = dynamic_cast<SortSink*>(s.get())) {
        if (Status st = absorb_spilled_worker(w); !st.ok()) {
          for (auto& rem : *worker_sinks) {
            if (auto* rw = dynamic_cast<SortSink*>(rem.get())) {
              if (rw->state_) {
                rw->state_->Cleanup();
              }
            }
          }
          state_->Cleanup();
          return st;
        }
      }
    }
    return Status::Ok();
  }

  // In-memory merge path (seamlessly spills mid-combine if combined bytes
  // exceed `work_mem`).
  for (auto& s : *worker_sinks) {
    auto* w = dynamic_cast<SortSink*>(s.get());
    if (w == nullptr || w->state_ == nullptr) {
      continue;
    }

    if (!state_->runs.empty()) {
      if (Status st = absorb_spilled_worker(w); !st.ok()) {
        state_->Cleanup();
        return st;
      }
      continue;
    }

    if (w->state_->in_mem_tuples != nullptr) {
      const uint64_t lcount = w->state_->in_mem_tuples->RowCount();
      for (uint64_t r = 0; r < lcount; ++r) {
        if ((r % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            w->state_->Cleanup();
            state_->Cleanup();
            return st;
          }
        }
        (void)state_->in_mem_tuples->AppendCompactRow(
            w->state_->in_mem_tuples->RowPtr(r));
        if (!state_->spill_dir.empty() && state_->tracker.ShouldSpill() &&
            state_->in_mem_tuples->RowCount() > 0) {
          if (Status st = FlushInMemoryRun(); !st.ok()) {
            w->state_->Cleanup();
            state_->Cleanup();
            return st;
          }
        }
      }
    }
    w->state_->Cleanup();
  }

  return Status::Ok();
}

// =============================================================================
// SortSource
// =============================================================================

SortSource::SortSource(std::shared_ptr<SortState> state,
                       std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

Result<SourceResult> SortSource::GetData(DataChunk* chunk) {
  if (state_ == nullptr || !state_->finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SortSource::GetData called with unfinalized state");
  }

  if (chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SortSource::GetData called with null chunk");
  }

  chunk->Reset();
  if (state_->closed) {
    return SourceResult::FINISHED;
  }

  if (state_->exec_ctx != nullptr) {
    if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  // In-memory gather path.
  if (state_->runs.empty()) {
    if (cursor_ >= state_->sorted_perm.size()) {
      state_->Cleanup();
      return SourceResult::FINISHED;
    }

    const size_t remaining = state_->sorted_perm.size() - cursor_;
    const size_t batch = std::min<size_t>(remaining, kStandardVectorSize);
    const std::span<const uint64_t> slice(state_->sorted_perm.data() + cursor_,
                                          batch);

    state_->in_mem_tuples->GatherToChunk(slice, state_->num_keys,
                                         state_->num_payload, chunk);
    cursor_ += batch;

    if (cursor_ >= state_->sorted_perm.size()) {
      state_->Cleanup();
    }
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  // External streaming K-way min-heap merge path.
  if (state_->merge_heap.empty()) {
    state_->Cleanup();
    return SourceResult::FINISHED;
  }

  const RowLayout& layout = state_->layout;
  const MergeHeapGreater comp{&layout, state_->order_specs,
                              &state_->merge_cursors};
  size_t out_rows = 0;

  while (out_rows < kStandardVectorSize && !state_->merge_heap.empty()) {
    std::pop_heap(state_->merge_heap.begin(), state_->merge_heap.end(), comp);
    const size_t slot = state_->merge_heap.back();
    state_->merge_heap.pop_back();

    SortState::MergeCursor& cur = *state_->merge_cursors[slot];
    layout.WriteCompactRowToChunk(cur.current.Data(), state_->num_keys,
                                  state_->num_payload, chunk, out_rows++);

    cur.reader.Next();
    if (!cur.reader.status().ok()) {
      Status err = cur.reader.status();
      state_->Cleanup();
      return err;
    }
    if (cur.reader.Valid()) {
      if (Status st =
              layout.DeserializeRowToBuffer(cur.reader.Payload(), &cur.current);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      ++cur.seq_in_run;
      state_->merge_heap.push_back(slot);
      std::push_heap(state_->merge_heap.begin(), state_->merge_heap.end(),
                     comp);
    }
  }

  chunk->SetCardinality(out_rows);
  if (state_->merge_heap.empty()) {
    state_->Cleanup();
  }
  return SourceResult::HAVE_MORE_OUTPUT;
}

void SortSource::Close() noexcept {
  if (state_ != nullptr) {
    state_->Cleanup();
  }
}

namespace {

// Shared immutable range-slice descriptor for parallel in-memory `SortSource`.
// Every worker receives an exact half-open slice `[begin, end)` inside
// `state->sorted_perm`, either:
//   - Evenly partitioned (`required_partition_keys == 0`) so deterministic
//     worker-ID sink combine preserves exact `ORDER BY` order; OR
//   - Snapped strictly on boundaries of leading `required_partition_keys`
//     columns (`RowLayout::EqualCompactRowRanges`, PG `IS NOT DISTINCT FROM`)
//     so downstream `PhysicalWindowOperator` clones never split a partition.
struct SortGlobalState final : public GlobalSourceState {
  struct Slice {
    size_t begin = 0;
    size_t end = 0;
  };

  [[nodiscard]] bool IsShortCircuited() const noexcept override {
    return state == nullptr || state->sorted_perm.empty();
  }

  [[nodiscard]] uint32_t EffectiveWorkers(
      uint32_t requested) const noexcept override {
    return std::min<uint32_t>(requested,
                              static_cast<uint32_t>(slices.size()));
  }

  std::shared_ptr<SortState> state;
  std::vector<LogicalType> output_types;
  std::vector<Slice> slices;
};

class SortWorkerSource final : public PhysicalSource {
 public:
  SortWorkerSource(std::shared_ptr<SortGlobalState> global, uint32_t worker_id)
      : global_(std::move(global)) {
    if (global_ != nullptr && worker_id < global_->slices.size()) {
      cursor_ = global_->slices[worker_id].begin;
      end_ = global_->slices[worker_id].end;
    }
  }

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return global_->output_types;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    if (chunk == nullptr || global_ == nullptr || global_->state == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "SortWorkerSource::GetData null argument");
    }

    chunk->Reset();
    if (cursor_ >= end_) {
      return SourceResult::FINISHED;
    }

    if (global_->state->exec_ctx != nullptr) {
      if (Status st = global_->state->exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const size_t batch = std::min<size_t>(end_ - cursor_, kStandardVectorSize);
    const std::span<const uint64_t> slice(
        global_->state->sorted_perm.data() + cursor_, batch);
    global_->state->in_mem_tuples->GatherToChunk(
        slice, global_->state->num_keys, global_->state->num_payload, chunk);
    cursor_ += batch;
    return SourceResult::HAVE_MORE_OUTPUT;
  }

 private:
  std::shared_ptr<SortGlobalState> global_;
  size_t cursor_ = 0;
  size_t end_ = 0;
};

}  // namespace

Result<std::shared_ptr<GlobalSourceState>> SortSource::CreateGlobalSourceState(
    const ParallelSourceRequest& req) {
  if (state_ == nullptr || !state_->finalized || !state_->runs.empty()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SortSource::CreateGlobalSourceState requires finalized in-memory "
        "SortState");
  }

  auto gs = std::make_shared<SortGlobalState>();
  gs->state = state_;
  gs->output_types = output_types_;

  const size_t total = state_->sorted_perm.size();
  if (total == 0) {
    return gs;
  }

  const size_t target_w = std::max<size_t>(
      1, std::min<size_t>(req.max_workers, total));

  if (req.required_partition_keys == 0) {
    gs->slices.reserve(target_w);
    for (size_t w = 0; w < target_w; ++w) {
      const size_t lo = (w * total) / target_w;
      const size_t hi = ((w + 1) * total) / target_w;
      if (lo < hi) {
        gs->slices.push_back(SortGlobalState::Slice{lo, hi});
      }
    }
    return gs;
  }

  // Partition-boundary-aligned slicing for downstream `PhysicalWindowOperator`.
  // Snap every interior split point forward until the leading
  // `req.required_partition_keys` key columns differ under PG
  // `IS NOT DISTINCT FROM`. If all rows belong to 1 giant partition, all
  // interior boundaries snap to `total` and `slices.size() == 1` collapses
  // cleanly to the zero-allocation sequential fallback.
  const RowLayout& layout = state_->layout;
  const size_t k = req.required_partition_keys;
  const auto& perm = state_->sorted_perm;
  const TupleDataCollection& tuples = *state_->in_mem_tuples;

  auto same_partition = [&](size_t idx_a, size_t idx_b) -> bool {
    return layout.EqualCompactRowRanges(tuples.RowPtr(perm[idx_a]),
                                        tuples.RowPtr(perm[idx_b]), 0, k);
  };

  size_t cur = 0;
  gs->slices.reserve(target_w);
  for (size_t w = 1; w < target_w && cur < total; ++w) {
    size_t bound = std::max(cur + 1, (w * total) / target_w);
    while (bound < total && same_partition(bound - 1, bound)) {
      ++bound;
    }
    if (bound > cur) {
      gs->slices.push_back(SortGlobalState::Slice{cur, bound});
      cur = bound;
    }
  }
  if (cur < total) {
    gs->slices.push_back(SortGlobalState::Slice{cur, total});
  }

  return gs;
}

std::unique_ptr<PhysicalSource> SortSource::CreateWorkerSource(
    std::shared_ptr<GlobalSourceState> global_state,
    uint32_t worker_id) const {
  auto typed = std::static_pointer_cast<SortGlobalState>(
      std::move(global_state));
  return std::make_unique<SortWorkerSource>(std::move(typed), worker_id);
}

}  // namespace rocksql
