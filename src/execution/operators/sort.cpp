// =============================================================================
// execution/operators/sort.cpp — External K-Way Merge Sort Breaker
// =============================================================================
//
// Implements `SortState`, `SortSink`, and `SortSource`:
//   - Packs `[sort_keys..., payload_cols...]` into a single compact block-
//     allocated `TupleDataCollection` tracked by `OperatorMemoryPool`.
//   - Fast in-memory & run-flush path: encodes 16-byte PG-exact normalized
//     sort prefixes (`RowLayout::EncodeSortPrefix16`) and sorts `SortKeyEntry`
//     via stable MSD 8-bit Radix Sort (`SortTupleIdsRadix`) with exact tie-
//     breaking fallback, then gathers payload columns column-major into output
//     `DataChunk`s with zero `Value` boxing.
//   - External spill path: whenever resident memory exceeds `work_mem` (or
//     `RootMemoryPool::max_query_memory_bytes`), sorts and flushes an immutable
//     run into a single `SpillStream` (1 OS fd across arbitrary run
//     counts). When more than `kMaxMergeFanIn` (`32`) runs accumulate,
//     `Finalize()` compacts ALL runs in contiguous groups of up to 32 into a
//     replacement file before opening the final streaming K-way min-heap.
//   - Exact stability preservation: min-heap ties break by `(run_id,
//     seq_in_run)` ascending, matching `std::stable_sort` across arbitrary
//     multi-pass external merges.
//   - Deterministic teardown: `SortSource::Close()` and `~SortState()` destroy
//     all merge cursors, unlink `.spill` files, release `OperatorMemoryPool`
//     bytes, and flush delta-only telemetry on completion, early `LIMIT`,
//     cancellation, or error.
// =============================================================================

#include "execution/operators/sort_topn_operators.hpp"
#include "execution/spill_partition_set.hpp"

#include <algorithm>
#include <array>
#include <atomic>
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
#include "runtime/resource/cooperative_scheduler.hpp"
#include "runtime/observability/flight_recorder.hpp"
#include "runtime/observability/logging.hpp"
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

// Opens a bounded `SpillStream::Reader` for `run` and preloads its
// first record into `cursor->current`. Returns `false` if the run is empty.
[[nodiscard]] Result<bool> InitMergeCursor(
    SpillStream* spill_file, const SortState::SortRun& run,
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
// `OperatorMemoryPool` peak memory accurately records `2 * N * sizeof(SortKeyEntry)`
// and releases exact bytes on every exit path.
struct TrackerBytesGuard {
  OperatorMemoryPool* tracker = nullptr;
  uint64_t bytes = 0;

  TrackerBytesGuard(OperatorMemoryPool* t, uint64_t b) noexcept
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
// depth <= 16). Parameterized by `RowPtrFn` so both single-collection
// `in_mem_tuples` and zero-copy multi-worker `chunked_tuples` share the exact
// same radix sort kernel.
template <typename RowPtrFn>
void MsdRadixSort(SortKeyEntry* entries, SortKeyEntry* scratch, size_t begin,
                  size_t end, size_t byte_idx, size_t active_bytes,
                  bool prefix_exact, const RowPtrFn& row_ptr_fn,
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
      // order (`0 .. n - 1` or packed `(chunk_idx << 48) | local_id`), so equal
      // exact keys are already in final order!
      return;
    }

    // Partial prefix tie-breaking: `entries[begin .. end)` already carries
    // ascending arrival order, so `std::stable_sort` preserves exact PG
    // stability with zero extra work for non-colliding buckets.
    std::stable_sort(entries + begin, entries + end,
                     [&](const SortKeyEntry& a, const SortKeyEntry& b) {
                       return layout.CompareRows(row_ptr_fn(a.row_id),
                                                 row_ptr_fn(b.row_id),
                                                 specs) < 0;
                     });
    return;
  }

  // Small-bucket cutoff (`<= 32` entries): stable insertion sort comparing the
  // remaining normalized prefix bytes first, only touching `row_ptr_fn` when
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
      const int rcmp = layout.CompareRows(row_ptr_fn(a.row_id),
                                          row_ptr_fn(b.row_id), specs);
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
                   prefix_exact, row_ptr_fn, layout, specs);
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
                       OperatorMemoryPool* tracker,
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

  auto row_ptr_fn = [&](uint64_t rid) noexcept -> const uint8_t* {
    return tuples.RowPtr(rid);
  };
  MsdRadixSort(entries.data(), scratch.data(), /*begin=*/0, /*end=*/n,
               /*byte_idx=*/0, plan.active_bytes, plan.prefix_exact, row_ptr_fn,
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
    : tracker(MakeOperatorPool(
          ctx, (ctx != nullptr) ? ctx->config.work_mem_bytes : kDefaultWorkMemBytes,
          ((ctx != nullptr) ? ctx->config.work_mem_bytes
                            : kDefaultWorkMemBytes) > 0)),
      spill_scratch_pool(MakeOperatorPool(ctx, /*work_mem_bytes=*/0,
                                          /*is_spillable=*/false)),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      spill_dir((ctx != nullptr) ? ctx->config.spill_dir : std::string{}) {}

SortState::~SortState() noexcept { Cleanup(); }

void SortState::ReportTelemetry() noexcept {
  ReportSpillTelemetry(telemetry, plan_node, tracker, &reported_spilled_bytes,
                       &reported_spill_runs,
                       &reported_spilled_uncompressed_bytes);
}

SpillStream& SortState::ActiveSpillFile() {
  if (spill_files.empty()) {
    spill_files.emplace_back(spill_dir, "sort_runs",
                             SpillCompressionForExec(exec_ctx),
                             SpillEngineForExec(exec_ctx),
                             &spill_scratch_pool);
  }
  return spill_files[0];
}

void SortState::GatherPermToChunk(std::span<const uint64_t> perm_slice,
                                  DataChunk* out) const {
  if (chunked_tuples.empty()) {
    in_mem_tuples->GatherToChunk(perm_slice, num_keys, num_payload, out);
    return;
  }

  out->Reset();
  const size_t n = perm_slice.size();
  if (n == 0) {
    out->SetCardinality(0);
    return;
  }

  const uint8_t* stack_ptrs[kStandardVectorSize];
  std::vector<const uint8_t*> heap_ptrs;
  const uint8_t** ptrs = nullptr;
  if (n <= kStandardVectorSize) {
    ptrs = stack_ptrs;
  } else {
    heap_ptrs.resize(n);
    ptrs = heap_ptrs.data();
  }

  for (size_t i = 0; i < n; ++i) {
    ptrs[i] = RowPtrAt(perm_slice[i]);
  }

  TupleDataCollection::GatherColumnsFromRowPtrs(
      layout, std::span<const uint8_t* const>(ptrs, n), num_keys, num_payload,
      out, /*dst_row_offset=*/0, /*dst_col_offset=*/0);
  out->SetCardinality(n);
}

void SortState::Cleanup() noexcept {
  // Always destroy merge cursors holding raw fd references strictly BEFORE
  // closing and unlinking `spill_files`.
  merge_heap.clear();
  merge_cursors.clear();
  for (SpillStream& sf : spill_files) {
    sf.Reset();
  }
  spill_files.clear();
  runs.clear();
  std::vector<uint64_t>().swap(sorted_perm);

  if (in_mem_tuples != nullptr) {
    in_mem_tuples->Reset();
  }
  for (auto& chunk : chunked_tuples) {
    if (chunk != nullptr) {
      chunk->Reset();
    }
  }
  chunked_tuples.clear();

  ReportTelemetry();
  closed = true;
}

// =============================================================================
// SortSink
// =============================================================================

SortSink::SortSink(std::shared_ptr<SortState> state,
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

  // Build unified compact row layout `[sort_key_0 .. k-1, payload_0 .. m-1]`
  // so sort comparisons read contiguous leading slots and payload emission
  // projects `[num_keys .. num_keys + num_payload)` directly into output chunks.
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

  SpillStream& sf = state_->ActiveSpillFile();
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

  const bool first_run = state_->runs.empty();
  const uint64_t end_offset = sf.CurrentWriteOffset();
  const uint64_t end_uncompressed = sf.TotalUncompressedBytes();
  state_->runs.push_back(SortState::SortRun{
      .file_idx = 0,
      .start_offset = start_offset,
      .end_offset = end_offset,
      .row_count = n,
      .run_id = state_->next_run_id++,
  });
  state_->tracker.RecordSpill(end_uncompressed - start_uncompressed,
                              end_offset - start_offset, /*runs=*/1);
  if (first_run) {
    RecordFlightEvent(LogComp::EXEC, FlightEvent::OP_SPILL_START,
                      static_cast<int64_t>(n),
                      static_cast<int64_t>(state_->tracker.UsedBytes()),
                      static_cast<int64_t>(state_->tracker.EffectiveWorkMemBytes()));
    RSQL_LOG(EXEC, DEBUG, "sort_spill_started", KV("rows", n),
             KV("used_bytes", state_->tracker.UsedBytes()),
             KV("work_mem_bytes", state_->tracker.EffectiveWorkMemBytes()),
             KV("run_disk_bytes", end_offset - start_offset));
  }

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
    SpillStream replacement(state_->spill_dir, "sort_compact",
                            SpillCompressionForExec(exec_ctx_),
                            SpillEngineForExec(exec_ctx_),
                            &state_->spill_scratch_pool);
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
      state_->tracker.RecordSpill(end_uncompressed - start_uncompressed,
                                  end_offset - start_offset, /*runs=*/1);
    }

    const size_t input_runs = state_->runs.size();
    const size_t output_runs = next_runs.size();
    uint64_t pass_merged_rows = 0;
    for (const SortState::SortRun& r : next_runs) {
      pass_merged_rows += r.row_count;
    }

    // All `group_cursors` have exited scope cleanly; safe to replace & unlink
    // all superseded spill files.
    for (SpillStream& sf : state_->spill_files) {
      sf.Reset();
    }
    state_->spill_files.clear();
    state_->spill_files.push_back(std::move(replacement));
    state_->runs = std::move(next_runs);
    state_->next_run_id = next_id;

    RecordFlightEvent(LogComp::EXEC, FlightEvent::SORT_MULTIPASS_COMPACT,
                      static_cast<int64_t>(input_runs),
                      static_cast<int64_t>(output_runs),
                      static_cast<int64_t>(pass_merged_rows));
    RSQL_LOG(EXEC, WARN, "sort_multipass_compaction",
             KV("input_runs", input_runs), KV("output_runs", output_runs),
             KV("max_fan_in", SortState::kMaxMergeFanIn),
             KV("merged_rows", pass_merged_rows),
             KV("disk_bytes", state_->tracker.SpilledBytesDisk()));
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

  for (SpillStream& sf : state_->spill_files) {
    sf.ReleaseWriteBuffer();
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
  // Bind all parallel sort workers to one shared stage-level arbitration slot
  // so `W` workers never inflate `active_spillable_trackers_` by `W`x.
  if (state_ != nullptr) {
    local_state->tracker.AttachStageGroup(state_->tracker.EnsureStageGroup());
  }
  std::vector<PhysicalOrderByItem> cloned_ob;
  cloned_ob.reserve(order_by_.size());
  for (const PhysicalOrderByItem& ob : order_by_) {
    cloned_ob.push_back(PhysicalOrderByItem{
        ob.expr ? ob.expr->Clone() : nullptr, ob.is_desc, ob.nulls_first});
  }
  return std::make_unique<SortSink>(std::move(local_state),
                                    std::move(cloned_ob), schema_types_,
                                    exec_ctx_);
}

Status SortSink::CombineTypedWorkers(std::span<SortSink*> worker_sinks) {
  if (state_ == nullptr) {
    return Status::Ok();
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      for (SortSink* w : worker_sinks) {
        if (w->state_) {
          w->state_->Cleanup();
        }
      }
      state_->Cleanup();
      return st;
    }
  }

  bool any_spilled = !state_->runs.empty();
  for (SortSink* w : worker_sinks) {
    if (w->state_ != nullptr) {
      if (!w->state_->runs.empty()) {
        any_spilled = true;
      }
      if (state_->telemetry != nullptr && state_->plan_node != nullptr &&
          w->state_->tracker.PeakBytes() > 0) {
        state_->telemetry->RecordMemoryStats(
            state_->plan_node, w->state_->tracker.PeakBytes(), 0, 0);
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
    for (SpillStream& sf : w->state_->spill_files) {
      sf.RebindMemPool(&state_->spill_scratch_pool);
      state_->spill_files.push_back(std::move(sf));
    }
    w->state_->spill_files.clear();

    for (SortState::SortRun& run : w->state_->runs) {
      run.file_idx += file_offset;
      run.run_id = state_->next_run_id++;
      state_->runs.push_back(run);
    }
    state_->tracker.RecordSpill(
        w->state_->tracker.SpilledBytesRaw(),
        w->state_->tracker.SpilledBytesDisk(),
        w->state_->tracker.SpillCount());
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
    for (SortSink* w : worker_sinks) {
      if (exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          state_->Cleanup();
          return st;
        }
      }
      if (Status st = absorb_spilled_worker(w); !st.ok()) {
        for (SortSink* rw : worker_sinks) {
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

  // In-memory merge path (seamlessly spills mid-combine if combined bytes
  // exceed `work_mem`).
  for (SortSink* w : worker_sinks) {
    if (w->state_ == nullptr) {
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
        // Compare coordinator's accumulating buffer against the full stage
        // budget (not `stage_budget / W`) while remaining workers still sit in
        // `stage_group_`.
        const uint64_t stage_wm = state_->tracker.StageWorkMemBytes();
        if (!state_->spill_dir.empty() && stage_wm > 0 &&
            state_->tracker.UsedBytes() > stage_wm &&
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

Result<bool> SortSink::CombineAndFinalizeTypedParallel(
    std::span<SortSink*> worker_sinks, uint32_t effective_workers) {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SortSink::CombineAndFinalizeTypedParallel called with null state");
  }
  if (state_->finalized) {
    return true;
  }
  if (worker_sinks.empty()) {
    return false;
  }

  // Guardrails G1/G2: bypass parallel radix finalize on sequential stages,
  // nested pool calls, empty ORDER BY, or small row counts.
  constexpr uint64_t kMinParallelFinalizeRows = 4096;
  if (effective_workers <= 1 || exec_ctx_ == nullptr ||
      exec_ctx_->services.scheduler == nullptr ||
      CooperativeScheduler::InParallelWorker() || state_->order_specs.empty()) {
    return false;
  }

  std::vector<SortSink*> workers;
  workers.reserve(worker_sinks.size());
  bool any_spilled = !state_->runs.empty();
  uint64_t total_rows =
      (state_->in_mem_tuples != nullptr) ? state_->in_mem_tuples->RowCount()
                                         : 0;
  uint64_t combined_resident_bytes =
      (state_->in_mem_tuples != nullptr)
          ? state_->in_mem_tuples->ResidentBytes()
          : 0;

  for (SortSink* w : worker_sinks) {
    if (w->state_ == nullptr) {
      continue;
    }
    if (!w->state_->runs.empty()) {
      any_spilled = true;
    }
    if (w->state_->in_mem_tuples != nullptr) {
      total_rows += w->state_->in_mem_tuples->RowCount();
      combined_resident_bytes += w->state_->in_mem_tuples->ResidentBytes();
    }
    workers.push_back(w);
  }

  if (workers.empty()) {
    return false;
  }

  if (!any_spilled && total_rows < kMinParallelFinalizeRows) {
    return false;
  }

  auto cleanup_all = [&]() noexcept {
    for (SortSink* w : workers) {
      if (w != nullptr && w->state_ != nullptr) {
        w->state_->Cleanup();
      }
    }
    state_->Cleanup();
  };

  if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
    cleanup_all();
    return st;
  }

  for (SortSink* w : workers) {
    if (state_->telemetry != nullptr && state_->plan_node != nullptr &&
        w->state_->tracker.PeakBytes() > 0) {
      state_->telemetry->RecordMemoryStats(
          state_->plan_node, w->state_->tracker.PeakBytes(), 0, 0);
    }
  }

  const RowLayout& layout = state_->layout;
  const std::span<const SortOrderSpec> specs(state_->order_specs);
  const SortPrefixPlan plan = layout.BuildSortPrefixPlan(specs);
  const uint32_t pool_workers =
      exec_ctx_->services.scheduler->RecommendedParallelWorkers(
          exec_ctx_->CurrentWorkloadTier(), effective_workers);
  auto check_cancelled = [ctx = exec_ctx_]() -> Status {
    return (ctx != nullptr) ? ctx->CheckCancelled() : Status::Ok();
  };

  // Determine whether the combined in-memory sort + radix working set exceeds
  // the whole-stage arbitrated budget (not `stage_budget / W`, since
  // `combined_resident_bytes` already sums all `W` workers).
  const uint64_t radix_overhead =
      total_rows * (2ULL * sizeof(SortKeyEntry) + sizeof(uint64_t));
  const uint64_t wm = state_->tracker.StageWorkMemBytes();
  const bool must_spill =
      any_spilled ||
      (!state_->spill_dir.empty() && wm > 0 &&
       (combined_resident_bytes + radix_overhead > wm));

  // ---------------------------------------------------------------------------
  // Path A: Spilled Parallel Run Flush & Finalize
  // ---------------------------------------------------------------------------
  if (must_spill) {
    std::vector<SortSink*> flush_targets;
    flush_targets.reserve(workers.size() + 1);
    if (state_->in_mem_tuples != nullptr &&
        state_->in_mem_tuples->RowCount() > 0) {
      flush_targets.push_back(this);
    }
    for (SortSink* w : workers) {
      if (w->state_->in_mem_tuples != nullptr &&
          w->state_->in_mem_tuples->RowCount() > 0) {
        flush_targets.push_back(w);
      }
    }

    if (!flush_targets.empty()) {
      const uint32_t flush_w = static_cast<uint32_t>(
          std::min<size_t>(pool_workers, flush_targets.size()));
      std::atomic<size_t> next_target{0};

      Status flush_st = exec_ctx_->services.scheduler->RunParallel(
          flush_w, exec_ctx_->CurrentWorkloadTier(), check_cancelled,
          [&](uint32_t /*wid*/) -> Status {
            while (true) {
              const size_t idx =
                  next_target.fetch_add(1, std::memory_order_relaxed);
              if (idx >= flush_targets.size()) {
                break;
              }
              if (Status st = flush_targets[idx]->FlushInMemoryRun();
                  !st.ok()) {
                return st;
              }
            }
            return Status::Ok();
          });

      if (!flush_st.ok()) {
        cleanup_all();
        return flush_st;
      }
    }

    // Absorb already-flushed worker spill files & `SortRun` metadata in O(W).
    for (SortSink* w : workers) {
      if (!w->state_->runs.empty()) {
        const size_t file_offset = state_->spill_files.size();
        for (SpillStream& sf : w->state_->spill_files) {
          sf.RebindMemPool(&state_->spill_scratch_pool);
          state_->spill_files.push_back(std::move(sf));
        }
        w->state_->spill_files.clear();

        for (SortState::SortRun& run : w->state_->runs) {
          run.file_idx += file_offset;
          run.run_id = state_->next_run_id++;
          state_->runs.push_back(run);
        }
        state_->tracker.RecordSpill(
            w->state_->tracker.SpilledBytesRaw(),
            w->state_->tracker.SpilledBytesDisk(),
            w->state_->tracker.SpillCount());
        w->state_->runs.clear();
      }
      w->state_->Cleanup();
    }

    if (Status fin_st = Finalize(); !fin_st.ok()) {
      state_->Cleanup();
      return fin_st;
    }
    return true;
  }

  // ---------------------------------------------------------------------------
  // Path B: Zero-Copy In-Memory Parallel MSD Radix Sort
  // ---------------------------------------------------------------------------
  if (plan.active_bytes == 0) {
    // `ORDER BY NULL` or unsupported 0-byte prefix plan: fall back cleanly.
    return false;
  }

  // Transfer ownership of non-empty worker `TupleDataCollection`s directly into
  // `state_->chunked_tuples` via `RebindTracker` (zero row-by-row copy!).
  state_->chunked_tuples.clear();
  state_->chunked_tuples.reserve(workers.size() + 1);
  if (state_->in_mem_tuples != nullptr &&
      state_->in_mem_tuples->RowCount() > 0) {
    state_->chunked_tuples.push_back(std::move(state_->in_mem_tuples));
  }
  for (SortSink* w : workers) {
    if (w->state_->in_mem_tuples != nullptr &&
        w->state_->in_mem_tuples->RowCount() > 0) {
      w->state_->in_mem_tuples->RebindTracker(&state_->tracker);
      state_->chunked_tuples.push_back(std::move(w->state_->in_mem_tuples));
    }
    w->state_->Cleanup();
  }

  const size_t num_chunks = state_->chunked_tuples.size();
  if (num_chunks == 0 || total_rows == 0) {
    state_->total_rows = 0;
    state_->ReportTelemetry();
    state_->finalized = true;
    return true;
  }

  // Phase 1: Parallel prefix encoding & per-chunk 256-bin byte-0 histograms.
  const uint64_t encode_bytes =
      static_cast<uint64_t>(total_rows) * sizeof(SortKeyEntry);
  TrackerBytesGuard encode_guard(&state_->tracker, encode_bytes);

  std::vector<std::vector<SortKeyEntry>> temp_entries(num_chunks);
  std::vector<std::array<size_t, 256>> hist(num_chunks);
  for (auto& h : hist) {
    h.fill(0);
  }

  const uint32_t enc_w = static_cast<uint32_t>(
      std::min<size_t>(pool_workers, num_chunks));
  std::atomic<size_t> next_enc{0};

  Status enc_st = exec_ctx_->services.scheduler->RunParallel(
      enc_w, exec_ctx_->CurrentWorkloadTier(), check_cancelled,
      [&](uint32_t /*wid*/) -> Status {
        while (true) {
          const size_t c = next_enc.fetch_add(1, std::memory_order_relaxed);
          if (c >= num_chunks) {
            break;
          }
          const TupleDataCollection& coll = *state_->chunked_tuples[c];
          const size_t n = static_cast<size_t>(coll.RowCount());
          auto& out_vec = temp_entries[c];
          out_vec.resize(n);
          auto& local_hist = hist[c];

          for (size_t r = 0; r < n; ++r) {
            if ((r % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
              if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                return st;
              }
            }
            layout.EncodeSortPrefix16(coll.RowPtr(static_cast<uint64_t>(r)),
                                      specs, plan, out_vec[r].prefix);
            out_vec[r].row_id =
                SortState::PackChunkRowId(c, static_cast<uint64_t>(r));
            ++local_hist[out_vec[r].prefix[0]];
          }
        }
        return Status::Ok();
      });

  if (!enc_st.ok()) {
    state_->Cleanup();
    return enc_st;
  }

  // Phase 2: Global prefix sums & lock-free parallel 256-bucket scatter
  // preserving deterministic chunk-arrival stability (`chunk 0 .. M-1`).
  std::array<size_t, 256> bucket_start{};
  std::array<size_t, 256> bucket_count{};
  std::vector<std::array<size_t, 256>> write_pos(num_chunks);

  size_t running = 0;
  for (size_t b = 0; b < 256; ++b) {
    bucket_start[b] = running;
    size_t b_sum = 0;
    for (size_t c = 0; c < num_chunks; ++c) {
      write_pos[c][b] = running + b_sum;
      b_sum += hist[c][b];
    }
    bucket_count[b] = b_sum;
    running += b_sum;
  }

  TrackerBytesGuard entries_guard(&state_->tracker, encode_bytes);
  std::vector<SortKeyEntry> entries(static_cast<size_t>(total_rows));

  std::atomic<size_t> next_scat{0};
  Status scat_st = exec_ctx_->services.scheduler->RunParallel(
      enc_w, exec_ctx_->CurrentWorkloadTier(), check_cancelled,
      [&](uint32_t /*wid*/) -> Status {
        while (true) {
          const size_t c = next_scat.fetch_add(1, std::memory_order_relaxed);
          if (c >= num_chunks) {
            break;
          }
          const auto& src_vec = temp_entries[c];
          auto& pos = write_pos[c];
          for (const SortKeyEntry& e : src_vec) {
            entries[pos[e.prefix[0]]++] = e;
          }
        }
        return Status::Ok();
      });

  // Free `temp_entries` immediately after scatter before sorting buckets.
  temp_entries.clear();
  temp_entries.shrink_to_fit();

  if (!scat_st.ok()) {
    state_->Cleanup();
    return scat_st;
  }

  // Phase 3: Build LPT-ordered sort worklist (with single-pass byte-1 skew
  // sub-splitting when one leading byte holds > 50% of >= 16,384 rows).
  struct SortTask {
    size_t begin = 0;
    size_t end = 0;
    size_t byte_idx = 1;
  };

  std::vector<SortTask> tasks;
  tasks.reserve(256);
  std::vector<SortKeyEntry> skew_scratch;

  for (size_t b = 0; b < 256; ++b) {
    const size_t cnt = bucket_count[b];
    if (cnt == 0) {
      continue;
    }
    const size_t beg = bucket_start[b];
    const size_t end = beg + cnt;

    if (total_rows >= 16384 && cnt > total_rows / 2 && plan.active_bytes >= 2) {
      // Skew sub-bucket split on byte 1 (or first non-constant byte >= 1) so
      // shared-prefix keys (e.g. timestamps) still parallelize across workers.
      size_t split_byte = 1;
      while (split_byte < plan.active_bytes) {
        const uint8_t first = entries[beg].prefix[split_byte];
        bool all_same = true;
        for (size_t i = beg + 1; i < end; ++i) {
          if (entries[i].prefix[split_byte] != first) {
            all_same = false;
            break;
          }
        }
        if (!all_same) {
          break;
        }
        ++split_byte;
      }

      if (split_byte < plan.active_bytes) {
        size_t sub_counts[256] = {};
        for (size_t i = beg; i < end; ++i) {
          ++sub_counts[entries[i].prefix[split_byte]];
        }
        size_t sub_offsets[256];
        size_t sub_sum = 0;
        for (size_t sb = 0; sb < 256; ++sb) {
          sub_offsets[sb] = sub_sum;
          sub_sum += sub_counts[sb];
        }
        skew_scratch.resize(cnt);
        for (size_t i = beg; i < end; ++i) {
          skew_scratch[sub_offsets[entries[i].prefix[split_byte]]++] =
              entries[i];
        }
        std::memcpy(entries.data() + beg, skew_scratch.data(),
                    cnt * sizeof(SortKeyEntry));
        skew_scratch.clear();
        skew_scratch.shrink_to_fit();

        size_t cur = beg;
        for (size_t sb = 0; sb < 256; ++sb) {
          const size_t sc = sub_counts[sb];
          if (sc > 0) {
            tasks.push_back(SortTask{cur, cur + sc, split_byte + 1});
            cur += sc;
          }
        }
        continue;
      }
    }

    tasks.push_back(SortTask{beg, end, /*byte_idx=*/1});
  }

  // LPT scheduling: sort largest buckets first to prevent tail stragglers.
  std::sort(tasks.begin(), tasks.end(),
            [](const SortTask& a, const SortTask& b) {
              return (a.end - a.begin) > (b.end - b.begin);
            });

  state_->sorted_perm.resize(static_cast<size_t>(total_rows));

  auto row_ptr_fn = [&](uint64_t packed_id) noexcept -> const uint8_t* {
    return state_->RowPtrAt(packed_id);
  };

  const uint32_t sort_w = static_cast<uint32_t>(
      std::min<size_t>(pool_workers, tasks.size()));
  std::atomic<size_t> next_task{0};

  Status sort_st = exec_ctx_->services.scheduler->RunParallel(
      sort_w, exec_ctx_->CurrentWorkloadTier(), check_cancelled,
      [&](uint32_t /*wid*/) -> Status {
        std::vector<SortKeyEntry> local_scratch;

        while (true) {
          const size_t tidx = next_task.fetch_add(1, std::memory_order_relaxed);
          if (tidx >= tasks.size()) {
            break;
          }
          if (exec_ctx_ != nullptr) {
            if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
              return st;
            }
          }

          const SortTask& t = tasks[tidx];
          const size_t len = t.end - t.begin;
          if (len > 1) {
            if (local_scratch.size() < len) {
              local_scratch.resize(len);
            }
            MsdRadixSort(entries.data(), local_scratch.data(), t.begin, t.end,
                         t.byte_idx, plan.active_bytes, plan.prefix_exact,
                         row_ptr_fn, layout, specs);
          }

          for (size_t i = t.begin; i < t.end; ++i) {
            state_->sorted_perm[i] = entries[i].row_id;
          }
        }
        return Status::Ok();
      });

  if (!sort_st.ok()) {
    state_->Cleanup();
    return sort_st;
  }

  state_->total_rows = total_rows;
  state_->ReportTelemetry();
  state_->finalized = true;
  return true;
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

    state_->GatherPermToChunk(slice, chunk);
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
    global_->state->GatherPermToChunk(slice, chunk);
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

  auto same_partition = [&](size_t idx_a, size_t idx_b) -> bool {
    return layout.EqualCompactRowRanges(state_->RowPtrAt(perm[idx_a]),
                                        state_->RowPtrAt(perm[idx_b]), 0, k);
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
