// =============================================================================
// execution/operators/partitioned_topn.cpp — Spillable Partitioned Top-N Operator
// =============================================================================
//
// Implements `PartitionedTopNState`, `PartitionedTopNSink`, and
// `PartitionedTopNSource` for O(N log K) hash-partitioned `ROW_NUMBER`, `RANK`,
// and `DENSE_RANK` (`rank <= K`) execution:
//   - Zero global `PhysicalSort` on the hot in-memory path.
//   - Exact `RANK` tie eviction (`while (groups.size() > 1 &&
//     total_rows - worst_group.size() >= K) evict(worst_group)`), never
//     fast-rejecting ties at the K-th rank boundary.
//   - Exact empty `ORDER BY` semantics (`ROW_NUMBER` keeps first K rows;
//     `RANK` / `DENSE_RANK` keep all rank-1 peers, spilling cleanly if
//     `work_mem` is exceeded).
//   - Seamless `work_mem` spill handoff (`SortRun 0`): gathers ALL resident
//     tuples, `std::stable_sort`s by `(part_keys ASC NULLS FIRST, order_keys...,
//     seq)`, writes `SortRun 0`, releases ALL partition memory BEFORE delegating
//     triggering and subsequent rows to internal `SortSink`, and streams exact
//     ranking & `rank <= K` filtering in `PartitionedTopNSource::GetData`.
// =============================================================================

#include "execution/operators/sort_topn_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = 1024;

[[nodiscard]] uint64_t ComputeEntryTrackedBytes(
    const RowLayout::RowBuffer& row) noexcept {
  return static_cast<uint64_t>(sizeof(PartitionedTopNState::RowEntry)) +
         static_cast<uint64_t>(row.fixed_slot.capacity()) +
         static_cast<uint64_t>(row.varlen_arena.capacity()) + 64ULL;
}

[[nodiscard]] const uint8_t* BucketRepRow(
    const PartitionedTopNState::PartitionBucket& bucket) noexcept {
  if (!bucket.rows.empty()) {
    return bucket.rows[0]->row.Data();
  }
  if (!bucket.peer_groups.empty()) {
    return bucket.peer_groups.begin()->first;
  }
  return nullptr;
}

// Compares order keys `[P .. P + O - 1]` of two compact rows.
[[nodiscard]] int CompareOrderCols(const RowLayout& layout,
                                   size_t part_key_count,
                                   std::span<const SortOrderSpec> order_specs,
                                   const uint8_t* lhs, const uint8_t* rhs) {
  for (size_t i = 0; i < order_specs.size(); ++i) {
    const int cmp = layout.CompareColumn(lhs, rhs, part_key_count + i,
                                         order_specs[i].is_desc,
                                         order_specs[i].nulls_first);
    if (cmp != 0) {
      return cmp;
    }
  }
  return 0;
}

// Max-heap comparator for `ROW_NUMBER` so `rows.front()` is ALWAYS the worst
// element (`lhs < rhs` means `lhs` is strictly better than `rhs`).
struct RowNumberMaxHeapLess {
  const RowLayout* layout = nullptr;
  size_t part_key_count = 0;
  std::span<const SortOrderSpec> order_specs;

  [[nodiscard]] bool operator()(
      const std::unique_ptr<PartitionedTopNState::RowEntry>& lhs,
      const std::unique_ptr<PartitionedTopNState::RowEntry>& rhs) const {
    const int cmp = CompareOrderCols(*layout, part_key_count, order_specs,
                                     lhs->row.Data(), rhs->row.Data());
    if (cmp != 0) {
      return cmp < 0;
    }
    return lhs->seq < rhs->seq;
  }
};

// Ascending comparator for `ROW_NUMBER` final emission within a partition.
struct RowNumberAscLess {
  const RowLayout* layout = nullptr;
  size_t part_key_count = 0;
  std::span<const SortOrderSpec> order_specs;

  [[nodiscard]] bool operator()(
      const std::unique_ptr<PartitionedTopNState::RowEntry>& lhs,
      const std::unique_ptr<PartitionedTopNState::RowEntry>& rhs) const {
    const int cmp = CompareOrderCols(*layout, part_key_count, order_specs,
                                     lhs->row.Data(), rhs->row.Data());
    if (cmp != 0) {
      return cmp < 0;
    }
    return lhs->seq < rhs->seq;
  }
};

// Ascending comparator across full `(part_keys ASC NULLS FIRST, order_keys...,
// seq)` used when flushing resident rows to `SortRun 0` on spill fallback.
struct FallbackRun0Less {
  const RowLayout* layout = nullptr;
  std::span<const SortOrderSpec> combined_specs;

  [[nodiscard]] bool operator()(
      const PartitionedTopNState::RowEntry* lhs,
      const PartitionedTopNState::RowEntry* rhs) const {
    const int cmp =
        layout->CompareRows(lhs->row.Data(), rhs->row.Data(), combined_specs);
    if (cmp != 0) {
      return cmp < 0;
    }
    return lhs->seq < rhs->seq;
  }
};

// Min-heap comparator for `SortState::merge_heap` (exact mirror of `sort.cpp`).
struct MergeHeapGreater {
  const RowLayout* layout = nullptr;
  std::span<const SortOrderSpec> order_specs;
  const std::vector<std::unique_ptr<SortState::MergeCursor>>* cursors = nullptr;

  [[nodiscard]] bool operator()(size_t lhs_slot, size_t rhs_slot) const {
    const SortState::MergeCursor& lhs = *(*cursors)[lhs_slot];
    const SortState::MergeCursor& rhs = *(*cursors)[rhs_slot];
    const int cmp = layout->CompareRows(lhs.current.Data(), rhs.current.Data(),
                                        order_specs);
    if (cmp != 0) {
      return cmp > 0;
    }
    if (lhs.run_id != rhs.run_id) {
      return lhs.run_id > rhs.run_id;
    }
    return lhs.seq_in_run > rhs.seq_in_run;
  }
};

}  // namespace

// =============================================================================
// PartitionedTopNState
// =============================================================================

bool PartitionedTopNState::PeerKeyLess::operator()(const uint8_t* lhs,
                                                   const uint8_t* rhs) const {
  return CompareOrderCols(*layout, part_key_count, *order_specs, lhs, rhs) < 0;
}

PartitionedTopNState::PartitionedTopNState(PartitionedTopNFunc fk, int64_t k,
                                           const ExecContext* ctx,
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
      func_kind(fk),
      limit_k(std::max<int64_t>(1, k)) {}

PartitionedTopNState::~PartitionedTopNState() noexcept {
  Cleanup();
}

void PartitionedTopNState::ReleaseInMemoryState() noexcept {
  uint64_t total_tracked = 0;

  for (auto& [hash, bucket_list] : partitions) {
    for (auto& bucket : bucket_list) {
      if (bucket == nullptr) {
        continue;
      }
      total_tracked += bucket->bucket_tracked_bytes;
      for (const auto& entry : bucket->rows) {
        if (entry != nullptr) {
          total_tracked += entry->tracked_bytes;
        }
      }
      for (const auto& [kptr, vec] : bucket->peer_groups) {
        for (const auto& entry : vec) {
          if (entry != nullptr) {
            total_tracked += entry->tracked_bytes;
          }
        }
      }
    }
  }
  partitions.clear();
  bucket_order.clear();
  std::vector<PartitionBucket*>().swap(bucket_order);

  for (const auto& emitted : finalized_rows) {
    if (emitted.entry != nullptr) {
      total_tracked += emitted.entry->tracked_bytes;
    }
  }
  finalized_rows.clear();
  std::vector<EmittedRow>().swap(finalized_rows);
  finalized_cursor = 0;

  if (total_tracked > 0) {
    tracker.Release(total_tracked);
  }
}

void PartitionedTopNState::ReportTelemetry() noexcept {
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

void PartitionedTopNState::Cleanup() noexcept {
  ReleaseInMemoryState();
  if (fallback_sort != nullptr) {
    fallback_sort->Cleanup();
  }
  ReportTelemetry();
  closed = true;
}

// =============================================================================
// PartitionedTopNSink
// =============================================================================

PartitionedTopNSink::PartitionedTopNSink(
    std::shared_ptr<PartitionedTopNState> state,
    std::vector<std::unique_ptr<PhysicalExpr>> partition_by,
    std::vector<PhysicalOrderByItem> order_by,
    std::vector<LogicalType> child_types, const ExecContext* exec_ctx)
    : state_(std::move(state)),
      partition_by_(std::move(partition_by)),
      order_by_(std::move(order_by)),
      child_types_(std::move(child_types)),
      exec_ctx_(exec_ctx),
      part_exec_(exec_ctx),
      order_exec_(exec_ctx) {
  part_vecs_.reserve(partition_by_.size());
  for (const auto& p : partition_by_) {
    if (p == nullptr) {
      part_exec_valid_ = false;
      part_exec_.ClearExpressions();
      part_vecs_.clear();
      break;
    }
    part_exec_.AddExpression(*p);
    part_vecs_.emplace_back(p->return_type, kStandardVectorSize);
  }

  order_vecs_.reserve(order_by_.size());
  for (const PhysicalOrderByItem& ob : order_by_) {
    if (ob.expr == nullptr) {
      order_exec_valid_ = false;
      order_exec_.ClearExpressions();
      order_vecs_.clear();
      break;
    }
    order_exec_.AddExpression(*ob.expr);
    order_vecs_.emplace_back(ob.expr->return_type, kStandardVectorSize);
  }

  state_->num_part_keys = partition_by_.size();
  state_->num_order_keys = order_by_.size();
  state_->num_payload = child_types_.size();

  std::vector<LogicalType> layout_types;
  layout_types.reserve(partition_by_.size() + order_by_.size() +
                       child_types_.size());
  state_->part_specs.reserve(partition_by_.size());
  state_->order_specs.reserve(order_by_.size());
  state_->combined_specs.reserve(partition_by_.size() + order_by_.size());

  for (const auto& p : partition_by_) {
    layout_types.push_back(p ? p->return_type : LogicalType{TypeId::SQL_NULL});
    const SortOrderSpec sp{.is_desc = false, .nulls_first = true};
    state_->part_specs.push_back(sp);
    state_->combined_specs.push_back(sp);
  }
  for (const auto& ob : order_by_) {
    layout_types.push_back(ob.expr ? ob.expr->return_type
                                   : LogicalType{TypeId::SQL_NULL});
    const SortOrderSpec sp{.is_desc = ob.is_desc,
                           .nulls_first = ob.nulls_first};
    state_->order_specs.push_back(sp);
    state_->combined_specs.push_back(sp);
  }
  for (const auto& ct : child_types_) {
    layout_types.push_back(ct);
  }

  state_->layout = RowLayout(std::move(layout_types));
}

std::vector<PhysicalOrderByItem> PartitionedTopNSink::BuildFallbackSortItems()
    const {
  std::vector<PhysicalOrderByItem> items;
  items.reserve(partition_by_.size() + order_by_.size());
  for (const auto& p : partition_by_) {
    items.push_back(PhysicalOrderByItem{
        p ? p->Clone() : nullptr,
        /*is_desc=*/false,
        /*nulls_first=*/true,
    });
  }
  for (const auto& ob : order_by_) {
    items.push_back(PhysicalOrderByItem{
        ob.expr ? ob.expr->Clone() : nullptr,
        ob.is_desc,
        ob.nulls_first,
    });
  }
  return items;
}

Status PartitionedTopNSink::FlushPartitionsToSortRun(SortState* dst_sort) {
  if (dst_sort == nullptr) {
    return Status::Ok();
  }

  std::vector<const PartitionedTopNState::RowEntry*> all_entries;
  for (const auto* bucket : state_->bucket_order) {
    if (bucket == nullptr) {
      continue;
    }
    for (const auto& e : bucket->rows) {
      if (e != nullptr) {
        all_entries.push_back(e.get());
      }
    }
    for (const auto& [kptr, vec] : bucket->peer_groups) {
      for (const auto& e : vec) {
        if (e != nullptr) {
          all_entries.push_back(e.get());
        }
      }
    }
  }

  if (all_entries.empty()) {
    return Status::Ok();
  }

  const FallbackRun0Less comp{&state_->layout, state_->combined_specs};
  std::vector<size_t> entry_order(all_entries.size());
  for (size_t i = 0; i < all_entries.size(); ++i) {
    entry_order[i] = i;
  }
  std::stable_sort(
      entry_order.begin(), entry_order.end(),
      [&](size_t a, size_t b) { return comp(all_entries[a], all_entries[b]); });

  SpillStream& sf = dst_sort->ActiveSpillFile();
  const uint64_t start_offset = sf.CurrentWriteOffset();
  const uint64_t start_uncompressed = sf.TotalUncompressedBytes();
  std::string rec_buf;
  rec_buf.reserve(state_->layout.row_width() + 64);

  for (size_t i = 0; i < entry_order.size(); ++i) {
    if ((i % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (Status st = state_->layout.SerializeRow(
            all_entries[entry_order[i]]->row.Data(), &rec_buf);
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
      .row_count = static_cast<uint64_t>(all_entries.size()),
      .run_id = dst_sort->next_run_id++,
  });
  dst_sort->tracker.RecordSpill(end_uncompressed - start_uncompressed,
                                end_offset - start_offset, /*runs=*/1);
  return Status::Ok();
}

Result<SinkResult> PartitionedTopNSink::TransitionToSpillFallback(
    const DataChunk& chunk, size_t trigger_row) {
  // Drop all shallow shared references into `chunk` BEFORE handing off to
  // `fallback_sink_` so upstream buffers are never pinned.
  all_vecs_.clear();
  for (Vector& v : part_vecs_) {
    v.ReleaseSharedRef();
  }
  for (Vector& v : order_vecs_) {
    v.ReleaseSharedRef();
  }

  // 1. Construct internal `SortState` (`telemetry = nullptr`) + `SortSink`
  //    ordered by `(part_keys ASC NULLS FIRST, order_keys...)`.
  state_->fallback_sort =
      std::make_shared<SortState>(exec_ctx_, /*tel=*/nullptr, /*node=*/nullptr);
  fallback_sink_ = std::make_unique<SortSink>(
      state_->fallback_sort, BuildFallbackSortItems(), child_types_, exec_ctx_);

  // 2. Gather and stable-sort ALL resident rows into `SortRun 0`.
  if (Status st = FlushPartitionsToSortRun(state_->fallback_sort.get());
      !st.ok()) {
    return st;
  }

  // 3. Release ALL partition/heap memory BEFORE feeding triggering and
  //    remaining rows to `fallback_sink_` so peak memory never doubles.
  state_->ReleaseInMemoryState();
  state_->mode = PartitionedTopNState::Mode::FALLBACK_SORT;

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

PartitionedTopNState::PartitionBucket* PartitionedTopNSink::FindOrCreateBucket(
    std::span<const Vector> part_vecs, size_t row_idx, uint64_t part_hash) {
  auto& bucket_list = state_->partitions[part_hash];
  if (state_->num_part_keys == 0) {
    if (!bucket_list.empty()) {
      return bucket_list[0].get();
    }
  } else {
    for (const auto& b : bucket_list) {
      const uint8_t* rep = BucketRepRow(*b);
      if (rep != nullptr && state_->layout.EqualCompactRowRangeToVectors(
                                rep, 0, part_vecs, row_idx)) {
        return b.get();
      }
    }
  }

  PartitionedTopNState::PeerKeyLess comp{&state_->layout, state_->num_part_keys,
                                         &state_->order_specs};
  auto bucket = std::make_unique<PartitionedTopNState::PartitionBucket>(comp);
  constexpr uint64_t kBucketOverhead =
      static_cast<uint64_t>(sizeof(PartitionedTopNState::PartitionBucket)) +
      64ULL;
  bucket->bucket_tracked_bytes = kBucketOverhead;
  state_->tracker.Reserve(kBucketOverhead);

  PartitionedTopNState::PartitionBucket* raw = bucket.get();
  bucket_list.push_back(std::move(bucket));
  state_->bucket_order.push_back(raw);
  return raw;
}

Result<SinkResult> PartitionedTopNSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PartitionedTopNSink::Consume called with null state");
  }

  if (state_->mode == PartitionedTopNState::Mode::FALLBACK_SORT) {
    return fallback_sink_->Consume(chunk);
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  if (chunk.column_count() != child_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PartitionedTopNSink::Consume: chunk column count mismatch");
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  const size_t P = state_->num_part_keys;
  const size_t O = state_->num_order_keys;
  const size_t C = state_->num_payload;
  const uint64_t K = static_cast<uint64_t>(state_->limit_k);

  // RAII guard ensures reusable `part_vecs_`, `order_vecs_`, and `all_vecs_`
  // release any shallow shared references into `chunk` on every exit path.
  struct PartTopNRefGuard {
    std::vector<Vector>* part_vecs;
    std::vector<Vector>* order_vecs;
    std::vector<Vector>* all_vecs;
    ~PartTopNRefGuard() noexcept {
      all_vecs->clear();
      for (Vector& v : *part_vecs) {
        v.ReleaseSharedRef();
      }
      for (Vector& v : *order_vecs) {
        v.ReleaseSharedRef();
      }
    }
  } ref_guard{&part_vecs_, &order_vecs_, &all_vecs_};

  if (P > 0 && (!part_exec_valid_ || part_exec_.expression_count() != P)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PartitionedTopNSink::Consume encountered null partition_by expr");
  }
  if (O > 0 && (!order_exec_valid_ || order_exec_.expression_count() != O)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PartitionedTopNSink::Consume encountered null order_by expr");
  }

  // Evaluate all partition_by and order_by key expressions once per chunk.
  all_vecs_.clear();
  all_vecs_.reserve(P + O + C);

  for (size_t i = 0; i < P; ++i) {
    if (Status st = part_exec_.EvaluateExpression(i, chunk, &part_vecs_[i]);
        !st.ok()) {
      return st;
    }
    all_vecs_.push_back(part_vecs_[i]);
  }

  for (size_t i = 0; i < O; ++i) {
    if (Status st = order_exec_.EvaluateExpression(i, chunk, &order_vecs_[i]);
        !st.ok()) {
      return st;
    }
    all_vecs_.push_back(order_vecs_[i]);
  }

  for (size_t i = 0; i < C; ++i) {
    all_vecs_.push_back(chunk.data(i));
  }

  const std::span<const Vector> all_vecs(all_vecs_);
  const std::span<const Vector> part_vecs(all_vecs_.data(), P);
  const std::span<const Vector> order_vecs(all_vecs_.data() + P, O);
  const bool can_spill = (exec_ctx_ != nullptr &&
                          !exec_ctx_->config.effective_spill_dir().empty());

  const RowNumberMaxHeapLess heap_comp{&state_->layout, P, state_->order_specs};

  for (size_t r = 0; r < row_count; ++r) {
    if ((r % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const uint64_t part_hash =
        (P == 0) ? 0ULL
                 : state_->layout.HashVectorTuple(part_vecs, r, /*seed=*/0,
                                                  &jsonb_hash_scratch_);

    // Look up existing bucket first so fast-reject avoids allocating a new
    // bucket or packing the incoming row.
    PartitionedTopNState::PartitionBucket* bucket = nullptr;
    if (auto it = state_->partitions.find(part_hash);
        it != state_->partitions.end()) {
      if (P == 0) {
        if (!it->second.empty()) {
          bucket = it->second[0].get();
        }
      } else {
        for (const auto& b : it->second) {
          const uint8_t* rep = BucketRepRow(*b);
          if (rep != nullptr && state_->layout.EqualCompactRowRangeToVectors(
                                    rep, 0, part_vecs, r)) {
            bucket = b.get();
            break;
          }
        }
      }
    }

    // -------------------------------------------------------------------------
    // Case 1: ROW_NUMBER
    // -------------------------------------------------------------------------
    if (state_->func_kind == PartitionedTopNFunc::ROW_NUMBER) {
      if (O == 0) {
        // Empty ORDER BY: keep strictly the first K rows per partition.
        if (bucket != nullptr && bucket->rows.size() >= K) {
          continue;
        }
        auto entry = std::make_unique<PartitionedTopNState::RowEntry>();
        state_->layout.PackVectorTupleToBuffer(all_vecs, r, &entry->row);
        const uint64_t need_bytes = ComputeEntryTrackedBytes(entry->row);
        if (can_spill && state_->tracker.ShouldSpill(need_bytes)) {
          entry.reset();
          return TransitionToSpillFallback(chunk, r);
        }
        state_->tracker.Reserve(need_bytes);
        entry->seq = state_->next_seq++;
        entry->tracked_bytes = need_bytes;

        if (bucket == nullptr) {
          bucket = FindOrCreateBucket(part_vecs, r, part_hash);
        }
        bucket->rows.push_back(std::move(entry));
        ++bucket->total_rows;
        continue;
      }

      // Non-empty ORDER BY: bounded max-heap of size <= K.
      if (bucket != nullptr && bucket->rows.size() >= K) {
        const int cmp = state_->layout.CompareVectorsToCompactRow(
            order_vecs, r, bucket->rows.front()->row.Data(),
            state_->order_specs, /*col_offset=*/P);
        if (cmp >= 0) {
          // Incoming row is worse than or ties `heap.front()` (with larger seq).
          continue;
        }

        auto replacement = std::make_unique<PartitionedTopNState::RowEntry>();
        state_->layout.PackVectorTupleToBuffer(all_vecs, r, &replacement->row);
        const uint64_t new_bytes = ComputeEntryTrackedBytes(replacement->row);
        const uint64_t old_bytes = bucket->rows.front()->tracked_bytes;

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

        std::pop_heap(bucket->rows.begin(), bucket->rows.end(), heap_comp);
        bucket->rows.back() = std::move(replacement);
        std::push_heap(bucket->rows.begin(), bucket->rows.end(), heap_comp);
        continue;
      }

      auto entry = std::make_unique<PartitionedTopNState::RowEntry>();
      state_->layout.PackVectorTupleToBuffer(all_vecs, r, &entry->row);
      const uint64_t need_bytes = ComputeEntryTrackedBytes(entry->row);
      if (can_spill && state_->tracker.ShouldSpill(need_bytes)) {
        entry.reset();
        return TransitionToSpillFallback(chunk, r);
      }
      state_->tracker.Reserve(need_bytes);
      entry->seq = state_->next_seq++;
      entry->tracked_bytes = need_bytes;

      if (bucket == nullptr) {
        bucket = FindOrCreateBucket(part_vecs, r, part_hash);
      }
      bucket->rows.push_back(std::move(entry));
      std::push_heap(bucket->rows.begin(), bucket->rows.end(), heap_comp);
      ++bucket->total_rows;
      continue;
    }

    // -------------------------------------------------------------------------
    // Case 2: RANK & DENSE_RANK
    // -------------------------------------------------------------------------
    if (O == 0) {
      // Empty ORDER BY: every row in the partition is a rank-1 peer (`1 <= K`),
      // so retain all rows (spilling to `SortState` if `work_mem` exceeded).
      auto entry = std::make_unique<PartitionedTopNState::RowEntry>();
      state_->layout.PackVectorTupleToBuffer(all_vecs, r, &entry->row);
      const uint64_t need_bytes = ComputeEntryTrackedBytes(entry->row);
      if (can_spill && state_->tracker.ShouldSpill(need_bytes)) {
        entry.reset();
        return TransitionToSpillFallback(chunk, r);
      }
      state_->tracker.Reserve(need_bytes);
      entry->seq = state_->next_seq++;
      entry->tracked_bytes = need_bytes;

      if (bucket == nullptr) {
        bucket = FindOrCreateBucket(part_vecs, r, part_hash);
      }
      bucket->rows.push_back(std::move(entry));
      ++bucket->total_rows;
      continue;
    }

    // Non-empty ORDER BY: fast-reject strictly worse than worst peer group.
    // NEVER fast-reject `cmp_worst == 0` (ties at the boundary MUST be kept!).
    if (bucket != nullptr && !bucket->peer_groups.empty()) {
      const bool at_capacity =
          (state_->func_kind == PartitionedTopNFunc::RANK)
              ? (bucket->total_rows >= K)
              : (static_cast<uint64_t>(bucket->peer_groups.size()) >= K);
      if (at_capacity) {
        auto worst_it = std::prev(bucket->peer_groups.end());
        const int cmp_worst = state_->layout.CompareVectorsToCompactRow(
            order_vecs, r, worst_it->first, state_->order_specs,
            /*col_offset=*/P);
        if (cmp_worst > 0) {
          continue;
        }
      }
    }

    auto entry = std::make_unique<PartitionedTopNState::RowEntry>();
    state_->layout.PackVectorTupleToBuffer(all_vecs, r, &entry->row);
    const uint64_t need_bytes = ComputeEntryTrackedBytes(entry->row);
    if (can_spill && state_->tracker.ShouldSpill(need_bytes)) {
      entry.reset();
      return TransitionToSpillFallback(chunk, r);
    }
    state_->tracker.Reserve(need_bytes);
    entry->seq = state_->next_seq++;
    entry->tracked_bytes = need_bytes;

    if (bucket == nullptr) {
      bucket = FindOrCreateBucket(part_vecs, r, part_hash);
    }

    const uint8_t* key_ptr = entry->row.Data();
    auto grp_it = bucket->peer_groups.find(key_ptr);
    if (grp_it != bucket->peer_groups.end()) {
      grp_it->second.push_back(std::move(entry));
    } else {
      std::vector<std::unique_ptr<PartitionedTopNState::RowEntry>> vec;
      vec.push_back(std::move(entry));
      bucket->peer_groups.emplace(key_ptr, std::move(vec));
    }
    ++bucket->total_rows;

    // Exact eviction preserving every peer at rank <= K.
    if (state_->func_kind == PartitionedTopNFunc::RANK) {
      while (bucket->peer_groups.size() > 1) {
        auto worst_it = std::prev(bucket->peer_groups.end());
        const uint64_t rows_before_worst =
            bucket->total_rows - static_cast<uint64_t>(worst_it->second.size());
        if (rows_before_worst >= K) {
          for (const auto& ev : worst_it->second) {
            state_->tracker.Release(ev->tracked_bytes);
          }
          bucket->total_rows = rows_before_worst;
          bucket->peer_groups.erase(worst_it);
        } else {
          break;
        }
      }
    } else {
      // DENSE_RANK: keep at most K distinct peer groups.
      while (static_cast<uint64_t>(bucket->peer_groups.size()) > K) {
        auto worst_it = std::prev(bucket->peer_groups.end());
        for (const auto& ev : worst_it->second) {
          state_->tracker.Release(ev->tracked_bytes);
        }
        bucket->total_rows -= static_cast<uint64_t>(worst_it->second.size());
        bucket->peer_groups.erase(worst_it);
      }
    }
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status PartitionedTopNSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PartitionedTopNSink::Finalize called with null state");
  }

  if (state_->mode == PartitionedTopNState::Mode::FALLBACK_SORT) {
    if (Status st = fallback_sink_->Finalize(); !st.ok()) {
      return st;
    }
    state_->finalized = true;
    state_->ReportTelemetry();
    return Status::Ok();
  }

  // Finalize in-memory partitions into `state_->finalized_rows` (moving
  // `RowEntry` ownership without double-tracking memory, and releasing bucket
  // overhead immediately).
  const size_t P = state_->num_part_keys;
  const size_t O = state_->num_order_keys;
  const RowNumberAscLess asc_comp{&state_->layout, P, state_->order_specs};

  uint64_t released_bucket_bytes = 0;

  for (auto* bucket : state_->bucket_order) {
    if (bucket == nullptr) {
      continue;
    }
    released_bucket_bytes += bucket->bucket_tracked_bytes;
    bucket->bucket_tracked_bytes = 0;

    if (state_->func_kind == PartitionedTopNFunc::ROW_NUMBER) {
      if (O > 0) {
        std::sort(bucket->rows.begin(), bucket->rows.end(), asc_comp);
      }
      int64_t rank = 1;
      for (auto& e : bucket->rows) {
        state_->finalized_rows.push_back(
            PartitionedTopNState::EmittedRow{std::move(e), rank++});
      }
      bucket->rows.clear();
    } else if (O == 0) {
      for (auto& e : bucket->rows) {
        state_->finalized_rows.push_back(
            PartitionedTopNState::EmittedRow{std::move(e), /*rank=*/1});
      }
      bucket->rows.clear();
    } else {
      int64_t pos = 0;
      int64_t dense = 1;
      for (auto& [kptr, vec] : bucket->peer_groups) {
        const int64_t group_rank =
            (state_->func_kind == PartitionedTopNFunc::RANK) ? (pos + 1)
                                                             : dense;
        for (auto& e : vec) {
          state_->finalized_rows.push_back(
              PartitionedTopNState::EmittedRow{std::move(e), group_rank});
          ++pos;
        }
        ++dense;
      }
      bucket->peer_groups.clear();
    }
  }

  state_->partitions.clear();
  state_->bucket_order.clear();
  std::vector<PartitionedTopNState::PartitionBucket*>().swap(
      state_->bucket_order);

  if (released_bucket_bytes > 0) {
    state_->tracker.Release(released_bucket_bytes);
  }

  state_->finalized_cursor = 0;
  state_->finalized = true;
  state_->ReportTelemetry();
  return Status::Ok();
}

// =============================================================================
// PartitionedTopNSource
// =============================================================================

PartitionedTopNSource::PartitionedTopNSource(
    std::shared_ptr<PartitionedTopNState> state,
    std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

Status PartitionedTopNSource::ProcessFallbackRow(const uint8_t* cur_row,
                                                 DataChunk* chunk,
                                                 size_t* out_rows) {
  const SortState& ss = *state_->fallback_sort;
  const RowLayout& layout = ss.layout;
  const size_t P = state_->num_part_keys;
  const size_t O = state_->num_order_keys;
  const size_t C = state_->num_payload;
  const int64_t K = state_->limit_k;

  auto save_prev = [&]() -> Status {
    if (Status st = layout.SerializeRow(cur_row, &prev_serialize_scratch_);
        !st.ok()) {
      return st;
    }
    if (Status st =
            layout.DeserializeRowToBuffer(prev_serialize_scratch_, &prev_row_);
        !st.ok()) {
      return st;
    }
    has_prev_ = true;
    return Status::Ok();
  };

  const bool new_part =
      !has_prev_ ||
      (P > 0 && !layout.EqualCompactRowRanges(prev_row_.Data(), cur_row, 0, P));

  if (new_part) {
    row_in_part_ = 1;
    current_rank_ = 1;
    part_exhausted_ = false;
    if (Status st = save_prev(); !st.ok()) {
      return st;
    }
  } else {
    if (part_exhausted_) {
      return Status::Ok();
    }
    ++row_in_part_;
    if (state_->func_kind == PartitionedTopNFunc::ROW_NUMBER) {
      current_rank_ = row_in_part_;
      if (current_rank_ > K) {
        part_exhausted_ = true;
        return Status::Ok();
      }
    } else {
      const bool same_order = (O == 0) || layout.EqualCompactRowRanges(
                                              prev_row_.Data(), cur_row, P, O);
      if (!same_order) {
        if (state_->func_kind == PartitionedTopNFunc::RANK) {
          current_rank_ = row_in_part_;
        } else {
          ++current_rank_;
        }
        if (current_rank_ > K) {
          part_exhausted_ = true;
          return Status::Ok();
        }
        if (Status st = save_prev(); !st.ok()) {
          return st;
        }
      }
    }
  }

  // Emit `[child_payload..., current_rank_]` into `chunk` at `*out_rows`.
  layout.WriteCompactRowToChunk(cur_row, P + O, C, chunk, *out_rows);
  chunk->data(C).SetInt8(*out_rows, current_rank_);
  ++(*out_rows);
  return Status::Ok();
}

Result<SourceResult> PartitionedTopNSource::GetData(DataChunk* chunk) {
  if (state_ == nullptr || !state_->finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PartitionedTopNSource::GetData called with unfinalized state");
  }
  if (chunk == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PartitionedTopNSource::GetData called with null chunk");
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

  // ---------------------------------------------------------------------------
  // Path 1: In-Memory Finalized Rows
  // ---------------------------------------------------------------------------
  if (state_->mode == PartitionedTopNState::Mode::IN_MEMORY) {
    if (state_->finalized_cursor >= state_->finalized_rows.size()) {
      state_->Cleanup();
      return SourceResult::FINISHED;
    }

    const size_t P = state_->num_part_keys;
    const size_t O = state_->num_order_keys;
    const size_t C = state_->num_payload;
    const size_t remaining =
        state_->finalized_rows.size() - state_->finalized_cursor;
    const size_t batch = std::min<size_t>(remaining, kStandardVectorSize);

    Vector& rank_vec = chunk->data(C);

    for (size_t i = 0; i < batch; ++i) {
      const auto& emitted =
          state_->finalized_rows[state_->finalized_cursor + i];
      state_->layout.WriteCompactRowToChunk(emitted.entry->row.Data(), P + O, C,
                                            chunk, i);
      rank_vec.SetInt8(i, emitted.rank);
    }

    chunk->SetCardinality(batch);
    state_->finalized_cursor += batch;

    if (state_->finalized_cursor >= state_->finalized_rows.size()) {
      state_->Cleanup();
    }
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  // ---------------------------------------------------------------------------
  // Path 2: Spill Fallback (`SortState` in-memory perm or K-way merge heap)
  // ---------------------------------------------------------------------------
  SortState& ss = *state_->fallback_sort;
  size_t out_rows = 0;

  if (ss.runs.empty()) {
    while (out_rows < kStandardVectorSize &&
           fallback_in_mem_cursor_ < ss.sorted_perm.size()) {
      const uint64_t row_id = ss.sorted_perm[fallback_in_mem_cursor_++];
      const uint8_t* row_ptr = ss.in_mem_tuples->RowPtr(row_id);
      if (Status st = ProcessFallbackRow(row_ptr, chunk, &out_rows); !st.ok()) {
        state_->Cleanup();
        return st;
      }
    }

    if (out_rows == 0) {
      state_->Cleanup();
      return SourceResult::FINISHED;
    }
    chunk->SetCardinality(out_rows);
    if (fallback_in_mem_cursor_ >= ss.sorted_perm.size()) {
      state_->Cleanup();
    }
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  // External K-way min-heap merge path over spilled `SortRun`s.
  const MergeHeapGreater comp{&ss.layout, ss.order_specs, &ss.merge_cursors};
  while (out_rows < kStandardVectorSize && !ss.merge_heap.empty()) {
    std::pop_heap(ss.merge_heap.begin(), ss.merge_heap.end(), comp);
    const size_t slot = ss.merge_heap.back();
    ss.merge_heap.pop_back();

    SortState::MergeCursor& cur = *ss.merge_cursors[slot];
    if (Status st = ProcessFallbackRow(cur.current.Data(), chunk, &out_rows);
        !st.ok()) {
      state_->Cleanup();
      return st;
    }

    cur.reader.Next();
    if (!cur.reader.status().ok()) {
      Status err = cur.reader.status();
      state_->Cleanup();
      return err;
    }
    if (cur.reader.Valid()) {
      if (Status st = ss.layout.DeserializeRowToBuffer(cur.reader.Payload(),
                                                       &cur.current);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      ++cur.seq_in_run;
      ss.merge_heap.push_back(slot);
      std::push_heap(ss.merge_heap.begin(), ss.merge_heap.end(), comp);
    }
  }

  if (out_rows == 0) {
    state_->Cleanup();
    return SourceResult::FINISHED;
  }
  chunk->SetCardinality(out_rows);
  if (ss.merge_heap.empty()) {
    state_->Cleanup();
  }
  return SourceResult::HAVE_MORE_OUTPUT;
}

void PartitionedTopNSource::Close() noexcept {
  if (state_ != nullptr) {
    state_->Cleanup();
  }
}

// =============================================================================
// StreamingPartitionedTopNOp (O(1)-RAM Pre-Sorted Mode)
// =============================================================================

StreamingPartitionedTopNOp::StreamingPartitionedTopNOp(
    PartitionedTopNFunc func_kind, int64_t limit_k,
    std::vector<std::unique_ptr<PhysicalExpr>> partition_by,
    std::vector<PhysicalOrderByItem> order_by,
    std::vector<LogicalType> child_types, std::vector<LogicalType> output_types,
    const ExecContext* exec_ctx)
    : func_kind_(func_kind),
      limit_k_(limit_k),
      partition_by_(std::move(partition_by)),
      order_by_(std::move(order_by)),
      child_types_(std::move(child_types)),
      output_types_(std::move(output_types)),
      exec_ctx_(exec_ctx),
      part_exec_(exec_ctx),
      order_exec_(exec_ctx) {
  std::vector<LogicalType> part_types;
  part_types.reserve(partition_by_.size());
  part_vecs_.reserve(partition_by_.size());
  for (const auto& p : partition_by_) {
    if (p == nullptr) {
      part_exec_valid_ = false;
      part_exec_.ClearExpressions();
      part_vecs_.clear();
      break;
    }
    part_exec_.AddExpression(*p);
    part_vecs_.emplace_back(p->return_type, kStandardVectorSize);
    part_types.push_back(p->return_type);
  }
  if (!part_types.empty()) {
    part_layout_ = RowLayout(std::move(part_types));
  }

  std::vector<LogicalType> order_types;
  order_types.reserve(order_by_.size());
  order_vecs_.reserve(order_by_.size());
  for (const PhysicalOrderByItem& ob : order_by_) {
    if (ob.expr == nullptr) {
      order_exec_valid_ = false;
      order_exec_.ClearExpressions();
      order_vecs_.clear();
      break;
    }
    order_exec_.AddExpression(*ob.expr);
    order_vecs_.emplace_back(ob.expr->return_type, kStandardVectorSize);
    order_types.push_back(ob.expr->return_type);
  }
  if (!order_types.empty()) {
    order_layout_ = RowLayout(std::move(order_types));
  }
}

void StreamingPartitionedTopNOp::Close() noexcept {
  has_prev_ = false;
  part_exhausted_ = false;
  row_in_part_ = 0;
  current_rank_ = 0;
  for (Vector& v : part_vecs_) {
    v.ReleaseSharedRef();
  }
  for (Vector& v : order_vecs_) {
    v.ReleaseSharedRef();
  }
}

Result<OperatorResult> StreamingPartitionedTopNOp::Execute(
    const DataChunk& input, DataChunk* output) {
  if (output == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "StreamingPartitionedTopNOp::Execute called with null output");
  }

  const size_t row_count = input.size();
  if (limit_k_ <= 0) {
    output->Reset();
    output->SetCardinality(0);
    return OperatorResult::FINISHED;
  }

  if (row_count == 0) {
    output->Reset();
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      return st;
    }
  }

  const size_t P = partition_by_.size();
  const size_t O = order_by_.size();
  const size_t C = child_types_.size();

  if (input.column_count() != C || output_types_.size() != C + 1) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "StreamingPartitionedTopNOp::Execute: chunk column count mismatch");
  }

  if (P == 0 && part_exhausted_) {
    output->Reset();
    output->SetCardinality(0);
    return OperatorResult::FINISHED;
  }

  if (P > 0 && (!part_exec_valid_ || part_exec_.expression_count() != P)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "StreamingPartitionedTopNOp::Execute encountered null partition_by "
        "expr");
  }
  if (O > 0 && (!order_exec_valid_ || order_exec_.expression_count() != O)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "StreamingPartitionedTopNOp::Execute encountered null order_by expr");
  }

  // RAII guard ensures reusable `part_vecs_` and `order_vecs_` release any
  // shallow shared references into `input` on every exit path.
  struct StreamRefGuard {
    std::vector<Vector>* part_vecs;
    std::vector<Vector>* order_vecs;
    ~StreamRefGuard() noexcept {
      for (Vector& v : *part_vecs) {
        v.ReleaseSharedRef();
      }
      for (Vector& v : *order_vecs) {
        v.ReleaseSharedRef();
      }
    }
  } ref_guard{&part_vecs_, &order_vecs_};

  for (size_t i = 0; i < P; ++i) {
    if (Status st = part_exec_.EvaluateExpression(i, input, &part_vecs_[i]);
        !st.ok()) {
      return st;
    }
  }
  for (size_t i = 0; i < O; ++i) {
    if (Status st = order_exec_.EvaluateExpression(i, input, &order_vecs_[i]);
        !st.ok()) {
      return st;
    }
  }

  SelectionVector sel;
  sel.reserve(row_count);
  std::vector<int64_t> ranks;
  ranks.reserve(row_count);

  const std::span<const Vector> part_span(part_vecs_);
  const std::span<const Vector> order_span(order_vecs_);

  for (size_t r = 0; r < row_count; ++r) {
    // SQL window partition equality treats NULL == NULL (`IS NOT DISTINCT
    // FROM`), matching `RowLayout::EqualCompactRowRangeToVectors`.
    const bool new_part =
        !has_prev_ || (P > 0 && !part_layout_.EqualCompactRowRangeToVectors(
                                    prev_part_key_.Data(), 0, part_span, r));

    if (new_part) {
      has_prev_ = true;
      row_in_part_ = 1;
      current_rank_ = 1;
      part_exhausted_ = false;
      if (P > 0) {
        part_layout_.PackVectorTupleToBuffer(part_span, r, &prev_part_key_);
      }
      if (O > 0 && func_kind_ != PartitionedTopNFunc::ROW_NUMBER) {
        order_layout_.PackVectorTupleToBuffer(order_span, r, &prev_order_key_);
      }
      sel.indices.push_back(static_cast<uint32_t>(r));
      ranks.push_back(1);
      continue;
    }

    if (part_exhausted_) {
      if (P == 0) {
        break;
      }
      continue;
    }

    ++row_in_part_;
    if (func_kind_ == PartitionedTopNFunc::ROW_NUMBER) {
      current_rank_ = row_in_part_;
      if (current_rank_ > limit_k_) {
        part_exhausted_ = true;
        if (P == 0) {
          break;
        }
        continue;
      }
    } else {
      // `RANK` and `DENSE_RANK` treat peer rows with identical order keys
      // (including NULL == NULL) as sharing the same rank.
      const bool same_order =
          (O == 0) || order_layout_.EqualCompactRowRangeToVectors(
                          prev_order_key_.Data(), 0, order_span, r);
      if (!same_order) {
        if (func_kind_ == PartitionedTopNFunc::RANK) {
          current_rank_ = row_in_part_;
        } else {
          ++current_rank_;
        }
        if (current_rank_ > limit_k_) {
          part_exhausted_ = true;
          if (P == 0) {
            break;
          }
          continue;
        }
        if (O > 0) {
          order_layout_.PackVectorTupleToBuffer(order_span, r,
                                                &prev_order_key_);
        }
      }
    }

    sel.indices.push_back(static_cast<uint32_t>(r));
    ranks.push_back(current_rank_);
  }

  const size_t kept_count = sel.size();
  if (output->column_count() != C + 1 || output->capacity() < kept_count) {
    output->Initialize(output_types_,
                       std::max(kept_count, kStandardVectorSize));
  } else {
    output->Reset();
  }

  if (kept_count == 0) {
    output->SetCardinality(0);
    return (P == 0 && part_exhausted_) ? OperatorResult::FINISHED
                                       : OperatorResult::NEED_MORE_INPUT;
  }

  if (kept_count == row_count) {
    for (size_t c = 0; c < C; ++c) {
      output->data(c).Reference(input.data(c));
    }
  } else {
    for (size_t c = 0; c < C; ++c) {
      output->data(c).ReferenceAndSlice(input.data(c), sel, kept_count);
    }
  }

  for (size_t i = 0; i < kept_count; ++i) {
    output->data(C).SetInt8(i, ranks[i]);
  }
  output->SetCardinality(kept_count);

  return (P == 0 && part_exhausted_) ? OperatorResult::FINISHED
                                     : OperatorResult::NEED_MORE_INPUT;
}

}  // namespace rocksql
