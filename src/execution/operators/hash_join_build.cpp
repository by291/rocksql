// =============================================================================
// execution/operators/hash_join_build.cpp — Hash Join State & Build Phase
// =============================================================================
//
// Implements `HashJoinState` lifecycle/memory-management helpers and
// `HashJoinBuildSink` serial and parallel (16-way radix) build execution:
//   - `HashJoinState`: layout initialization, atomic `build_matched` bitmap
//     allocation, auxiliary memory tracking, column-major build gather,
//     deterministic cleanup, and serial worker-state combination.
//   - `HashJoinBuildSink`: vectorized build key evaluation, FIFO duplicate-key
//     hash table insertion, mid-build spill transition into single-fd
//     `PartitionedSpillWriter` (16 partitions + `null_key_build_writer`),
//     incremental Runtime Filter construction & publication, and parallel
//     16-partition radix combine/finalize (`CombineAndFinalizeTypedParallel`)
//     with O(1) zero-copy `SpillPartitionHandle` combine.
// =============================================================================

#include "execution/operators/hash_join_internal.hpp"

#include "common/obs/flight_recorder.hpp"
#include "common/obs/logging.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "execution/pipeline.hpp"
#include "runtime/cooperative_scheduler.hpp"

namespace rocksql {

using hash_join_detail::CloneJoinWorkerMetadata;
using hash_join_detail::CompactBuildRowHasDisqualifiedNullKey;
using hash_join_detail::ContainsBuildKeyCompact;
using hash_join_detail::ContainsBuildKeyInVectors;
using hash_join_detail::EnsureBuildPartHandleSlots;
using hash_join_detail::EnsureBuildSpillWriters;
using hash_join_detail::EvaluateKeyExpressions;
using hash_join_detail::FeedCompactRowToIncrementalRf;
using hash_join_detail::FeedVectorRowToIncrementalRf;
using hash_join_detail::HashSeedForDepth;
using hash_join_detail::InitKeyExecutorAndBuffers;
using hash_join_detail::InsertUniqueBuildKeyBucket;
using hash_join_detail::kCancelCheckStride;
using hash_join_detail::KeyAndCombinedRefGuard;
using hash_join_detail::LinkBuildRowInChain;
using hash_join_detail::LinkBuildRowInHt;
using hash_join_detail::MakeRuntimeFilterState;
using hash_join_detail::PartitionOfHash;
using hash_join_detail::RowHasDisqualifiedNullKey;

namespace {

// Stride mask for periodic `ShouldSpill` checks on non-growing build row
// appends (every 256 rows) so concurrent external memory pressure is still
// detected promptly without polling `RootMemoryPool` on every row.
constexpr uint64_t kJoinSpillCheckStrideMask = 255u;

// Default cap (16 MiB) for bounded hash-table pre-sizing when `work_mem == 0`
// (unlimited) and no global query memory cap applies.
constexpr uint64_t kDefaultMaxPreSizeHtBytes = 16ULL * 1024ULL * 1024ULL;

// Hard cap on optimizer-estimated initial hash-table pre-size entries so a
// wildly overestimated build cardinality never over-allocates upfront RAM.
constexpr size_t kMaxEstimatedPreSizeEntries = 65536u;

// Computes the safe byte ceiling for `LinearProbingHashTable::ReserveBounded`:
//   - When `work_mem > 0`: `EffectiveWorkMemBytes() / 4` (leaving 3/4 of
//     budget for `build_tuples`, `key_buckets`, and `next_in_chain`).
//   - When `work_mem == 0` (unlimited): `kDefaultMaxPreSizeHtBytes` (16 MiB).
//   - Always clamped to `Root()->MaxQueryMemoryBytes() / 4` when a global
//     query memory limit is active.
[[nodiscard]] inline uint64_t ComputeBoundedHtBudgetBytes(
    const OperatorMemoryPool& tracker) noexcept {
  uint64_t budget = (tracker.WorkMemBytes() > 0u)
                        ? (tracker.EffectiveWorkMemBytes() / 4u)
                        : kDefaultMaxPreSizeHtBytes;
  if (tracker.Root() != nullptr && tracker.Root()->MaxQueryMemoryBytes() > 0u) {
    budget = std::min(budget, tracker.Root()->MaxQueryMemoryBytes() / 4u);
  }
  return budget;
}

// Returns the exact byte allocation that
// `LinearProbingHashTable::ReserveBounded(expected_entries, max_bytes)` will
// perform on an empty table (`0` when `ReserveBounded` would be a no-op).
[[nodiscard]] inline uint64_t PlannedReserveBoundedBytes(
    size_t expected_entries, uint64_t max_bytes) noexcept {
  constexpr size_t kInitCap = LinearProbingHashTable::kInitialCapacity;
  if (expected_entries == 0u ||
      max_bytes < LinearProbingHashTable::BytesForCapacity(kInitCap)) {
    return 0u;
  }

  constexpr size_t kMaxSafeCap = static_cast<size_t>(
      (std::numeric_limits<uint64_t>::max() -
       LinearProbingHashTable::kGroupWidth) /
      (sizeof(uint8_t) + sizeof(LinearProbingHashTable::Slot)));

  size_t target_cap = kInitCap;
  while (target_cap <= (kMaxSafeCap >> 1) &&
         expected_entries >
             (target_cap / 10u) * 7u + ((target_cap % 10u) * 7u) / 10u) {
    const size_t next_cap = target_cap * 2u;
    if (LinearProbingHashTable::BytesForCapacity(next_cap) > max_bytes) {
      break;
    }
    target_cap = next_cap;
  }
  return LinearProbingHashTable::BytesForCapacity(target_cap);
}

// Computes the worst-case incremental RAM growth required to append one new
// build row into `state`: `build_ht` table doubling + next `build_tuples`
// `DataBlock` + `next_in_chain` capacity doubling + `key_buckets` capacity
// doubling.
[[nodiscard]] inline uint64_t NextJoinBuildGrowthBytes(
    const HashJoinState& state) noexcept {
  const uint64_t tuple_block_growth =
      (state.build_tuples != nullptr)
          ? state.build_tuples->NextDataBlockGrowthBytes()
          : 0u;
  const uint64_t chain_growth =
      (state.next_in_chain.size() == state.next_in_chain.capacity())
          ? std::max<uint64_t>(state.next_in_chain.capacity(), 1u) *
                sizeof(uint64_t)
          : 0u;
  const uint64_t bucket_growth =
      (state.key_buckets.size() == state.key_buckets.capacity())
          ? std::max<uint64_t>(state.key_buckets.capacity(), 1u) *
                sizeof(HashJoinState::KeyBucket)
          : 0u;
  return state.build_ht.NextGrowthBytes() + tuple_block_growth + chain_growth +
         bucket_growth;
}

}  // namespace

// =============================================================================
// HashJoinState Lifecycle & Memory Tracking
// =============================================================================

HashJoinState::HashJoinState(const ExecContext* ctx,
                             detail::PipelineTelemetryTable* tel,
                             const PhysicalPlanNode* node,
                             uint64_t work_mem_override)
    : tracker(MakeOperatorPool(
          ctx,
          (work_mem_override > 0)
              ? work_mem_override
              : ((ctx != nullptr) ? ctx->config.work_mem_bytes
                                  : kDefaultWorkMemBytes),
          ((work_mem_override > 0)
               ? work_mem_override
               : ((ctx != nullptr) ? ctx->config.work_mem_bytes
                                   : kDefaultWorkMemBytes)) > 0)),
      spill_scratch_pool(MakeOperatorPool(ctx, /*work_mem_bytes=*/0,
                                          /*is_spillable=*/false)),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      spill_dir((ctx != nullptr)
                    ? std::string(ctx->config.effective_spill_dir())
                    : std::string{}),
      build_ht(&tracker) {}

HashJoinState::~HashJoinState() noexcept {
  Cleanup();
}

void HashJoinState::InitLayouts(std::vector<LogicalType> key_col_types) {
  if (layouts_initialized) {
    return;
  }

  key_types = std::move(key_col_types);
  key_layout = RowLayout(key_types);

  std::vector<LogicalType> b_types;
  b_types.reserve(key_types.size() + build_types.size());
  b_types.insert(b_types.end(), key_types.begin(), key_types.end());
  b_types.insert(b_types.end(), build_types.begin(), build_types.end());
  build_layout = RowLayout(std::move(b_types));

  std::vector<LogicalType> p_types;
  p_types.reserve(key_types.size() + probe_types.size());
  p_types.insert(p_types.end(), key_types.begin(), key_types.end());
  p_types.insert(p_types.end(), probe_types.begin(), probe_types.end());
  probe_layout = RowLayout(std::move(p_types));

  build_tuples = std::make_unique<TupleDataCollection>(build_layout, &tracker);
  layouts_initialized = true;
}

void HashJoinState::InitResidualChunkFor(DataChunk* target_cand_chunk) const {
  if (target_cand_chunk == nullptr ||
      (residual_condition == nullptr && mark_test_expr == nullptr) ||
      target_cand_chunk->capacity() > 0) {
    return;
  }

  if (join_type == JoinType::SEMI || join_type == JoinType::ANTI ||
      join_type == JoinType::MARK) {
    // SEMI/ANTI/MARK `output_types` omits inner table columns, whereas
    // `residual_condition` (and `mark_test_expr`) always evaluates against
    // logical `left || right`: `[probe_cols..., build_cols...]` when right is
    // Build (`!output_build_first`), or `[build_cols..., probe_cols...]` when
    // left is Build (`output_build_first`, i.e., `RIGHT_SEMI`/`RIGHT_ANTI`).
    std::vector<LogicalType> cand_types;
    cand_types.reserve(probe_types.size() + build_types.size());
    if (output_build_first) {
      cand_types.insert(cand_types.end(), build_types.begin(),
                        build_types.end());
      cand_types.insert(cand_types.end(), probe_types.begin(),
                        probe_types.end());
    } else {
      cand_types.insert(cand_types.end(), probe_types.begin(),
                        probe_types.end());
      cand_types.insert(cand_types.end(), build_types.begin(),
                        build_types.end());
    }
    target_cand_chunk->Initialize(cand_types, kStandardVectorSize);
  } else {
    target_cand_chunk->Initialize(output_types, kStandardVectorSize);
  }
}

void HashJoinState::InitResidualChunk() {
  InitResidualChunkFor(&spilled_probe_local.cand_chunk);
}

void HashJoinState::AllocateBuildMatched(size_t count) {
  if (count == 0) {
    build_matched.reset();
    build_matched_count = 0;
    SyncAuxTrackedBytes();
    return;
  }

  build_matched = std::make_unique<std::atomic<uint8_t>[]>(count);
  for (size_t i = 0; i < count; ++i) {
    build_matched[i].store(0, std::memory_order_relaxed);
  }
  build_matched_count = count;
  SyncAuxTrackedBytes();
}

void HashJoinState::SyncAuxTrackedBytes() noexcept {
  const uint64_t new_bytes =
      static_cast<uint64_t>(key_buckets.capacity()) * sizeof(KeyBucket) +
      static_cast<uint64_t>(next_in_chain.capacity()) * sizeof(uint64_t) +
      static_cast<uint64_t>(build_matched_count) * sizeof(std::atomic<uint8_t>);

  if (new_bytes > tracked_aux_bytes) {
    tracker.Reserve(new_bytes - tracked_aux_bytes);
  } else if (new_bytes < tracked_aux_bytes) {
    tracker.Release(tracked_aux_bytes - new_bytes);
  }
  tracked_aux_bytes = new_bytes;
}

void HashJoinState::GatherBuildColumns(
    std::span<const uint64_t> row_ids, size_t src_col_offset, size_t col_count,
    DataChunk* dst, size_t dst_row_offset, size_t dst_col_offset,
    std::vector<const uint8_t*>* ptr_scratch) const {
  if (!use_partitioned_build) {
    build_tuples->GatherColumns(row_ids, src_col_offset, col_count, dst,
                                dst_row_offset, dst_col_offset, ptr_scratch);
    return;
  }

  const size_t n = row_ids.size();
  if (n == 0 || col_count == 0) {
    return;
  }

  const uint8_t* stack_ptrs[kStandardVectorSize];
  std::vector<const uint8_t*> heap_ptrs;
  const uint8_t** ptrs = nullptr;
  if (ptr_scratch != nullptr) {
    ptr_scratch->resize(n);
    ptrs = ptr_scratch->data();
  } else if (n <= kStandardVectorSize) {
    ptrs = stack_ptrs;
  } else {
    heap_ptrs.resize(n);
    ptrs = heap_ptrs.data();
  }

  for (size_t i = 0; i < n; ++i) {
    const uint64_t rid = row_ids[i];
    ptrs[i] =
        (rid == TupleDataCollection::kNullRowId) ? nullptr : BuildRowPtr(rid);
  }

  TupleDataCollection::GatherColumnsFromRowPtrs(
      build_layout, std::span<const uint8_t* const>(ptrs, n), src_col_offset,
      col_count, dst, dst_row_offset, dst_col_offset);
}

void HashJoinState::ReleaseInMemoryBuild() noexcept {
  build_ht.Reset();
  std::vector<KeyBucket>().swap(key_buckets);
  std::vector<uint64_t>().swap(next_in_chain);
  build_matched.reset();
  build_matched_count = 0;
  SyncAuxTrackedBytes();

  if (build_tuples != nullptr) {
    build_tuples->Reset();
  }

  for (auto& part : in_mem_partitions) {
    if (part != nullptr) {
      part->Reset();
    }
  }
  in_mem_partitions.clear();
  use_partitioned_build = false;
}

void HashJoinState::AllocateSkewProbeState(uint64_t probe_rows,
                                           Status* out_status) noexcept {
  // Preserve `skew_slice_mode` and `skew_slice_has_more` here; only clear any
  // prior cross-slice bitmap before allocating the fresh slice-tracking bitmap.
  ReleaseSkewProbeBitmap();
  if (probe_rows == 0 || !NeedsCrossSliceProbeTracking()) {
    if (out_status != nullptr) {
      *out_status = Status::Ok();
    }
    return;
  }

  const uint64_t bits_per_row = (join_type == JoinType::MARK) ? 2ULL : 1ULL;
  const uint64_t need_bytes = (probe_rows * bits_per_row + 7ULL) / 8ULL;
  if (need_bytes > 0 && !tracker.TryReserveNonSpillable(need_bytes)) {
    if (out_status != nullptr) {
      *out_status = Status::Errorf(
          SqlState::OUT_OF_MEMORY,
          "HashJoin skew slice probe bitmap exceeded memory cap ({} bytes)",
          need_bytes);
    }
    return;
  }

  tracked_skew_probe_bytes = need_bytes;
  skew_probe_state.assign(static_cast<size_t>(need_bytes), 0);
  if (out_status != nullptr) {
    *out_status = Status::Ok();
  }
}

void HashJoinState::ReleaseSkewProbeBitmap() noexcept {
  std::vector<uint8_t>().swap(skew_probe_state);
  if (tracked_skew_probe_bytes > 0) {
    tracker.Release(tracked_skew_probe_bytes);
    tracked_skew_probe_bytes = 0;
  }
}

void HashJoinState::ReleaseSkewSliceState() noexcept {
  ReleaseSkewProbeBitmap();
  skew_slice_mode = false;
  skew_slice_has_more = false;
  suppress_unmatched_probe = false;
  skew_probe_row_cursor = 0;
  spilled_probe_batch_start_row = 0;
}

void HashJoinState::ReportTelemetry() noexcept {
  ReportSpillTelemetry(telemetry, plan_node, tracker, &reported_spilled_bytes,
                       &reported_spill_runs,
                       &reported_spilled_uncompressed_bytes);
}

void HashJoinState::Cleanup() noexcept {
  // Always destroy all open `SpillPartitionHandle::Reader`s strictly BEFORE
  // releasing handles, writers, and shared backing files.
  active_build_reader.Reset();
  active_probe_reader.Reset();
  null_key_build_reader.Reset();

  active_build_part.Reset();
  active_probe_part.Reset();
  null_key_build_handle.Reset();

  for (SpillPartitionHandle& h : build_part_handles) {
    h.Reset();
  }
  build_part_handles.clear();

  build_partitions.Reset();
  null_key_build_writer.Reset();
  probe_partitions.Reset();
  build_spill_file.reset();

  for (PendingPair& pair : pending_pairs) {
    pair.build_part.Reset();
    pair.probe_part.Reset();
  }
  pending_pairs.clear();
  spilled_rf_states.clear();

  ReleaseInMemoryBuild();
  ReleaseSkewSliceState();
  ResetActiveProbeCursor();
  spilled_probe_batch_active = false;
  spill_phase = SpillPhase::DONE;

  ReportTelemetry();
  closed = true;
}

// =============================================================================
// HashJoinBuildSink — Serial Build & Spill Transition
// =============================================================================

HashJoinBuildSink::HashJoinBuildSink(
    std::shared_ptr<HashJoinState> state,
    std::vector<std::unique_ptr<PhysicalExpr>> build_keys,
    const ExecContext* exec_ctx, uint64_t build_estimated_rows)
    : state_(std::move(state)),
      build_keys_(std::move(build_keys)),
      exec_ctx_(exec_ctx),
      build_estimated_rows_(build_estimated_rows),
      build_key_exec_(exec_ctx) {
  InitKeyExecutorAndBuffers(build_keys_, &build_key_exec_, &key_vecs_);

  if (state_ == nullptr) {
    return;
  }

  if (state_->exec_ctx == nullptr && exec_ctx_ != nullptr) {
    state_->exec_ctx = exec_ctx_;
  }

  std::vector<LogicalType> k_types;
  k_types.reserve(build_keys_.size());
  for (const auto& ke : build_keys_) {
    k_types.push_back((ke != nullptr) ? ke->return_type
                                      : LogicalType{TypeId::SQL_NULL});
  }
  state_->InitLayouts(std::move(k_types));
}

Status HashJoinBuildSink::TransitionBuildToSpill(std::string* jsonb_scratch,
                                                 std::string* spill_buf) {
  const ExecContext* ctx =
      (exec_ctx_ != nullptr) ? exec_ctx_ : state_->exec_ctx;
  EnsureBuildSpillWriters(state_.get(), ctx);

  RecordFlightEvent(
      LogComp::EXEC, FlightEvent::OP_SPILL_START,
      static_cast<int64_t>(state_->total_build_rows),
      static_cast<int64_t>(state_->tracker.UsedBytes()),
      static_cast<int64_t>(state_->tracker.EffectiveWorkMemBytes()));
  RSQL_LOG(EXEC, DEBUG, "hash_join_spill_started",
           KV("build_rows", state_->total_build_rows),
           KV("used_bytes", state_->tracker.UsedBytes()),
           KV("work_mem_bytes", state_->tracker.EffectiveWorkMemBytes()),
           KV("parallel", false));

  const RowLayout& build_layout = state_->build_layout;
  const TupleDataCollection& tuples = *state_->build_tuples;
  const size_t k = state_->key_types.size();
  const uint64_t seed0 = HashSeedForDepth(0);

  // When Runtime Filters are enabled on this join, initialize incremental
  // Min/Max + saturation-guarded Bloom filters before discarding `build_tuples`
  // so rows already buffered in RAM are captured alongside subsequent spilled
  // batches.
  const bool track_spilled_rf =
      (exec_ctx_ != nullptr && exec_ctx_->config.enable_runtime_filter &&
       exec_ctx_->state.runtime_filters != nullptr &&
       !state_->rf_builds.empty());
  if (track_spilled_rf && state_->spilled_rf_states.empty()) {
    state_->spilled_rf_states.reserve(state_->rf_builds.size());
    for (const RuntimeFilterBuildSpec& spec : state_->rf_builds) {
      const uint64_t rf_wm = state_->tracker.EffectiveWorkMemBytes();
      auto rf =
          MakeRuntimeFilterState(spec, state_->key_types, exec_ctx_, rf_wm);
      rf->BeginIncrementalSpilled(rf_wm);
      state_->spilled_rf_states.push_back(std::move(rf));
    }
  }

  for (uint64_t row_id = 0; row_id < tuples.RowCount(); ++row_id) {
    if ((row_id % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const uint8_t* ptr = tuples.RowPtr(row_id);
    if (Status st = build_layout.SerializeRow(ptr, spill_buf); !st.ok()) {
      return st;
    }

    if (CompactBuildRowHasDisqualifiedNullKey(build_layout, ptr, k,
                                              state_->null_safe_keys)) {
      if (state_->PreservesUnmatchedBuild()) {
        if (Status st =
                state_->null_key_build_writer.AppendRecord(0u, *spill_buf);
            !st.ok()) {
          return st;
        }
      }
      continue;
    }

    if (!state_->spilled_rf_states.empty()) {
      std::string comp_key_scratch;
      for (size_t idx = 0; idx < state_->rf_builds.size(); ++idx) {
        FeedCompactRowToIncrementalRf(state_->spilled_rf_states[idx].get(),
                                      state_->rf_builds[idx], build_layout, ptr,
                                      jsonb_scratch, &comp_key_scratch);
      }
    }

    const uint64_t h =
        build_layout.HashCompactRowRange(ptr, 0, k, seed0, jsonb_scratch);
    if (Status st = state_->build_partitions.AppendRecord(PartitionOfHash(h),
                                                          *spill_buf);
        !st.ok()) {
      return st;
    }
  }

  state_->ReleaseInMemoryBuild();
  state_->spilled = true;
  return Status::Ok();
}

Result<SinkResult> HashJoinBuildSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashJoinBuildSink::Consume called with null state");
  }

  if (chunk.column_count() != state_->build_types.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashJoinBuildSink::Consume: chunk column count mismatch");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  // Release any shallow shared references into the upstream `chunk` on every
  // exit path so `source_chunk.Reset()` reuses buffers in-place without CoW.
  KeyAndCombinedRefGuard ref_guard{&key_vecs_, &combined_cols_};

  if (Status st = EvaluateKeyExpressions(build_keys_, &build_key_exec_, chunk,
                                         &key_vecs_);
      !st.ok()) {
    state_->Cleanup();
    return st;
  }

  // Assemble zero-copy `[key_vecs..., build_cols...]` view once per chunk.
  combined_cols_.clear();
  combined_cols_.reserve(key_vecs_.size() + chunk.column_count());
  for (const Vector& kv : key_vecs_) {
    combined_cols_.push_back(kv);
  }
  for (size_t c = 0; c < chunk.column_count(); ++c) {
    combined_cols_.push_back(chunk.data(c));
  }

  const uint64_t seed0 = HashSeedForDepth(0);

  // Batch-compute bit-exact canonical hashes once per build chunk so the row
  // insertion/spill loop avoids per-row `Vector` variant/type dispatch.
  build_hashes_.resize(row_count);
  state_->key_layout.HashVectorTupleBatch(
      key_vecs_, row_count, seed0, build_hashes_.data(), &build_jsonb_scratch_,
      &build_key_fmt_);

  auto feed_spilled_rfs = [&](size_t row) {
    if (state_->spilled_rf_states.empty()) {
      return;
    }
    std::string comp_key_scratch;
    for (size_t idx = 0; idx < state_->rf_builds.size(); ++idx) {
      FeedVectorRowToIncrementalRf(state_->spilled_rf_states[idx].get(),
                                   state_->rf_builds[idx], key_vecs_, row,
                                   &build_jsonb_scratch_, &comp_key_scratch);
    }
  };

  const bool dedup_build_keys = state_->CanDeduplicateBuildKeys();
  bool appended_in_memory = false;

  // Lazily pre-size `build_ht` on the first non-empty build chunk, bounded by
  // `kMaxEstimatedPreSizeEntries` and 1/4 of effective `work_mem` (skipping if
  // `ShouldSpill(planned_bytes)` would fire so tight budgets never trigger a
  // false premature spill on small actual build sides).
  if (!state_->spilled && state_->build_ht.Capacity() == 0 &&
      build_estimated_rows_ > 0u) {
    const size_t expected = static_cast<size_t>(
        std::min<uint64_t>(build_estimated_rows_, kMaxEstimatedPreSizeEntries));
    const uint64_t max_ht_bytes = ComputeBoundedHtBudgetBytes(state_->tracker);
    const uint64_t planned_bytes =
        PlannedReserveBoundedBytes(expected, max_ht_bytes);
    if (planned_bytes > 0u && !state_->tracker.ShouldSpill(planned_bytes)) {
      state_->build_ht.ReserveBounded(expected, max_ht_bytes);
    }
  }

  for (size_t r = 0; r < row_count; ++r) {
    ++state_->total_build_rows;
    const bool has_null =
        RowHasDisqualifiedNullKey(key_vecs_, r, state_->null_safe_keys);

    if (has_null) {
      state_->build_has_null_key = true;
      if (!state_->PreservesUnmatchedBuild()) {
        continue;
      }

      if (state_->spilled) {
        if (Status st = state_->build_layout.SerializeVectorTuple(
                combined_cols_, r, &build_spill_buf_);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        if (Status st = state_->null_key_build_writer.AppendRecord(
                0u, build_spill_buf_);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        continue;
      }

      if (!state_->spill_dir.empty() && state_->build_tuples->RowCount() > 0) {
        const uint64_t null_chain_growth =
            (state_->next_in_chain.size() == state_->next_in_chain.capacity())
                ? std::max<uint64_t>(state_->next_in_chain.capacity(), 1u) *
                      sizeof(uint64_t)
                : 0u;
        const uint64_t null_growth =
            ((state_->build_tuples != nullptr)
                 ? state_->build_tuples->NextDataBlockGrowthBytes()
                 : 0u) +
            null_chain_growth;
        if ((null_growth > 0u || (r & kJoinSpillCheckStrideMask) == 0u) &&
            state_->tracker.ShouldSpill(null_growth)) {
          if (Status st = TransitionBuildToSpill(&build_jsonb_scratch_,
                                                 &build_spill_buf_);
              !st.ok()) {
            state_->Cleanup();
            return st;
          }
          if (Status st = state_->build_layout.SerializeVectorTuple(
                  combined_cols_, r, &build_spill_buf_);
              !st.ok()) {
            state_->Cleanup();
            return st;
          }
          if (Status st = state_->null_key_build_writer.AppendRecord(
                  0u, build_spill_buf_);
              !st.ok()) {
            state_->Cleanup();
            return st;
          }
          continue;
        }
      }

      if (state_->spill_dir.empty() && state_->tracker.Root() != nullptr &&
          state_->tracker.Root()->MaxQueryMemoryBytes() > 0 &&
          state_->tracker.Root()->WouldExceedLimit(
              state_->build_ht.NextGrowthBytes() + 128,
              state_->tracker.MemClass())) {
        state_->Cleanup();
        return Status::Error(
            SqlState::OUT_OF_MEMORY,
            "HashJoin build exceeded memory cap without spill directory");
      }

      const uint64_t used_before = state_->tracker.UsedBytes();
      (void)state_->build_tuples->AppendRowFromVectors(combined_cols_, r);
      state_->next_in_chain.push_back(HashJoinState::kNoNext);
      state_->SyncAuxTrackedBytes();
      appended_in_memory = true;

      if (!state_->spill_dir.empty() &&
          state_->tracker.UsedBytes() != used_before &&
          state_->tracker.ShouldSpill()) {
        if (Status st = TransitionBuildToSpill(&build_jsonb_scratch_,
                                               &build_spill_buf_);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
      }
      continue;
    }

    const uint64_t h = build_hashes_[r];

    if (state_->spilled) {
      feed_spilled_rfs(r);
      if (Status st = state_->build_layout.SerializeVectorTuple(
              combined_cols_, r, &build_spill_buf_);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      if (Status st = state_->build_partitions.AppendRecord(PartitionOfHash(h),
                                                            build_spill_buf_);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      continue;
    }

    if (dedup_build_keys &&
        ContainsBuildKeyInVectors(state_->build_ht, *state_->build_tuples,
                                  state_->build_layout, state_->key_buckets, h,
                                  key_vecs_, r)) {
      continue;
    }

    // Check `ShouldSpill` BEFORE doubling `build_ht`, `build_tuples`, or
    // auxiliary chain/bucket vectors (plus a bounded stride check for
    // concurrent external memory pressure).
    if (!state_->spill_dir.empty() && state_->build_tuples->RowCount() > 0) {
      const uint64_t growth = NextJoinBuildGrowthBytes(*state_);
      if ((growth > 0u || (r & kJoinSpillCheckStrideMask) == 0u) &&
          state_->tracker.ShouldSpill(growth)) {
        if (Status st = TransitionBuildToSpill(&build_jsonb_scratch_,
                                               &build_spill_buf_);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        feed_spilled_rfs(r);
        if (Status st = state_->build_layout.SerializeVectorTuple(
                combined_cols_, r, &build_spill_buf_);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        if (Status st = state_->build_partitions.AppendRecord(
                PartitionOfHash(h), build_spill_buf_);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        continue;
      }
    }

    if (state_->spill_dir.empty() && state_->tracker.Root() != nullptr &&
        state_->tracker.Root()->MaxQueryMemoryBytes() > 0 &&
        state_->tracker.Root()->WouldExceedLimit(
            state_->build_ht.NextGrowthBytes() + 128,
            state_->tracker.MemClass())) {
      state_->Cleanup();
      return Status::Error(
          SqlState::OUT_OF_MEMORY,
          "HashJoin build exceeded memory cap without spill directory");
    }

    const uint64_t used_before = state_->tracker.UsedBytes();
    const uint64_t row_id =
        state_->build_tuples->AppendRowFromVectors(combined_cols_, r);
    state_->next_in_chain.push_back(HashJoinState::kNoNext);
    if (dedup_build_keys) {
      InsertUniqueBuildKeyBucket(state_->build_ht, state_->key_buckets, row_id,
                                 h);
    } else {
      LinkBuildRowInHt(state_.get(), row_id, h,
                       state_->build_tuples->RowPtr(row_id));
    }
    state_->SyncAuxTrackedBytes();
    appended_in_memory = true;

    // Post-append check for wide varlen build rows (row `r` is already inside
    // `build_tuples`, so `TransitionBuildToSpill` migrates it without
    // duplicating it).
    if (!state_->spill_dir.empty() &&
        state_->tracker.UsedBytes() != used_before &&
        state_->tracker.ShouldSpill()) {
      if (Status st =
              TransitionBuildToSpill(&build_jsonb_scratch_, &build_spill_buf_);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
    }
  }

  // End-of-chunk check so external concurrent memory pressure is observed at
  // chunk boundaries whenever rows were appended in memory.
  if (appended_in_memory && !state_->spilled && !state_->spill_dir.empty() &&
      state_->build_tuples->RowCount() > 0 && state_->tracker.ShouldSpill()) {
    if (Status st =
            TransitionBuildToSpill(&build_jsonb_scratch_, &build_spill_buf_);
        !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status HashJoinBuildSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashJoinBuildSink::Finalize called with null state");
  }

  if (state_->spilled) {
    // Preserve all 16 fixed slots in `build_part_handles` indexed by
    // `part_idx` so `HashJoinProbeOp::PartitionSpilledProbeBatch` can check
    // emptiness in O(1) before `PrepareSpilledPairs()` compacts/prunes them.
    EnsureBuildPartHandleSlots(state_.get());

    if (state_->build_partitions.NumPartitions() > 0) {
      if (Status st =
              state_->build_partitions.FlushAllAndRecord(&state_->tracker);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      state_->build_partitions.ReleaseWriteBuffers();
      for (size_t p = 0; p < state_->build_partitions.NumPartitions(); ++p) {
        state_->build_part_handles[p].Append(
            state_->build_partitions.TakePartition(p));
      }
      state_->build_partitions.Reset();
    }

    if (state_->null_key_build_writer.NumPartitions() > 0) {
      if (Status st =
              state_->null_key_build_writer.FlushAllAndRecord(&state_->tracker);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      state_->null_key_build_writer.ReleaseWriteBuffers();
      state_->null_key_build_handle.Append(
          state_->null_key_build_writer.TakePartition(0u));
      state_->null_key_build_writer.Reset();
    }

    // Release coordinator's direct backing-file handle; live
    // `SpillPartitionHandle`s retain `shared_ptr<SpillBackingFile>` until
    // drained or pruned.
    state_->build_spill_file.reset();
  }

  if (exec_ctx_ != nullptr && exec_ctx_->config.enable_runtime_filter &&
      exec_ctx_->state.runtime_filters != nullptr &&
      !state_->rf_builds.empty()) {
    if (state_->spilled) {
      for (size_t idx = 0; idx < state_->rf_builds.size(); ++idx) {
        std::shared_ptr<RuntimeFilterState> rf;
        if (idx < state_->spilled_rf_states.size() &&
            state_->spilled_rf_states[idx] != nullptr) {
          rf = state_->spilled_rf_states[idx];
        } else {
          rf = MakeRuntimeFilterState(state_->rf_builds[idx], state_->key_types,
                                      exec_ctx_,
                                      state_->tracker.EffectiveWorkMemBytes());
        }
        const uint32_t filter_id = rf->filter_id;
        rf->total_build_rows = state_->total_build_rows;
        rf->FinalizeExactOrBitset();
        rf->published = true;
        exec_ctx_->state.runtime_filters->Publish(filter_id, std::move(rf));
      }
    } else if (state_->build_tuples != nullptr) {
      const uint64_t rf_wm = state_->tracker.EffectiveWorkMemBytes();
      for (const RuntimeFilterBuildSpec& spec : state_->rf_builds) {
        auto rf =
            MakeRuntimeFilterState(spec, state_->key_types, exec_ctx_, rf_wm);
        if (spec.IsComposite()) {
          rf->BuildCompositeFromInMemoryBuild(
              state_->build_layout, *state_->build_tuples,
              spec.build_key_indices, state_->total_build_rows,
              state_->key_buckets.size(), state_->null_safe_keys,
              state_->key_types.size(), rf_wm);
        } else {
          rf->BuildFromInMemoryBuild(
              state_->build_layout, *state_->build_tuples, spec.build_key_idx,
              state_->total_build_rows, state_->key_buckets.size(),
              state_->null_safe_keys, state_->key_types.size(), rf_wm);
        }
        exec_ctx_->state.runtime_filters->Publish(spec.filter_id,
                                                  std::move(rf));
      }
    }
  }

  // Allocate the fixed-size atomic match bitmap ONCE after build
  // materialization finishes (and strictly before any parallel probe workers
  // launch) so in-memory `LEFT`/`FULL`/`RIGHT_SEMI`/`RIGHT_ANTI` probes mark
  // matched rows lock-free.
  if (!state_->spilled && state_->NeedsBuildMatchedBitmap() &&
      state_->build_tuples != nullptr) {
    state_->AllocateBuildMatched(
        static_cast<size_t>(state_->build_tuples->RowCount()));
  }

  state_->ReportTelemetry();
  state_->build_finalized = true;
  return Status::Ok();
}

std::unique_ptr<PhysicalSink> HashJoinBuildSink::CreateWorkerSink() const {
  auto local = std::make_shared<HashJoinState>(exec_ctx_, /*tel=*/nullptr,
                                               /*node=*/nullptr);
  if (state_ != nullptr) {
    local->tracker.AttachStageGroup(state_->tracker.EnsureStageGroup());
    // Copy only the immutable join config/schema metadata; worker sinks start
    // with `total_build_rows = 0`, `build_has_null_key = false`, and copy
    // `rf_builds` for incremental spilled RF construction.
    CloneJoinWorkerMetadata(*state_, local.get());
    local->rf_builds = state_->rf_builds;
  }

  uint32_t worker_count = 1u;
  if (exec_ctx_ != nullptr) {
    if (exec_ctx_->services.scheduler != nullptr) {
      worker_count = std::max<uint32_t>(
          1u, exec_ctx_->services.scheduler->RecommendedParallelWorkers(
                  exec_ctx_->CurrentWorkloadTier(),
                  exec_ctx_->config.max_parallel_workers));
    } else if (exec_ctx_->config.max_parallel_workers > 1u) {
      worker_count = exec_ctx_->config.max_parallel_workers;
    }
  }
  const uint64_t worker_est_rows =
      (build_estimated_rows_ > 0u)
          ? std::max<uint64_t>(1u, build_estimated_rows_ / worker_count)
          : 0u;

  std::vector<std::unique_ptr<PhysicalExpr>> cloned_keys;
  cloned_keys.reserve(build_keys_.size());
  for (const auto& k : build_keys_) {
    cloned_keys.push_back(k ? k->Clone() : nullptr);
  }
  return std::make_unique<HashJoinBuildSink>(
      std::move(local), std::move(cloned_keys), exec_ctx_, worker_est_rows);
}

// =============================================================================
// Parallel Build Combine — Serial Fallback & 16-Way Radix Parallel Finalize
// =============================================================================

Status HashJoinState::CombineBuildStates(
    std::vector<std::shared_ptr<HashJoinState>>* local_states) {
  if (local_states == nullptr || local_states->empty()) {
    return Status::Ok();
  }

  auto cleanup_all = [&]() noexcept {
    for (auto& rem : *local_states) {
      if (rem) {
        rem->Cleanup();
      }
    }
    Cleanup();
  };

  // Always check cancellation before starting the combine phase.
  if (exec_ctx != nullptr) {
    if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
      cleanup_all();
      return st;
    }
  }

  bool any_spilled = spilled;
  for (const auto& local : *local_states) {
    if (local == nullptr) {
      continue;
    }
    total_build_rows += local->total_build_rows;
    build_has_null_key = build_has_null_key || local->build_has_null_key;
    any_spilled = any_spilled || local->spilled;
    if (telemetry != nullptr && plan_node != nullptr &&
        local->tracker.PeakBytes() > 0) {
      telemetry->RecordMemoryStats(plan_node, local->tracker.PeakBytes(), 0, 0);
    }
  }

  const size_t k = key_types.size();
  const uint64_t seed0 = HashSeedForDepth(0);
  std::string jsonb_scratch;
  std::string spill_buf;

  const bool track_spilled_rf =
      (exec_ctx != nullptr && exec_ctx->config.enable_runtime_filter &&
       exec_ctx->state.runtime_filters != nullptr && !rf_builds.empty());

  const bool preserve_unmatched_build = PreservesUnmatchedBuild();

  auto ensure_global_spill_ready = [&]() -> Status {
    EnsureBuildPartHandleSlots(this);
    if (spilled) {
      EnsureBuildSpillWriters(this, exec_ctx);
      return Status::Ok();
    }

    EnsureBuildSpillWriters(this, exec_ctx);

    if (track_spilled_rf && spilled_rf_states.empty()) {
      spilled_rf_states.reserve(rf_builds.size());
      const uint64_t rf_wm = tracker.EffectiveWorkMemBytes();
      for (const RuntimeFilterBuildSpec& spec : rf_builds) {
        auto rf = MakeRuntimeFilterState(spec, key_types, exec_ctx, rf_wm);
        rf->BeginIncrementalSpilled(rf_wm);
        spilled_rf_states.push_back(std::move(rf));
      }
    }

    // Migrate any rows already merged into global `build_tuples` into the
    // single-fd 16-partition writer before releasing in-memory build RAM.
    if (build_tuples != nullptr) {
      for (uint64_t row_id = 0; row_id < build_tuples->RowCount(); ++row_id) {
        const uint8_t* ptr = build_tuples->RowPtr(row_id);
        if (Status st = build_layout.SerializeRow(ptr, &spill_buf); !st.ok()) {
          return st;
        }
        if (CompactBuildRowHasDisqualifiedNullKey(build_layout, ptr, k,
                                                  null_safe_keys)) {
          if (preserve_unmatched_build) {
            if (Status st = null_key_build_writer.AppendRecord(0u, spill_buf);
                !st.ok()) {
              return st;
            }
          }
          continue;
        }
        if (!spilled_rf_states.empty()) {
          std::string comp_key_scratch;
          for (size_t idx = 0; idx < rf_builds.size(); ++idx) {
            FeedCompactRowToIncrementalRf(spilled_rf_states[idx].get(),
                                          rf_builds[idx], build_layout, ptr,
                                          &jsonb_scratch, &comp_key_scratch);
          }
        }
        const uint64_t h =
            build_layout.HashCompactRowRange(ptr, 0, k, seed0, &jsonb_scratch);
        if (Status st =
                build_partitions.AppendRecord(PartitionOfHash(h), spill_buf);
            !st.ok()) {
          return st;
        }
      }
    }

    ReleaseInMemoryBuild();
    spilled = true;
    return Status::Ok();
  };

  auto spill_local_into_global = [&](HashJoinState* local) -> Status {
    if (Status st = ensure_global_spill_ready(); !st.ok()) {
      return st;
    }

    if (local->spilled) {
      // Zero-copy O(1) handoff of each flushed worker partition handle into
      // coordinator's fixed 16-slot `build_part_handles[p]` and
      // `null_key_build_handle` — zero record copying or LZ4 re-compression.
      if (local->build_partitions.NumPartitions() > 0) {
        if (Status st = local->build_partitions.FlushAllAndRecord(&tracker);
            !st.ok()) {
          return st;
        }
        local->build_partitions.ReleaseWriteBuffers();
        for (size_t p = 0; p < local->build_partitions.NumPartitions(); ++p) {
          build_part_handles[p].Append(
              local->build_partitions.TakePartition(p));
        }
        local->build_partitions.Reset();
      }

      if (preserve_unmatched_build &&
          local->null_key_build_writer.NumPartitions() > 0) {
        if (Status st =
                local->null_key_build_writer.FlushAllAndRecord(&tracker);
            !st.ok()) {
          return st;
        }
        local->null_key_build_writer.ReleaseWriteBuffers();
        null_key_build_handle.Append(
            local->null_key_build_writer.TakePartition(0u));
        local->null_key_build_writer.Reset();
      }
      local->build_spill_file.reset();

      if (!spilled_rf_states.empty()) {
        for (size_t idx = 0; idx < spilled_rf_states.size() &&
                             idx < local->spilled_rf_states.size();
             ++idx) {
          if (local->spilled_rf_states[idx] != nullptr) {
            spilled_rf_states[idx]->MergeFrom(*local->spilled_rf_states[idx]);
          }
        }
      }
      return Status::Ok();
    }

    // Local worker did not spill: stream its in-memory `build_tuples` directly
    // into coordinator's single-fd spilled partitions + spilled runtime
    // filters.
    if (local->build_tuples != nullptr) {
      const uint64_t lcount = local->build_tuples->RowCount();
      for (uint64_t row_id = 0; row_id < lcount; ++row_id) {
        if ((row_id % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
          if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
            return st;
          }
        }

        const uint8_t* ptr = local->build_tuples->RowPtr(row_id);
        if (Status st = build_layout.SerializeRow(ptr, &spill_buf); !st.ok()) {
          return st;
        }
        if (CompactBuildRowHasDisqualifiedNullKey(build_layout, ptr, k,
                                                  null_safe_keys)) {
          if (preserve_unmatched_build) {
            if (Status st = null_key_build_writer.AppendRecord(0u, spill_buf);
                !st.ok()) {
              return st;
            }
          }
          continue;
        }
        if (!spilled_rf_states.empty()) {
          std::string comp_key_scratch;
          for (size_t idx = 0; idx < rf_builds.size(); ++idx) {
            FeedCompactRowToIncrementalRf(spilled_rf_states[idx].get(),
                                          rf_builds[idx], build_layout, ptr,
                                          &jsonb_scratch, &comp_key_scratch);
          }
        }
        const uint64_t h =
            build_layout.HashCompactRowRange(ptr, 0, k, seed0, &jsonb_scratch);
        if (Status st =
                build_partitions.AppendRecord(PartitionOfHash(h), spill_buf);
            !st.ok()) {
          return st;
        }
      }
    }
    return Status::Ok();
  };

  if (any_spilled) {
    for (auto& local : *local_states) {
      if (local == nullptr) {
        continue;
      }
      Status st = spill_local_into_global(local.get());
      local->Cleanup();
      if (!st.ok()) {
        cleanup_all();
        return st;
      }
    }
    return Status::Ok();
  }

  // In-memory fast merge path (falling back seamlessly to spill mid-merge if
  // combined resident bytes cross `work_mem`).
  const bool dedup_build_keys = CanDeduplicateBuildKeys();
  for (auto& local : *local_states) {
    if (local == nullptr) {
      continue;
    }

    if (spilled) {
      Status st = spill_local_into_global(local.get());
      local->Cleanup();
      if (!st.ok()) {
        cleanup_all();
        return st;
      }
      continue;
    }

    if (local->build_tuples != nullptr) {
      const uint64_t lcount = local->build_tuples->RowCount();
      for (uint64_t row_id = 0; row_id < lcount; ++row_id) {
        if ((row_id % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
          if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
            cleanup_all();
            return st;
          }
        }

        const uint8_t* src_ptr = local->build_tuples->RowPtr(row_id);
        const bool has_null = CompactBuildRowHasDisqualifiedNullKey(
            build_layout, src_ptr, k, null_safe_keys);

        if (spilled) {
          if (Status st = build_layout.SerializeRow(src_ptr, &spill_buf);
              !st.ok()) {
            cleanup_all();
            return st;
          }
          if (has_null) {
            if (preserve_unmatched_build) {
              if (Status st = null_key_build_writer.AppendRecord(0u, spill_buf);
                  !st.ok()) {
                cleanup_all();
                return st;
              }
            }
          } else {
            if (!spilled_rf_states.empty()) {
              std::string comp_key_scratch;
              for (size_t idx = 0; idx < rf_builds.size(); ++idx) {
                FeedCompactRowToIncrementalRf(
                    spilled_rf_states[idx].get(), rf_builds[idx], build_layout,
                    src_ptr, &jsonb_scratch, &comp_key_scratch);
              }
            }
            const uint64_t h = build_layout.HashCompactRowRange(
                src_ptr, 0, k, seed0, &jsonb_scratch);
            if (Status st = build_partitions.AppendRecord(PartitionOfHash(h),
                                                          spill_buf);
                !st.ok()) {
              cleanup_all();
              return st;
            }
          }
          continue;
        }

        if (has_null && !preserve_unmatched_build) {
          continue;
        }

        uint64_t h = 0;
        if (!has_null) {
          h = build_layout.HashCompactRowRange(src_ptr, 0, k, seed0,
                                               &jsonb_scratch);
          if (dedup_build_keys &&
              ContainsBuildKeyCompact(build_ht, *build_tuples, build_layout,
                                      key_buckets, k, h, src_ptr)) {
            continue;
          }
        }

        if (!spill_dir.empty() && build_tuples->RowCount() > 0) {
          const uint64_t growth = NextJoinBuildGrowthBytes(*this);
          if ((growth > 0u || (row_id & kJoinSpillCheckStrideMask) == 0u) &&
              tracker.ShouldSpill(growth)) {
            if (Status st = ensure_global_spill_ready(); !st.ok()) {
              cleanup_all();
              return st;
            }
            // Re-process this `row_id` via the spilled branch above.
            --row_id;
            continue;
          }
        }

        const uint64_t used_before = tracker.UsedBytes();
        const uint64_t new_id = build_tuples->AppendCompactRow(src_ptr);
        next_in_chain.push_back(kNoNext);
        if (!has_null) {
          if (dedup_build_keys) {
            InsertUniqueBuildKeyBucket(build_ht, key_buckets, new_id, h);
          } else {
            LinkBuildRowInHt(this, new_id, h, build_tuples->RowPtr(new_id));
          }
        }
        SyncAuxTrackedBytes();

        if (!spill_dir.empty() && tracker.UsedBytes() != used_before &&
            tracker.ShouldSpill()) {
          if (Status st = ensure_global_spill_ready(); !st.ok()) {
            cleanup_all();
            return st;
          }
        }
      }
    }

    local->Cleanup();
  }

  return Status::Ok();
}

Status HashJoinBuildSink::CombineTypedWorkers(
    std::span<HashJoinBuildSink*> worker_sinks) {
  if (state_ == nullptr) {
    return Status::Ok();
  }

  std::vector<std::shared_ptr<HashJoinState>> locals;
  locals.reserve(worker_sinks.size());
  for (HashJoinBuildSink* b : worker_sinks) {
    locals.push_back(b->state_);
  }
  return state_->CombineBuildStates(&locals);
}

Result<bool> HashJoinBuildSink::CombineAndFinalizeTypedParallel(
    std::span<HashJoinBuildSink*> worker_sinks, uint32_t effective_workers) {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashJoinBuildSink::CombineAndFinalizeTypedParallel called with null "
        "state");
  }
  if (state_->build_finalized) {
    return true;
  }
  if (worker_sinks.empty()) {
    return false;
  }

  // Guardrails G1/G2: bypass 16-partition radix build on sequential stages,
  // nested pool workers, or small build sides (`< 4096` rows).
  constexpr uint64_t kMinParallelFinalizeRows = 4096;
  if (effective_workers <= 1 || exec_ctx_ == nullptr ||
      exec_ctx_->services.scheduler == nullptr ||
      CooperativeScheduler::InParallelWorker() ||
      !state_->layouts_initialized) {
    return false;
  }

  std::vector<std::shared_ptr<HashJoinState>> locals;
  locals.reserve(worker_sinks.size());
  bool any_spilled = state_->spilled;
  uint64_t combined_resident_rows =
      (state_->build_tuples != nullptr) ? state_->build_tuples->RowCount() : 0;
  uint64_t combined_resident_bytes = (state_->build_tuples != nullptr)
                                         ? state_->build_tuples->ResidentBytes()
                                         : 0;

  for (HashJoinBuildSink* b : worker_sinks) {
    if (b->state_ == nullptr) {
      continue;
    }
    if (b->state_->spilled) {
      any_spilled = true;
    }
    if (b->state_->build_tuples != nullptr) {
      combined_resident_rows += b->state_->build_tuples->RowCount();
      combined_resident_bytes += b->state_->build_tuples->ResidentBytes();
    }
    locals.push_back(b->state_);
  }

  if (locals.empty()) {
    return false;
  }

  if (!any_spilled && combined_resident_rows < kMinParallelFinalizeRows) {
    return false;
  }

  auto cleanup_all = [&]() noexcept {
    for (auto& local : locals) {
      if (local != nullptr) {
        local->Cleanup();
      }
    }
    state_->Cleanup();
  };

  if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
    cleanup_all();
    return st;
  }

  // Fold worker counts, NULL-key flag, and peak memory stats into coordinator.
  for (const auto& local : locals) {
    state_->total_build_rows += local->total_build_rows;
    if (local->build_has_null_key) {
      state_->build_has_null_key = true;
    }
    if (state_->telemetry != nullptr && state_->plan_node != nullptr &&
        local->tracker.PeakBytes() > 0) {
      state_->telemetry->RecordMemoryStats(state_->plan_node,
                                           local->tracker.PeakBytes(), 0, 0);
    }
  }

  // Build unified input list (`state_` if non-empty + all `locals`).
  std::vector<HashJoinState*> inputs;
  inputs.reserve(locals.size() + 1);
  if ((state_->build_tuples != nullptr &&
       state_->build_tuples->RowCount() > 0) ||
      state_->spilled) {
    inputs.push_back(state_.get());
  }
  for (auto& local : locals) {
    inputs.push_back(local.get());
  }

  const size_t k = state_->key_types.size();
  const RowLayout& build_layout = state_->build_layout;
  const uint64_t seed0 = HashSeedForDepth(0);
  const bool want_rf = exec_ctx_->config.enable_runtime_filter &&
                       exec_ctx_->state.runtime_filters != nullptr &&
                       !state_->rf_builds.empty();
  const uint32_t pool_workers =
      exec_ctx_->services.scheduler->RecommendedParallelWorkers(
          exec_ctx_->CurrentWorkloadTier(), effective_workers);
  auto check_cancelled = [ctx = exec_ctx_]() -> Status {
    return (ctx != nullptr) ? ctx->CheckCancelled() : Status::Ok();
  };

  // Estimate combined in-memory hash + tuple working set against the
  // whole-stage arbitrated budget (not `stage_budget / W`, since
  // `combined_resident_bytes` already sums all `W` workers). Using resident
  // rows accounts for already-skipped NULL/duplicate keys accurately.
  const uint64_t est_ht_bytes = combined_resident_rows * 40ULL;
  const uint64_t wm = state_->tracker.StageWorkMemBytes();
  const bool must_spill =
      any_spilled || (!state_->spill_dir.empty() && wm > 0 &&
                      (combined_resident_bytes + est_ht_bytes > wm));

  // ---------------------------------------------------------------------------
  // Path A: Spilled Parallel Radix Build & Zero-Copy Partition Merge
  // ---------------------------------------------------------------------------
  if (must_spill) {
    // Phase 1: Every non-spilled input state serializes and partitions its own
    // resident `build_tuples` into its single-fd `build_partitions` +
    // `null_key_build_writer` + `spilled_rf_states`, and EVERY input state
    // flushes its staged partition blocks + releases write buffers in parallel.
    const uint32_t spill_w =
        static_cast<uint32_t>(std::min<size_t>(pool_workers, inputs.size()));
    std::atomic<size_t> next_in{0};

    Status p1_st = exec_ctx_->services.scheduler->RunParallel(
        spill_w, exec_ctx_->CurrentWorkloadTier(), check_cancelled,
        [&](uint32_t /*wid*/) -> Status {
          std::string jsonb_scratch;
          std::string spill_buf;

          while (true) {
            const size_t idx = next_in.fetch_add(1, std::memory_order_relaxed);
            if (idx >= inputs.size()) {
              break;
            }
            HashJoinState* src = inputs[idx];
            if (!src->spilled) {
              EnsureBuildSpillWriters(src, exec_ctx_);
              if (want_rf && src->spilled_rf_states.empty()) {
                src->spilled_rf_states.reserve(state_->rf_builds.size());
                for (const RuntimeFilterBuildSpec& spec : state_->rf_builds) {
                  auto rf = MakeRuntimeFilterState(spec, state_->key_types,
                                                   exec_ctx_, wm);
                  rf->BeginIncrementalSpilled(wm);
                  src->spilled_rf_states.push_back(std::move(rf));
                }
              }

              if (src->build_tuples != nullptr) {
                const uint64_t cnt = src->build_tuples->RowCount();
                for (uint64_t r = 0; r < cnt; ++r) {
                  if ((r % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
                    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                      return st;
                    }
                  }
                  const uint8_t* ptr = src->build_tuples->RowPtr(r);
                  if (Status st = build_layout.SerializeRow(ptr, &spill_buf);
                      !st.ok()) {
                    return st;
                  }
                  if (CompactBuildRowHasDisqualifiedNullKey(
                          build_layout, ptr, k, state_->null_safe_keys)) {
                    if (state_->PreservesUnmatchedBuild()) {
                      if (Status st = src->null_key_build_writer.AppendRecord(
                              0u, spill_buf);
                          !st.ok()) {
                        return st;
                      }
                    }
                    continue;
                  }
                  if (!src->spilled_rf_states.empty()) {
                    std::string comp_key_scratch;
                    for (size_t rf_i = 0; rf_i < state_->rf_builds.size();
                         ++rf_i) {
                      FeedCompactRowToIncrementalRf(
                          src->spilled_rf_states[rf_i].get(),
                          state_->rf_builds[rf_i], build_layout, ptr,
                          &jsonb_scratch, &comp_key_scratch);
                    }
                  }
                  const uint64_t h = build_layout.HashCompactRowRange(
                      ptr, 0, k, seed0, &jsonb_scratch);
                  if (Status st = src->build_partitions.AppendRecord(
                          PartitionOfHash(h), spill_buf);
                      !st.ok()) {
                    return st;
                  }
                }
              }

              src->ReleaseInMemoryBuild();
              src->spilled = true;
            }

            // Flush each worker's staged partition buffers in parallel so
            // Phase 2 is a pure O(16 * W) metadata handoff on coordinator.
            if (src->build_partitions.NumPartitions() > 0) {
              if (Status st = src->build_partitions.FlushAll(); !st.ok()) {
                return st;
              }
              src->build_partitions.ReleaseWriteBuffers();
            }
            if (src->null_key_build_writer.NumPartitions() > 0) {
              if (Status st = src->null_key_build_writer.FlushAll(); !st.ok()) {
                return st;
              }
              src->null_key_build_writer.ReleaseWriteBuffers();
            }
          }
          return Status::Ok();
        });

    if (!p1_st.ok()) {
      cleanup_all();
      return p1_st;
    }

    // Phase 2: O(16 * W) zero-copy handle handoff on coordinator. All worker
    // blocks were already flushed in Phase 1, so `FlushAllAndRecord` records
    // exact spill deltas onto `&state_->tracker` with zero disk I/O, zero
    // coordinator spill files, and zero LZ4 re-compression.
    EnsureBuildPartHandleSlots(state_.get());

    if (want_rf && state_->spilled_rf_states.empty()) {
      state_->spilled_rf_states.reserve(state_->rf_builds.size());
      for (const RuntimeFilterBuildSpec& spec : state_->rf_builds) {
        auto rf =
            MakeRuntimeFilterState(spec, state_->key_types, exec_ctx_, wm);
        rf->BeginIncrementalSpilled(wm);
        state_->spilled_rf_states.push_back(std::move(rf));
      }
    }

    for (auto& local : locals) {
      if (local->build_partitions.NumPartitions() > 0) {
        if (Status st =
                local->build_partitions.FlushAllAndRecord(&state_->tracker);
            !st.ok()) {
          cleanup_all();
          return st;
        }
        local->build_partitions.ReleaseWriteBuffers();
        for (size_t p = 0; p < local->build_partitions.NumPartitions(); ++p) {
          state_->build_part_handles[p].Append(
              local->build_partitions.TakePartition(p));
        }
        local->build_partitions.Reset();
      }
      if (state_->PreservesUnmatchedBuild() &&
          local->null_key_build_writer.NumPartitions() > 0) {
        if (Status st = local->null_key_build_writer.FlushAllAndRecord(
                &state_->tracker);
            !st.ok()) {
          cleanup_all();
          return st;
        }
        local->null_key_build_writer.ReleaseWriteBuffers();
        state_->null_key_build_handle.Append(
            local->null_key_build_writer.TakePartition(0u));
        local->null_key_build_writer.Reset();
      }
      local->build_spill_file.reset();

      if (want_rf && !local->spilled_rf_states.empty()) {
        for (size_t idx = 0; idx < state_->spilled_rf_states.size() &&
                             idx < local->spilled_rf_states.size();
             ++idx) {
          if (local->spilled_rf_states[idx] != nullptr) {
            state_->spilled_rf_states[idx]->MergeFrom(
                *local->spilled_rf_states[idx]);
          }
        }
      }
      local->Cleanup();
    }

    state_->ReleaseInMemoryBuild();
    state_->spilled = true;
    if (Status fin_st = Finalize(); !fin_st.ok()) {
      state_->Cleanup();
      return fin_st;
    }
    return true;
  }

  // ---------------------------------------------------------------------------
  // Path B: In-Memory 16-Partition Radix Parallel SwissTable Build
  // ---------------------------------------------------------------------------
  struct BuildRowRef {
    uint64_t row_id = 0;
    uint64_t hash = 0;
  };

  // Phase 1: Parallel per-input hashing and 16-way row-index classification.
  const size_t num_inputs = inputs.size();
  std::vector<
      std::array<std::vector<BuildRowRef>, HashJoinState::kNumPartitions>>
      part_refs(num_inputs);
  std::vector<std::vector<uint64_t>> null_key_refs(num_inputs);

  const uint32_t hash_w =
      static_cast<uint32_t>(std::min<size_t>(pool_workers, num_inputs));
  std::atomic<size_t> next_hash_in{0};

  Status hash_st = exec_ctx_->services.scheduler->RunParallel(
      hash_w, exec_ctx_->CurrentWorkloadTier(), check_cancelled,
      [&](uint32_t /*wid*/) -> Status {
        std::string jsonb_scratch;
        while (true) {
          const size_t idx =
              next_hash_in.fetch_add(1, std::memory_order_relaxed);
          if (idx >= num_inputs) {
            break;
          }
          const HashJoinState* src = inputs[idx];
          if (src->build_tuples == nullptr) {
            continue;
          }
          const uint64_t cnt = src->build_tuples->RowCount();
          auto& buckets = part_refs[idx];
          auto& nulls = null_key_refs[idx];

          for (uint64_t r = 0; r < cnt; ++r) {
            if ((r % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
              if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                return st;
              }
            }
            const uint8_t* ptr = src->build_tuples->RowPtr(r);
            if (CompactBuildRowHasDisqualifiedNullKey(build_layout, ptr, k,
                                                      state_->null_safe_keys)) {
              if (state_->PreservesUnmatchedBuild()) {
                nulls.push_back(r);
              }
              continue;
            }
            const uint64_t h = build_layout.HashCompactRowRange(
                ptr, 0, k, seed0, &jsonb_scratch);
            buckets[PartitionOfHash(h)].push_back(BuildRowRef{r, h});
          }
        }
        return Status::Ok();
      });

  if (!hash_st.ok()) {
    cleanup_all();
    return hash_st;
  }

  // Phase 2: Pre-allocate 16 independent `BuildPartition` slots, then claim
  // `p in [0..15]` concurrently across workers to populate each partition's
  // `TupleDataCollection`, SwissTable `LinearProbingHashTable`, FIFO duplicate
  // chains, atomic `build_matched` bitmap, and partition-local Runtime Filters.
  // Each partition inherits `state_->tracker`'s spillable budget,
  // `MemoryClass`, and `SpillableStageGroup` so in-memory build hash tables
  // stay in the spillable bucket (sharing 1 stage slot) instead of inflating
  // `non_spillable_bytes_`.
  auto stage_group = state_->tracker.EnsureStageGroup();
  state_->in_mem_partitions.clear();
  state_->in_mem_partitions.reserve(HashJoinState::kNumPartitions);
  for (size_t p = 0; p < HashJoinState::kNumPartitions; ++p) {
    auto part =
        (state_->tracker.QueryPool() != nullptr &&
         (state_->tracker.Root() == nullptr ||
          state_->tracker.QueryPool()->root() == state_->tracker.Root()))
            ? std::make_unique<HashJoinState::BuildPartition>(
                  state_->tracker.QueryPool(), state_->tracker.WorkMemBytes(),
                  state_->tracker.IsSpillable(), stage_group)
            : std::make_unique<HashJoinState::BuildPartition>(
                  state_->tracker.Root(), state_->tracker.WorkMemBytes(),
                  state_->tracker.IsSpillable(), state_->tracker.MemClass(),
                  stage_group);
    part->build_tuples = std::make_unique<TupleDataCollection>(
        build_layout, &part->part_tracker);
    state_->in_mem_partitions.push_back(std::move(part));
  }

  std::array<std::vector<std::shared_ptr<RuntimeFilterState>>,
             HashJoinState::kNumPartitions>
      part_rfs;

  const bool dedup_build_keys = state_->CanDeduplicateBuildKeys();
  const uint32_t build_w = static_cast<uint32_t>(
      std::min<size_t>(pool_workers, HashJoinState::kNumPartitions));
  std::atomic<size_t> next_part{0};

  Status build_st = exec_ctx_->services.scheduler->RunParallel(
      build_w, exec_ctx_->CurrentWorkloadTier(), check_cancelled,
      [&](uint32_t /*wid*/) -> Status {
        std::string jsonb_scratch;
        while (true) {
          const size_t p = next_part.fetch_add(1, std::memory_order_relaxed);
          if (p >= HashJoinState::kNumPartitions) {
            break;
          }

          size_t part_row_total = 0;
          size_t max_input_part_rows = 0;
          for (size_t i = 0; i < num_inputs; ++i) {
            const size_t n = part_refs[i][p].size();
            part_row_total += n;
            max_input_part_rows = std::max(max_input_part_rows, n);
          }
          if (part_row_total == 0) {
            continue;
          }

          HashJoinState::BuildPartition& part = *state_->in_mem_partitions[p];
          const size_t expected_ht_entries =
              dedup_build_keys ? max_input_part_rows : part_row_total;
          part.next_in_chain.reserve(expected_ht_entries);
          const uint64_t max_ht_bytes =
              ComputeBoundedHtBudgetBytes(part.part_tracker);
          part.build_ht.ReserveBounded(expected_ht_entries, max_ht_bytes);

          auto& local_rfs = part_rfs[p];
          if (want_rf) {
            local_rfs.reserve(state_->rf_builds.size());
            for (const RuntimeFilterBuildSpec& spec : state_->rf_builds) {
              auto rf = MakeRuntimeFilterState(spec, state_->key_types,
                                               exec_ctx_, wm);
              rf->BeginIncrementalSpilled(wm);
              local_rfs.push_back(std::move(rf));
            }
          }

          for (size_t i = 0; i < num_inputs; ++i) {
            const HashJoinState* src = inputs[i];
            const auto& refs = part_refs[i][p];
            for (size_t ri = 0; ri < refs.size(); ++ri) {
              if ((ri % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
                if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                  return st;
                }
              }

              const BuildRowRef& ref = refs[ri];
              const uint8_t* src_ptr = src->build_tuples->RowPtr(ref.row_id);
              if (dedup_build_keys &&
                  ContainsBuildKeyCompact(part.build_ht, *part.build_tuples,
                                          build_layout, part.key_buckets, k,
                                          ref.hash, src_ptr)) {
                continue;
              }

              const uint64_t new_id =
                  part.build_tuples->AppendCompactRow(src_ptr);
              part.next_in_chain.push_back(HashJoinState::kNoNext);

              const uint8_t* dst_ptr = part.build_tuples->RowPtr(new_id);
              if (dedup_build_keys) {
                InsertUniqueBuildKeyBucket(part.build_ht, part.key_buckets,
                                           new_id, ref.hash);
              } else {
                LinkBuildRowInChain(part.build_ht, *part.build_tuples,
                                    build_layout, k, part.key_buckets,
                                    part.next_in_chain, new_id, dst_ptr,
                                    ref.hash);
              }

              if (!local_rfs.empty()) {
                std::string comp_key_scratch;
                for (size_t rf_i = 0; rf_i < state_->rf_builds.size(); ++rf_i) {
                  FeedCompactRowToIncrementalRf(
                      local_rfs[rf_i].get(), state_->rf_builds[rf_i],
                      build_layout, dst_ptr, &jsonb_scratch, &comp_key_scratch);
                }
              }
            }
          }

          if (state_->NeedsBuildMatchedBitmap() &&
              part.build_tuples->RowCount() > 0) {
            const size_t cnt =
                static_cast<size_t>(part.build_tuples->RowCount());
            part.build_matched = std::make_unique<std::atomic<uint8_t>[]>(cnt);
            for (size_t i = 0; i < cnt; ++i) {
              part.build_matched[i].store(0, std::memory_order_relaxed);
            }
            part.build_matched_count = cnt;
          }
          part.SyncAuxTrackedBytes();
        }
        return Status::Ok();
      });

  if (!build_st.ok()) {
    cleanup_all();
    return build_st;
  }

  // Phase 3: Retain any `PreservesUnmatchedBuild()` (`LEFT`/`FULL`/
  // `RIGHT_ANTI`) NULL-key build rows inside a fresh `state_->build_tuples`
  // (addressed via `kNullKeyPartIdx` during `Drain()`), release all worker
  // states, merge the <= 16 partition RFs in O(P), and publish.
  std::unique_ptr<TupleDataCollection> null_key_tuples;
  if (state_->PreservesUnmatchedBuild()) {
    size_t total_null_rows = 0;
    for (const auto& nr : null_key_refs) {
      total_null_rows += nr.size();
    }
    if (total_null_rows > 0) {
      null_key_tuples =
          std::make_unique<TupleDataCollection>(build_layout, &state_->tracker);
      for (size_t i = 0; i < num_inputs; ++i) {
        const HashJoinState* src = inputs[i];
        for (uint64_t rid : null_key_refs[i]) {
          (void)null_key_tuples->AppendCompactRow(
              src->build_tuples->RowPtr(rid));
        }
      }
    }
  }

  // Release worker states & coordinator's old single-HT buffers cleanly.
  for (auto& local : locals) {
    local->Cleanup();
  }
  state_->build_ht.Reset();
  std::vector<HashJoinState::KeyBucket>().swap(state_->key_buckets);
  std::vector<uint64_t>().swap(state_->next_in_chain);
  state_->build_matched.reset();
  state_->build_matched_count = 0;
  if (state_->build_tuples != nullptr) {
    state_->build_tuples->Reset();
  }
  if (null_key_tuples != nullptr) {
    state_->build_tuples = std::move(null_key_tuples);
    state_->AllocateBuildMatched(
        static_cast<size_t>(state_->build_tuples->RowCount()));
  } else {
    state_->SyncAuxTrackedBytes();
  }

  if (want_rf) {
    const size_t max_bloom_bytes = std::min<size_t>(
        2ULL * 1024ULL * 1024ULL,
        std::max<size_t>(64ULL * 1024ULL, static_cast<size_t>(wm / 4ULL)));
    const size_t max_bitset_bytes =
        std::min<size_t>(256ULL * 1024ULL, max_bloom_bytes);

    std::vector<const TupleDataCollection*> part_colls;
    part_colls.reserve(state_->in_mem_partitions.size());
    for (const auto& part : state_->in_mem_partitions) {
      if (part != nullptr && part->build_tuples != nullptr &&
          part->build_tuples->RowCount() > 0) {
        part_colls.push_back(part->build_tuples.get());
      }
    }

    for (size_t rf_i = 0; rf_i < state_->rf_builds.size(); ++rf_i) {
      const RuntimeFilterBuildSpec& spec = state_->rf_builds[rf_i];
      auto merged_rf =
          MakeRuntimeFilterState(spec, state_->key_types, exec_ctx_, wm);
      merged_rf->BeginIncrementalSpilled(wm);
      for (size_t p = 0; p < HashJoinState::kNumPartitions; ++p) {
        if (rf_i < part_rfs[p].size() && part_rfs[p][rf_i] != nullptr) {
          merged_rf->MergeFrom(*part_rfs[p][rf_i]);
          // Release per-partition Bloom memory immediately after folding so
          // global query memory headroom is available for any dense bitset.
          part_rfs[p][rf_i].reset();
        }
      }
      merged_rf->total_build_rows = state_->total_build_rows;
      merged_rf->FinalizeExactOrBitset();
      if (!merged_rf->is_composite && merged_rf->has_non_null_key &&
          !merged_rf->dense_bitset_enabled &&
          !merged_rf->exact_in_list_enabled && merged_rf->min_max_valid &&
          !part_colls.empty()) {
        (void)merged_rf->TryBuildDenseBitsetFromCollections(
            build_layout, part_colls, spec.build_key_idx,
            state_->null_safe_keys, k, max_bitset_bytes);
      }
      merged_rf->published = true;
      exec_ctx_->state.runtime_filters->Publish(spec.filter_id,
                                                std::move(merged_rf));
    }
  }

  // Fold aggregate partition peak memory into telemetry once.
  uint64_t total_part_peak = 0;
  for (const auto& part : state_->in_mem_partitions) {
    if (part != nullptr) {
      total_part_peak += part->part_tracker.PeakBytes();
    }
  }
  if (state_->telemetry != nullptr && state_->plan_node != nullptr &&
      total_part_peak > 0) {
    state_->telemetry->RecordMemoryStats(state_->plan_node, total_part_peak, 0,
                                         0);
  }

  state_->use_partitioned_build = true;
  state_->ReportTelemetry();
  state_->build_finalized = true;
  return true;
}

}  // namespace rocksql
