#pragma once

// =============================================================================
// execution/operators/hash_agg_internal.hpp — Private Hash Aggregate Helpers
// =============================================================================
//
// Strictly private to `src/execution/operators/hash_agg*.cpp` (enforced by
// `scripts/check_layer_deps.py` Rule 2t). Centralizes shared helpers across:
//   - `hash_agg_state.cpp`   (`AggStateArena`, `HashAggState`, group/distinct/
//                             finalize/partial-agg-codec & spill helpers)
//   - `hash_agg_sink.cpp`    (`HashAggSink` serial `Consume` / `Finalize` /
//                             `CreateWorkerSink`)
//   - `hash_agg_combine.cpp` (`HashAggSink::CombineTypedWorkers` and
//                             `CombineAndFinalizeTypedParallel`)
//   - `hash_agg_source.cpp`  (`LoadSingleHashAggPartition`, `HashAggSource`,
//                             `HashAggGlobalState`, `HashAggWorkerSource`)
// =============================================================================

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "execution/operators/hash_agg_distinct_operators.hpp"
#include "execution/spill_partition_set.hpp"

namespace rocksql::hash_agg_detail {

inline constexpr size_t kCancelCheckStride = kSpillCancelCheckStride;

// Stride mask for periodic `ShouldSpill` checks on non-growing group inserts
// (every 256 new groups) so concurrent external memory pressure is still
// detected promptly without polling `RootMemoryPool` on every single group.
inline constexpr uint64_t kSpillCheckStrideMask = 255u;

// Default cap (16 MiB) for bounded hash-table pre-sizing when `work_mem == 0`
// (unlimited) and no global query memory cap applies.
inline constexpr uint64_t kDefaultMaxPreSizeHtBytes = 16ULL * 1024ULL * 1024ULL;

// Hard cap on optimizer-estimated initial hash-table pre-size entries so a
// wildly overestimated plan cardinality never over-allocates upfront RAM.
inline constexpr size_t kMaxEstimatedPreSizeEntries = 65536u;

// Computes the safe byte ceiling for `LinearProbingHashTable::ReserveBounded`:
//   - When `work_mem > 0`: `EffectiveWorkMemBytes() / 4` (leaving 3/4 of
//     budget for `TupleDataCollection`, `AggStateArena`, and group vectors).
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

[[nodiscard]] constexpr bool IsPowerOfTwo(size_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

[[nodiscard]] constexpr size_t AlignUp(size_t offset, size_t align) noexcept {
  return (offset + align - 1) & ~(align - 1);
}

[[nodiscard]] constexpr uint64_t HashSeedForDepth(uint32_t depth) noexcept {
  return SpillHashSeedForDepth(depth);
}

[[nodiscard]] constexpr size_t PartitionOfHash(uint64_t hash) noexcept {
  return SpillPartitionOfHash(hash, HashAggState::kNumPartitions);
}

// =============================================================================
// Shared Spill-Budget, Metadata & Combine-Classification Helpers
// =============================================================================

// Returns true iff any registered aggregate has unbounded per-row dynamic heap
// growth (`STRING_AGG`, `ARRAY_AGG`), requiring per-row hot-group spill checks
// rather than chunk-deferred column-major `update_batch`.
[[nodiscard]] inline bool HasUnboundedDynamicBytesAgg(
    const std::vector<AggregateExecSpec>& specs) noexcept {
  for (const AggregateExecSpec& spec : specs) {
    if (spec.func != nullptr &&
        spec.func->dynamic_growth == AggDynamicGrowthKind::UNBOUNDED_PER_ROW) {
      return true;
    }
  }
  return false;
}

using rocksql::SpecNeedsDynamicBytesTracking;
using rocksql::TypeHasDynamicHeapBytes;

// Returns true iff row `r` passes an aggregate's optional `FILTER (WHERE ...)`
// boolean vector (`nullptr` means no filter clause is present).
[[nodiscard]] inline bool RowPassesAggFilter(const Vector* filter_vec,
                                             size_t r) noexcept {
  if (filter_vec == nullptr) {
    return true;
  }
  return !filter_vec->IsNull(r) && filter_vec->GetBool(r);
}

// Executes `spec.func->update_batch` (applying optional `filter_vec` row
// selection) across either grouped (`active_states != nullptr`) or
// single-target (`single_state != nullptr`) accumulators, reconciling any
// varlen/composite `out_dynamic_bytes_delta` with `state->tracker` and
// accumulating into `*out_delta` when provided.
[[nodiscard]] inline Status RunAggUpdateBatchWithTracking(
    HashAggState* state, const AggregateExecSpec& spec,
    const std::vector<const Vector*>& arg_ptrs, const Vector* filter_vec,
    size_t input_row_count, const uint32_t* active_rows, size_t active_count,
    uint8_t* const* active_states, uint8_t* single_state,
    std::vector<uint32_t>* filtered_rows,
    std::vector<uint8_t*>* filtered_states, int64_t* out_delta = nullptr) {
  int64_t delta = 0;
  int64_t* delta_ptr = SpecNeedsDynamicBytesTracking(spec) ? &delta : nullptr;

  if (filter_vec == nullptr) {
    if (Status st = spec.func->update_batch(
            spec, arg_ptrs, input_row_count, active_rows, active_count,
            active_states, single_state, spec.state_offset, delta_ptr);
        !st.ok()) {
      return st;
    }
  } else {
    filtered_rows->clear();
    filtered_rows->reserve(active_count);
    if (active_states != nullptr) {
      filtered_states->clear();
      filtered_states->reserve(active_count);
    }
    for (size_t idx = 0; idx < active_count; ++idx) {
      const uint32_t r = (active_rows != nullptr) ? active_rows[idx]
                                                  : static_cast<uint32_t>(idx);
      if (RowPassesAggFilter(filter_vec, r)) {
        filtered_rows->push_back(r);
        if (active_states != nullptr) {
          filtered_states->push_back(active_states[idx]);
        }
      }
    }
    if (!filtered_rows->empty()) {
      uint8_t* const* dst_states =
          (active_states != nullptr) ? filtered_states->data() : nullptr;
      if (Status st = spec.func->update_batch(
              spec, arg_ptrs, input_row_count, filtered_rows->data(),
              filtered_rows->size(), dst_states, single_state,
              spec.state_offset, delta_ptr);
          !st.ok()) {
        return st;
      }
    }
  }

  if (delta != 0) {
    state->ApplyTrackedAggDynamicBytesDelta(delta);
    if (out_delta != nullptr) {
      *out_delta += delta;
    }
  }
  return Status::Ok();
}

// Computes the worst-case incremental RAM growth required to insert one new
// group into `state`: `groups` vector doubling + next `AggStateArena` block +
// `group_ht` table doubling + next `group_keys` `DataBlock`. Shared across all
// Partition-Freeze spill guards.
[[nodiscard]] inline uint64_t NextNewGroupGrowthBytes(
    const HashAggState& state) noexcept {
  const uint64_t group_vec_growth =
      (state.groups.size() == state.groups.capacity())
          ? std::max<uint64_t>(state.groups.capacity(), 1) *
                sizeof(HashAggGroupState)
          : 0;
  const uint64_t arena_growth = state.state_arena.NextBlockGrowthBytes(
      state.group_state_bytes, state.group_state_align);
  const uint64_t key_block_growth =
      (state.group_keys != nullptr)
          ? state.group_keys->NextDataBlockGrowthBytes()
          : 0u;
  return state.group_ht.NextGrowthBytes() + arena_growth + group_vec_growth +
         key_block_growth;
}

// Computes the per-member `work_mem` budget for parallel radix combine or
// parallel spilled partition draining. When global cooperative `RootMemoryPool`
// arbitration is active, passes `parent_wm` directly so `RootMemoryPool`
// divides the query pool once instead of double-dividing
// `(parent_wm / num_workers)`.
[[nodiscard]] inline uint64_t ComputeParallelWorkerWorkMem(
    const HashAggState& parent, uint32_t num_workers) noexcept {
  const uint32_t eff_w = std::max<uint32_t>(1, num_workers);
  const uint64_t parent_wm = (parent.exec_ctx != nullptr)
                                 ? parent.exec_ctx->config.work_mem_bytes
                                 : kDefaultWorkMemBytes;
  const bool has_global_arbitration =
      parent.exec_ctx != nullptr &&
      parent.exec_ctx->services.memory_pool != nullptr &&
      parent.exec_ctx->services.memory_pool->MaxQueryMemoryBytes() > 0;
  if (parent_wm == 0) {
    return 0;
  }
  return has_global_arbitration
             ? parent_wm
             : std::max<uint64_t>(kMinWorkMemBytes, parent_wm / eff_w);
}

// Copies all immutable schema/layout/grouping metadata from `src` to `dst` and
// initializes `dst->group_keys` and `dst->active_results` bound to
// `dst->tracker`. Shared by `CombineAndFinalizeTypedParallel` and
// `HashAggWorkerSource`.
inline void CopyHashAggStateMetadata(const HashAggState& src,
                                     HashAggState* dst) {
  dst->spill_dir = src.spill_dir;
  dst->output_types = src.output_types;
  dst->num_group_cols = src.num_group_cols;
  dst->num_grouping_funcs = src.num_grouping_funcs;
  dst->has_set_id_col = src.has_set_id_col;
  dst->grouping_sets = src.grouping_sets;
  dst->grouping_bitmasks = src.grouping_bitmasks;
  dst->agg_specs = src.agg_specs;
  dst->group_state_bytes = src.group_state_bytes;
  dst->group_state_align = src.group_state_align;
  dst->group_layout = src.group_layout;
  dst->spill_layout = src.spill_layout;
  dst->arg_col_offsets = src.arg_col_offsets;
  dst->order_col_offsets = src.order_col_offsets;
  dst->filter_col_offsets = src.filter_col_offsets;
  dst->agg_order_keys = src.agg_order_keys;

  dst->group_keys =
      std::make_unique<TupleDataCollection>(dst->group_layout, &dst->tracker);
  dst->active_results = std::make_unique<TupleDataCollection>(
      RowLayout(dst->output_types), &dst->tracker);
}

// Summary of aggregate combine dispatch modes for `HashAggState::agg_specs`.
//
// 3-Tier `AggDynamicGrowthKind` Combine Invariant:
//   - `UNBOUNDED_PER_ROW` aggregates (`STRING_AGG`, `ARRAY_AGG`) and custom
//     aggregates lacking `combine_batch` must merge immediately inside the
//     group-insert loop (`MergeImmediateAggs`) so unbounded heap growth is
//     visible to post-insert `ShouldSpill()`.
//   - `NONE` fixed-size and `BOUNDED_PER_GROUP` (`MIN`, `MAX`, `ANY_VALUE`)
//     aggregates with `combine_batch != nullptr` batch pointer-stable
//     `(src, dst)` pairs and run column-major via `RunBatchCombines` strictly
//     before source arenas reset, reconciling varlen/composite byte deltas once
//     per batch.
struct CombineModeFlags {
  bool has_batch_combine = false;
  bool has_immediate_combine = false;
};

[[nodiscard]] inline bool IsBatchCombinableAgg(
    const AggregateExecSpec& spec) noexcept {
  return spec.func != nullptr && spec.func->combine_batch != nullptr &&
         spec.func->dynamic_growth != AggDynamicGrowthKind::UNBOUNDED_PER_ROW;
}

[[nodiscard]] inline CombineModeFlags ClassifyCombineModes(
    const HashAggState& state) noexcept {
  CombineModeFlags flags;
  for (const AggregateExecSpec& spec : state.agg_specs) {
    if (IsBatchCombinableAgg(spec)) {
      flags.has_batch_combine = true;
    } else {
      flags.has_immediate_combine = true;
    }
  }
  return flags;
}

// Combines all immediate-mode aggregates (`combine_batch == nullptr` or
// `UNBOUNDED_PER_ROW`) from `src` into `dst`, reconciling any dynamic heap
// delta with `dst_state->tracker`.
[[nodiscard]] inline Status MergeImmediateAggs(HashAggState* dst_state,
                                               const HashAggGroupState& src,
                                               HashAggGroupState* dst) {
  for (size_t j = 0; j < dst_state->agg_specs.size(); ++j) {
    const AggregateExecSpec& spec = dst_state->agg_specs[j];
    if (IsBatchCombinableAgg(spec)) {
      continue;
    }
    if (spec.func == nullptr || spec.func->combine == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "HashAgg: aggregate function missing combine callback");
    }

    uint8_t* dst_slot = dst->state_buf + spec.state_offset;
    const bool track_dyn = SpecNeedsDynamicBytesTracking(spec);
    const uint64_t before =
        track_dyn ? spec.func->dynamic_bytes(spec, dst_slot) : 0;
    Status st =
        spec.func->combine(spec, src.state_buf + spec.state_offset, dst_slot);
    if (track_dyn) {
      const uint64_t after = spec.func->dynamic_bytes(spec, dst_slot);
      dst_state->AdjustTrackedAggDynamicBytes(before, after);
    }
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

// Executes column-major `combine_batch` across all `NONE` and
// `BOUNDED_PER_GROUP` batchable aggregates for accumulated `(src_states[i],
// dst_states[i])` pairs, reconciling any varlen/composite dynamic heap delta
// once per aggregate column.
[[nodiscard]] inline Status RunBatchCombines(
    HashAggState* dst_state, std::span<const uint8_t* const> src_states,
    std::span<uint8_t* const> dst_states) {
  if (dst_state == nullptr || src_states.empty()) {
    return Status::Ok();
  }

  for (size_t j = 0; j < dst_state->agg_specs.size(); ++j) {
    const AggregateExecSpec& spec = dst_state->agg_specs[j];
    if (!IsBatchCombinableAgg(spec)) {
      continue;
    }
    int64_t delta = 0;
    int64_t* delta_ptr = SpecNeedsDynamicBytesTracking(spec) ? &delta : nullptr;
    if (Status st = spec.func->combine_batch(
            spec, src_states.data(), dst_states.data(), src_states.size(),
            spec.state_offset, delta_ptr);
        !st.ok()) {
      return st;
    }
    if (delta != 0) {
      dst_state->ApplyTrackedAggDynamicBytesDelta(delta);
    }
  }
  return Status::Ok();
}

// RAII over-aligned scratch buffer used when deserializing spilled partial
// aggregate states into temporary slots before combining.
struct AlignedScratchBuf {
  uint8_t* ptr = nullptr;
  size_t align = alignof(std::max_align_t);

  void Allocate(size_t bytes, size_t alignment) {
    if (bytes == 0) {
      return;
    }
    align = (alignment == 0) ? alignof(std::max_align_t) : alignment;
    ptr = static_cast<uint8_t*>(::operator new(bytes, std::align_val_t{align}));
  }

  ~AlignedScratchBuf() noexcept {
    if (ptr != nullptr) {
      ::operator delete(ptr, std::align_val_t{align});
    }
  }
};

// =============================================================================
// Core Group, Codec & Spill Helpers (defined in `hash_agg_state.cpp`)
// =============================================================================

[[nodiscard]] Status InitGroupAggBuffer(HashAggState* state,
                                        HashAggGroupState* group);

[[nodiscard]] Status UpdateAggSlotWithTracking(
    HashAggState* state, const AggregateExecSpec& spec,
    const std::vector<const Vector*>& arg_ptrs, size_t r, uint8_t* slot);

[[nodiscard]] Status UpdateGroupAggregate(
    HashAggState* state, size_t agg_idx, size_t group_idx,
    const std::vector<const Vector*>& arg_ptrs,
    std::span<const Vector* const> order_ptrs, const Vector* filter_vec,
    std::vector<Vector>* distinct_vecs, size_t r, std::string* jsonb_scratch,
    std::string* spill_buf);

[[nodiscard]] Status DrainSpilledDistinctTrackers(HashAggState* state);

[[nodiscard]] Status DrainOrderedTrackers(HashAggState* state);

[[nodiscard]] Status FinalizeActiveGroupsToResults(HashAggState* state);

void AppendLenPrefixedBytes(std::string_view payload, std::string* out);

[[nodiscard]] Status ReadLenPrefixedBytes(std::string_view rec, size_t* offset,
                                          std::string_view* out);

[[nodiscard]] Status MergeGroupStates(
    HashAggState* dst_state, const std::vector<AggregateExecSpec>& specs,
    const HashAggGroupState& src, HashAggGroupState* dst);

[[nodiscard]] Status DeserializeAndCombinePartialAggs(
    HashAggState* state, std::string_view rec, size_t* off,
    uint8_t* tmp_agg_buf, HashAggGroupState* dst_grp);

[[nodiscard]] Status SerializePartialGroupRecord(const HashAggState& state,
                                                 const uint8_t* compact_key,
                                                 const HashAggGroupState& grp,
                                                 std::string* key_buf,
                                                 std::string* agg_buf,
                                                 std::string* out);

void EnsurePendingHandleSlots(HashAggState* state);

void EnsurePartialAggPartitions(HashAggState* state);

void EnsureGlobalPartialAggFile(HashAggState* state);

[[nodiscard]] Status SpillUngroupedGlobalToPartial(HashAggState* src,
                                                   HashAggState* dst,
                                                   std::string* agg_buf,
                                                   std::string* rec_buf);

[[nodiscard]] Status ReplayUngroupedPartialFile(HashAggState* state,
                                                SpillPartitionHandle* handle);

void EnsureSinkPartitions(HashAggState* state);

[[nodiscard]] Status SpillResidentGroupsToPartialPartitions(
    HashAggState* src, HashAggState* dst, std::string* jsonb_scratch,
    std::string* key_buf, std::string* agg_buf, std::string* rec_buf);

}  // namespace rocksql::hash_agg_detail
