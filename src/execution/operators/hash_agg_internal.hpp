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

// Returns true iff any registered aggregate reports variable-sized dynamic heap
// bytes (e.g. `STRING_AGG`, `ARRAY_AGG`), requiring per-row hot-group spill
// checks rather than chunk-deferred column-major `update_batch`.
[[nodiscard]] inline bool HasDynamicBytesAgg(
    const std::vector<AggregateExecSpec>& specs) noexcept {
  for (const AggregateExecSpec& spec : specs) {
    if (spec.func != nullptr && spec.func->dynamic_bytes != nullptr) {
      return true;
    }
  }
  return false;
}

// Returns true iff row `r` passes an aggregate's optional `FILTER (WHERE ...)`
// boolean vector (`nullptr` means no filter clause is present).
[[nodiscard]] inline bool RowPassesAggFilter(const Vector* filter_vec,
                                             size_t r) noexcept {
  if (filter_vec == nullptr) {
    return true;
  }
  return !filter_vec->IsNull(r) && filter_vec->GetBool(r);
}

// Computes the worst-case incremental RAM growth required to insert one new
// group into `state`: `groups` vector doubling + next `AggStateArena` block +
// `group_ht` table doubling. Shared across all 7 Partition-Freeze spill guards.
[[nodiscard]] inline uint64_t NextNewGroupGrowthBytes(
    const HashAggState& state) noexcept {
  const uint64_t group_vec_growth =
      (state.groups.size() == state.groups.capacity())
          ? std::max<uint64_t>(state.groups.capacity(), 1) *
                sizeof(HashAggGroupState)
          : 0;
  const uint64_t arena_growth = state.state_arena.NextBlockGrowthBytes(
      state.group_state_bytes, state.group_state_align);
  return state.group_ht.NextGrowthBytes() + arena_growth + group_vec_growth;
}

// Computes the per-worker `work_mem` budget for parallel radix combine or
// parallel spilled partition draining. When global cooperative `MemoryManager`
// arbitration is active, passes `parent_wm` directly so `MemoryManager` divides
// the query pool once instead of double-dividing `(parent_wm / num_workers)`.
[[nodiscard]] inline uint64_t ComputeParallelWorkerWorkMem(
    const HashAggState& parent, uint32_t num_workers) noexcept {
  const uint32_t eff_w = std::max<uint32_t>(1, num_workers);
  const uint64_t parent_wm = (parent.exec_ctx != nullptr)
                                 ? parent.exec_ctx->config.work_mem_bytes
                                 : kDefaultWorkMemBytes;
  const bool has_global_arbitration =
      parent.exec_ctx != nullptr &&
      parent.exec_ctx->services.memory_manager != nullptr &&
      parent.exec_ctx->services.memory_manager->MaxQueryMemoryBytes() > 0;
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
  dst->filter_col_offsets = src.filter_col_offsets;

  dst->group_keys =
      std::make_unique<TupleDataCollection>(dst->group_layout, &dst->tracker);
  dst->active_results = std::make_unique<TupleDataCollection>(
      RowLayout(dst->output_types), &dst->tracker);
}

// Summary of aggregate combine dispatch modes for `HashAggState::agg_specs`.
//
// Mixed `dynamic_bytes` Spill Visibility Invariant:
//   Aggregates with `combine_batch == nullptr || dynamic_bytes != nullptr`
//   must merge immediately inside the group-insert loop so variable-sized heap
//   growth (`STRING_AGG`, `ARRAY_AGG`) is visible to post-insert
//   `ShouldSpill()`. Fixed-size aggregates with `combine_batch != nullptr &&
//   dynamic_bytes == nullptr` batch pointer-stable `(src, dst)` pairs and run
//   column-major via `RunBatchCombines` strictly before source arenas reset.
struct CombineModeFlags {
  bool has_batch_combine = false;
  bool has_immediate_combine = false;
};

[[nodiscard]] inline CombineModeFlags ClassifyCombineModes(
    const HashAggState& state) noexcept {
  CombineModeFlags flags;
  for (const AggregateExecSpec& spec : state.agg_specs) {
    if (spec.func != nullptr && spec.func->combine_batch != nullptr &&
        spec.func->dynamic_bytes == nullptr) {
      flags.has_batch_combine = true;
    } else {
      flags.has_immediate_combine = true;
    }
  }
  return flags;
}

// Combines all immediate-mode aggregates (`combine_batch == nullptr ||
// dynamic_bytes != nullptr`) from `src` into `dst`, reconciling any dynamic
// heap delta with `dst_state->tracker`.
[[nodiscard]] inline Status MergeImmediateAggs(HashAggState* dst_state,
                                               const HashAggGroupState& src,
                                               HashAggGroupState* dst) {
  for (size_t j = 0; j < dst_state->agg_specs.size(); ++j) {
    const AggregateExecSpec& spec = dst_state->agg_specs[j];
    if (spec.func != nullptr && spec.func->combine_batch != nullptr &&
        spec.func->dynamic_bytes == nullptr) {
      continue;
    }
    if (spec.func == nullptr || spec.func->combine == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "HashAgg: aggregate function missing combine callback");
    }

    uint8_t* dst_slot = dst->state_buf + spec.state_offset;
    const uint64_t before = (spec.func->dynamic_bytes != nullptr)
                                ? spec.func->dynamic_bytes(spec, dst_slot)
                                : 0;
    Status st =
        spec.func->combine(spec, src.state_buf + spec.state_offset, dst_slot);
    if (spec.func->dynamic_bytes != nullptr) {
      const uint64_t after = spec.func->dynamic_bytes(spec, dst_slot);
      dst_state->AdjustTrackedAggDynamicBytes(before, after);
    }
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

// Executes column-major `combine_batch` across all fixed-size batchable
// aggregates for accumulated `(src_states[i], dst_states[i])` pairs.
[[nodiscard]] inline Status RunBatchCombines(
    const HashAggState& state, std::span<const uint8_t* const> src_states,
    std::span<uint8_t* const> dst_states) {
  if (src_states.empty()) {
    return Status::Ok();
  }

  for (size_t j = 0; j < state.agg_specs.size(); ++j) {
    const AggregateExecSpec& spec = state.agg_specs[j];
    if (spec.func == nullptr || spec.func->combine_batch == nullptr ||
        spec.func->dynamic_bytes != nullptr) {
      continue;
    }
    if (Status st = spec.func->combine_batch(
            spec, src_states.data(), dst_states.data(), src_states.size(),
            spec.state_offset);
        !st.ok()) {
      return st;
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
    const std::vector<const Vector*>& arg_ptrs, const Vector* filter_vec,
    std::vector<Vector>* distinct_vecs, size_t r, std::string* jsonb_scratch,
    std::string* spill_buf);

[[nodiscard]] Status DrainSpilledDistinctTrackers(HashAggState* state);

[[nodiscard]] Status FinalizeActiveGroupsToResults(HashAggState* state);

void AppendLenPrefixedBytes(std::string_view payload, std::string* out);

[[nodiscard]] Status ReadLenPrefixedBytes(std::string_view rec, size_t* offset,
                                          std::string_view* out);

[[nodiscard]] Status MergeGroupStates(HashAggState* dst_state,
                                      const std::vector<AggregateExecSpec>& specs,
                                      const HashAggGroupState& src,
                                      HashAggGroupState* dst);

[[nodiscard]] Status DeserializeAndCombinePartialAggs(
    HashAggState* state, std::string_view rec, size_t* off,
    uint8_t* tmp_agg_buf, HashAggGroupState* dst_grp);

[[nodiscard]] Status SerializePartialGroupRecord(
    const HashAggState& state, const uint8_t* compact_key,
    const HashAggGroupState& grp, std::string* key_buf, std::string* agg_buf,
    std::string* out);

void EnsurePartialAggPartitions(HashAggState* state);

void EnsureGlobalPartialAggFile(HashAggState* state);

[[nodiscard]] Status SpillUngroupedGlobalToPartial(HashAggState* src,
                                                   HashAggState* dst,
                                                   std::string* agg_buf,
                                                   std::string* rec_buf);

[[nodiscard]] Status ReplayUngroupedPartialFile(HashAggState* state,
                                                TempBlockStream* file);

void EnsureSinkPartitions(HashAggState* state);

[[nodiscard]] Status CopySpillFileRecords(TempBlockStream* src,
                                          TempBlockStream* dst,
                                          const ExecContext* exec_ctx);

[[nodiscard]] Status SpillResidentGroupsToPartialPartitions(
    HashAggState* src, HashAggState* dst, std::string* jsonb_scratch,
    std::string* key_buf, std::string* agg_buf, std::string* rec_buf);

}  // namespace rocksql::hash_agg_detail
