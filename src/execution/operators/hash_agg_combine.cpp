// =============================================================================
// execution/operators/hash_agg_combine.cpp — Parallel Hash Aggregate Combine
// =============================================================================
//
// Implements parallel worker state combination and 16-way radix parallel
// finalization for `HashAggSink`:
//   - `CombineTypedWorkers`: serial coordinator merge for ungrouped global
//     aggregates, spilled workers, and small/sequential grouped builds (with
//     depth-0 Partition-Freeze overflow and mixed batch/immediate combine).
//   - `CombineAndFinalizeTypedParallel`: 16-partition parallel radix combine
//     and direct per-partition finalization (with depth-1 Partition-Freeze
//     overflow and race-free per-partition spill accounting).
// =============================================================================

#include "execution/operators/hash_agg_internal.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "execution/pipeline.hpp"
#include "runtime/cooperative_scheduler.hpp"

namespace rocksql {

using hash_agg_detail::ClassifyCombineModes;
using hash_agg_detail::CombineModeFlags;
using hash_agg_detail::ComputeParallelWorkerWorkMem;
using hash_agg_detail::CopyHashAggStateMetadata;
using hash_agg_detail::EnsurePartialAggPartitions;
using hash_agg_detail::EnsurePendingHandleSlots;
using hash_agg_detail::FinalizeActiveGroupsToResults;
using hash_agg_detail::HashSeedForDepth;
using hash_agg_detail::InitGroupAggBuffer;
using hash_agg_detail::kCancelCheckStride;
using hash_agg_detail::kDefaultMaxPreSizeHtBytes;
using hash_agg_detail::kMaxEstimatedPreSizeEntries;
using hash_agg_detail::kSpillCheckStrideMask;
using hash_agg_detail::MergeGroupStates;
using hash_agg_detail::MergeImmediateAggs;
using hash_agg_detail::NextNewGroupGrowthBytes;
using hash_agg_detail::PartitionOfHash;
using hash_agg_detail::PlannedReserveBoundedBytes;
using hash_agg_detail::RunBatchCombines;
using hash_agg_detail::SerializePartialGroupRecord;
using hash_agg_detail::SpillResidentGroupsToPartialPartitions;
using hash_agg_detail::SpillUngroupedGlobalToPartial;

// =============================================================================
// HashAggSink::CombineTypedWorkers
// =============================================================================

Status HashAggSink::CombineTypedWorkers(std::span<HashAggSink*> worker_sinks) {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashAggSink::CombineTypedWorkers called with null state");
  }
  if (!layout_status_.ok()) {
    return layout_status_;
  }
  if (worker_sinks.empty()) {
    return Status::Ok();
  }

  std::vector<HashAggState*> locals;
  locals.reserve(worker_sinks.size());
  bool any_spilled = state_->spilled || state_->resident_flushed_to_partial;

  for (HashAggSink* hs : worker_sinks) {
    if (hs->state_ == nullptr) {
      continue;
    }
    if (!hs->layout_status_.ok()) {
      return hs->layout_status_;
    }
    HashAggState* local = hs->state_.get();
    state_->total_input_rows += local->total_input_rows;
    if (local->spilled || local->resident_flushed_to_partial) {
      any_spilled = true;
    }
    // Fold worker peak memory into telemetry (spill bytes are accounted when
    // global `Finalize()` flushes combined partitions, avoiding double counts).
    if (state_->telemetry != nullptr && state_->plan_node != nullptr &&
        local->tracker.PeakBytes() > 0) {
      state_->telemetry->RecordMemoryStats(state_->plan_node,
                                           local->tracker.PeakBytes(), 0, 0);
    }
    locals.push_back(local);
  }

  // Case 1: Ungrouped global aggregate (no `GROUP BY`, no explicit grouping
  // sets). Merge non-empty worker accumulators into `state_->groups[0]`; if all
  // workers saw 0 rows, leave `state_->groups` empty so `Finalize()`
  // synthesizes the single default empty-table row once.
  if (!state_->has_set_id_col && state_->num_group_cols == 0) {
    if (any_spilled) {
      std::string agg_buf;
      std::string rec_buf;
      state_->spilled = true;
      state_->resident_flushed_to_partial = true;
      if (!state_->groups.empty()) {
        if (Status st = SpillUngroupedGlobalToPartial(
                state_.get(), state_.get(), &agg_buf, &rec_buf);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        state_->DestroyActiveGroups();
      }
      for (HashAggState* local : locals) {
        if (local->partial_agg_partitions.NumPartitions() > 0) {
          if (!local->groups.empty()) {
            if (Status st = SpillUngroupedGlobalToPartial(local, local,
                                                          &agg_buf, &rec_buf);
                !st.ok()) {
              local->Cleanup();
              state_->Cleanup();
              return st;
            }
          }
          if (Status st = local->partial_agg_partitions.FlushAllAndRecord(
                  &state_->tracker);
              !st.ok()) {
            local->Cleanup();
            state_->Cleanup();
            return st;
          }
          local->partial_agg_partitions.ReleaseWriteBuffers();
          state_->ungrouped_partial_handle.Append(
              local->partial_agg_partitions.TakePartition(0));
          local->partial_agg_partitions.Reset();
        } else if (!local->groups.empty()) {
          if (Status st = SpillUngroupedGlobalToPartial(local, state_.get(),
                                                        &agg_buf, &rec_buf);
              !st.ok()) {
            local->Cleanup();
            state_->Cleanup();
            return st;
          }
        }
        local->Cleanup();
      }
      return Status::Ok();
    }

    for (HashAggState* local : locals) {
      if (local->groups.empty()) {
        local->Cleanup();
        continue;
      }
      if (state_->groups.empty()) {
        state_->groups.emplace_back();
        state_->SyncGroupVecTrackedBytes();
        if (Status st = InitGroupAggBuffer(state_.get(), &state_->groups[0]);
            !st.ok()) {
          local->Cleanup();
          state_->Cleanup();
          return st;
        }
      }
      if (Status st = MergeGroupStates(state_.get(), state_->agg_specs,
                                       local->groups[0], &state_->groups[0]);
          !st.ok()) {
        local->Cleanup();
        state_->Cleanup();
        return st;
      }
      local->Cleanup();
    }
    return Status::Ok();
  }

  std::string jsonb_scratch;
  std::string key_buf;
  std::string agg_buf;
  std::string rec_buf;

  // Case 2a: At least one worker spilled raw tuples into `sink_partitions` or
  // flushed partial states into `partial_agg_partitions`. To preserve strict
  // disjointness with zero record copying or LZ4 re-compression, spill every
  // worker's resident groups into `partial_agg_partitions` and O(1)-append
  // flushed `SpillPartitionHandle`s into fixed 16-slot coordinator handles,
  // leaving `state_->groups` empty so `HashAggSource::LoadNextPartition`
  // reconciles each partition once.
  if (any_spilled) {
    state_->spilled = true;
    state_->resident_flushed_to_partial = true;
    EnsurePendingHandleSlots(state_.get());
    if (!state_->groups.empty()) {
      if (Status st = SpillResidentGroupsToPartialPartitions(
              state_.get(), state_.get(), &jsonb_scratch, &key_buf, &agg_buf,
              &rec_buf);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      state_->DestroyActiveGroups();
    }

    for (HashAggState* local : locals) {
      const bool local_has_spill =
          local->sink_partitions.NumPartitions() > 0 ||
          local->partial_agg_partitions.NumPartitions() > 0;
      if (local_has_spill) {
        if (!local->groups.empty()) {
          if (Status st = SpillResidentGroupsToPartialPartitions(
                  local, local, &jsonb_scratch, &key_buf, &agg_buf, &rec_buf);
              !st.ok()) {
            local->Cleanup();
            state_->Cleanup();
            return st;
          }
          local->DestroyActiveGroups();
        }
        if (local->sink_partitions.NumPartitions() > 0) {
          if (Status st =
                  local->sink_partitions.FlushAllAndRecord(&state_->tracker);
              !st.ok()) {
            local->Cleanup();
            state_->Cleanup();
            return st;
          }
          local->sink_partitions.ReleaseWriteBuffers();
          for (size_t p = 0; p < local->sink_partitions.NumPartitions(); ++p) {
            state_->pending_raw_handles[p].Append(
                local->sink_partitions.TakePartition(p));
          }
          local->sink_partitions.Reset();
        }
        if (local->partial_agg_partitions.NumPartitions() > 0) {
          if (Status st = local->partial_agg_partitions.FlushAllAndRecord(
                  &state_->tracker);
              !st.ok()) {
            local->Cleanup();
            state_->Cleanup();
            return st;
          }
          local->partial_agg_partitions.ReleaseWriteBuffers();
          for (size_t p = 0; p < local->partial_agg_partitions.NumPartitions();
               ++p) {
            state_->pending_partial_handles[p].Append(
                local->partial_agg_partitions.TakePartition(p));
          }
          local->partial_agg_partitions.Reset();
        }
      } else if (!local->groups.empty()) {
        if (Status st = SpillResidentGroupsToPartialPartitions(
                local, state_.get(), &jsonb_scratch, &key_buf, &agg_buf,
                &rec_buf);
            !st.ok()) {
          local->Cleanup();
          state_->Cleanup();
          return st;
        }
      }
      local->Cleanup();
    }
    return Status::Ok();
  }

  // Case 2b: No worker spilled raw tuples. Merge worker groups directly into
  // `state_->group_ht` in RAM. If `work_mem` is exceeded mid-combine, freeze
  // `state_->group_ht` in place: matching keys still merge into resident groups
  // while unseen keys stream to `state_->partial_agg_partitions[0..15]`.
  // `batch_src_states` / `batch_dst_states` flush per worker strictly BEFORE
  // `local->Cleanup()` releases `local->state_arena`.
  const CombineModeFlags combine_modes = ClassifyCombineModes(*state_);
  std::vector<const uint8_t*> batch_src_states;
  std::vector<uint8_t*> batch_dst_states;

  const uint64_t seed0 = HashSeedForDepth(0);
  for (HashAggState* local : locals) {
    batch_src_states.clear();
    batch_dst_states.clear();
    if (combine_modes.has_batch_combine) {
      batch_src_states.reserve(local->groups.size());
      batch_dst_states.reserve(local->groups.size());
    }

    uint64_t new_groups_checked = 0;
    auto merge_one_group = [&](size_t gid, uint64_t h) -> Status {
      const uint8_t* key_ptr =
          local->group_keys->RowPtr(static_cast<uint64_t>(gid));

      const uint64_t* found =
          state_->group_ht.Find(h, [&](uint64_t existing_gid) {
            return state_->group_layout.EqualCompactRows(
                state_->group_keys->RowPtr(existing_gid), key_ptr);
          });

      if (found != nullptr) {
        const size_t dst_idx = static_cast<size_t>(*found);
        if (combine_modes.has_immediate_combine) {
          if (Status st = MergeImmediateAggs(state_.get(), local->groups[gid],
                                             &state_->groups[dst_idx]);
              !st.ok()) {
            return st;
          }
        }
        if (combine_modes.has_batch_combine) {
          batch_src_states.push_back(local->groups[gid].state_buf);
          batch_dst_states.push_back(state_->groups[dst_idx].state_buf);
        }
        return Status::Ok();
      }

      if (!state_->spilled && !state_->spill_dir.empty() &&
          state_->group_keys->RowCount() > 0) {
        const uint64_t growth = NextNewGroupGrowthBytes(*state_);
        if ((growth > 0u ||
             (new_groups_checked++ & kSpillCheckStrideMask) == 0u) &&
            state_->tracker.ShouldSpill(growth)) {
          EnsurePartialAggPartitions(state_.get());
          state_->spilled = true;
        }
      }

      if (state_->spilled) {
        if (Status st =
                SerializePartialGroupRecord(*local, key_ptr, local->groups[gid],
                                            &key_buf, &agg_buf, &rec_buf);
            !st.ok()) {
          return st;
        }
        const size_t p = PartitionOfHash(h);
        if (Status st = state_->partial_agg_partitions.AppendRecord(p, rec_buf);
            !st.ok()) {
          return st;
        }
        return Status::Ok();
      }

      const uint64_t used_before = state_->tracker.UsedBytes();
      const uint64_t new_gid = state_->group_keys->AppendCompactRow(key_ptr);
      const size_t dst_idx = static_cast<size_t>(new_gid);
      state_->groups.emplace_back();
      state_->SyncGroupVecTrackedBytes();
      if (Status st =
              InitGroupAggBuffer(state_.get(), &state_->groups[dst_idx]);
          !st.ok()) {
        return st;
      }
      if (combine_modes.has_immediate_combine) {
        if (Status st = MergeImmediateAggs(state_.get(), local->groups[gid],
                                           &state_->groups[dst_idx]);
            !st.ok()) {
          return st;
        }
      }
      if (combine_modes.has_batch_combine) {
        batch_src_states.push_back(local->groups[gid].state_buf);
        batch_dst_states.push_back(state_->groups[dst_idx].state_buf);
      }
      (void)state_->group_ht.InsertUnique(h, new_gid);

      if (!state_->spill_dir.empty() &&
          state_->tracker.UsedBytes() != used_before &&
          state_->tracker.ShouldSpill()) {
        EnsurePartialAggPartitions(state_.get());
        state_->spilled = true;
      }
      return Status::Ok();
    };

    // Zero-rehash harvest: `local->group_ht` already stores each group's exact
    // `seed0` 64-bit hash alongside its `gid` payload; fall back to
    // `HashCompactRow` only if the table size diverges from `groups.size()`.
    if (local->group_ht.Size() == local->groups.size()) {
      Status merge_st = Status::Ok();
      size_t visited = 0;
      local->group_ht.ForEachEntry([&](uint64_t h, uint64_t payload) {
        if (!merge_st.ok()) {
          return;
        }
        if ((visited++ % kCancelCheckStride) == 0 &&
            state_->exec_ctx != nullptr) {
          if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
            merge_st = std::move(st);
            return;
          }
        }
        merge_st = merge_one_group(static_cast<size_t>(payload), h);
      });
      if (!merge_st.ok()) {
        local->Cleanup();
        state_->Cleanup();
        return merge_st;
      }
    } else {
      for (size_t gid = 0; gid < local->groups.size(); ++gid) {
        if ((gid % kCancelCheckStride) == 0 && state_->exec_ctx != nullptr) {
          if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
            local->Cleanup();
            state_->Cleanup();
            return st;
          }
        }
        const uint8_t* key_ptr =
            local->group_keys->RowPtr(static_cast<uint64_t>(gid));
        const uint64_t h =
            state_->group_layout.HashCompactRow(key_ptr, seed0, &jsonb_scratch);
        if (Status st = merge_one_group(gid, h); !st.ok()) {
          local->Cleanup();
          state_->Cleanup();
          return st;
        }
      }
    }

    if (combine_modes.has_batch_combine && !batch_src_states.empty()) {
      if (Status st = RunBatchCombines(state_.get(), batch_src_states,
                                       batch_dst_states);
          !st.ok()) {
        local->Cleanup();
        state_->Cleanup();
        return st;
      }
      if (!state_->spilled && !state_->spill_dir.empty() &&
          state_->group_keys->RowCount() > 0 && state_->tracker.ShouldSpill()) {
        EnsurePartialAggPartitions(state_.get());
        state_->spilled = true;
      }
    }

    local->Cleanup();
  }

  return Status::Ok();
}

// =============================================================================
// HashAggSink::CombineAndFinalizeTypedParallel
// =============================================================================

Result<bool> HashAggSink::CombineAndFinalizeTypedParallel(
    std::span<HashAggSink*> worker_sinks, uint32_t effective_workers) {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashAggSink::CombineAndFinalizeTypedParallel called with null state");
  }
  if (!layout_status_.ok()) {
    return layout_status_;
  }
  if (state_->finalized) {
    return true;
  }
  if (worker_sinks.empty()) {
    return false;
  }

  // Guardrails G1/G2: bypass radix partitioning completely when sequential,
  // nested inside a pool worker, ungrouped global aggregate (O(W) 1-row merge),
  // or below the minimum parallel-finalize group threshold.
  constexpr size_t kMinParallelFinalizeGroups = 2048;
  if (effective_workers <= 1 || exec_ctx_ == nullptr ||
      exec_ctx_->services.scheduler == nullptr ||
      CooperativeScheduler::InParallelWorker() || state_->NumKeyCols() == 0) {
    return false;
  }

  std::vector<HashAggState*> locals;
  locals.reserve(worker_sinks.size());
  bool any_spilled = state_->spilled || state_->resident_flushed_to_partial;
  size_t total_local_groups = state_->groups.size();
  uint64_t extra_input_rows = 0;

  for (HashAggSink* hs : worker_sinks) {
    if (hs->state_ == nullptr) {
      continue;
    }
    if (!hs->layout_status_.ok()) {
      return hs->layout_status_;
    }
    HashAggState* local = hs->state_.get();
    extra_input_rows += local->total_input_rows;
    total_local_groups += local->groups.size();
    if (local->spilled || local->resident_flushed_to_partial) {
      any_spilled = true;
    }
    locals.push_back(local);
  }

  if (locals.empty()) {
    return false;
  }

  if (!any_spilled && total_local_groups < kMinParallelFinalizeGroups) {
    return false;
  }

  if (state_->output_types.size() != state_->num_group_cols +
                                         state_->agg_specs.size() +
                                         state_->num_grouping_funcs) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashAggSink::CombineAndFinalizeParallel: schema arity mismatch");
  }

  auto cleanup_all = [&]() noexcept {
    for (HashAggState* local : locals) {
      if (local != nullptr) {
        local->Cleanup();
      }
    }
    state_->Cleanup();
  };

  state_->total_input_rows += extra_input_rows;
  for (HashAggState* local : locals) {
    if (state_->telemetry != nullptr && state_->plan_node != nullptr &&
        local->tracker.PeakBytes() > 0) {
      state_->telemetry->RecordMemoryStats(state_->plan_node,
                                           local->tracker.PeakBytes(), 0, 0);
    }
  }

  // Build unified list of input states (`state_` if non-empty + all `locals`).
  std::vector<HashAggState*> inputs;
  inputs.reserve(locals.size() + 1);
  if (!state_->groups.empty() ||
      state_->partial_agg_partitions.NumPartitions() > 0 ||
      state_->sink_partitions.NumPartitions() > 0) {
    inputs.push_back(state_.get());
  }
  for (HashAggState* local : locals) {
    inputs.push_back(local);
  }

  const uint32_t pool_workers =
      exec_ctx_->services.scheduler->RecommendedParallelWorkers(
          exec_ctx_->CurrentWorkloadTier(), effective_workers);
  auto check_cancelled = [ctx = exec_ctx_]() -> Status {
    return (ctx != nullptr) ? ctx->CheckCancelled() : Status::Ok();
  };

  // ---------------------------------------------------------------------------
  // Path A: Spilled Parallel Radix Combine & Finalize (Zero-Copy)
  // ---------------------------------------------------------------------------
  if (any_spilled) {
    // Phase 1: Spill every input state's resident groups into its OWN
    // `partial_agg_partitions` (sharing its single `worker_spill_file`) and
    // flush + release all partition write buffers concurrently across workers.
    const uint32_t spill_w =
        static_cast<uint32_t>(std::min<size_t>(pool_workers, inputs.size()));
    std::atomic<size_t> next_in{0};

    Status p1_st = exec_ctx_->services.scheduler->RunParallel(
        spill_w, exec_ctx_->CurrentWorkloadTier(), check_cancelled,
        [&](uint32_t /*wid*/) -> Status {
          std::string jsonb_scratch;
          std::string key_buf;
          std::string agg_buf;
          std::string rec_buf;

          while (true) {
            const size_t idx = next_in.fetch_add(1, std::memory_order_relaxed);
            if (idx >= inputs.size()) {
              break;
            }
            HashAggState* src = inputs[idx];
            if (!src->groups.empty()) {
              if (Status st = SpillResidentGroupsToPartialPartitions(
                      src, src, &jsonb_scratch, &key_buf, &agg_buf, &rec_buf);
                  !st.ok()) {
                return st;
              }
              src->DestroyActiveGroups();
            }
            if (src->sink_partitions.NumPartitions() > 0) {
              if (Status st = src->sink_partitions.FlushAll(); !st.ok()) {
                return st;
              }
              src->sink_partitions.ReleaseWriteBuffers();
            }
            if (src->partial_agg_partitions.NumPartitions() > 0) {
              if (Status st = src->partial_agg_partitions.FlushAll();
                  !st.ok()) {
                return st;
              }
              src->partial_agg_partitions.ReleaseWriteBuffers();
            }
          }
          return Status::Ok();
        });

    if (!p1_st.ok()) {
      cleanup_all();
      return p1_st;
    }

    // Phase 2: O(16 * W) zero-copy handle handoff on the coordinator thread.
    // All worker blocks are already flushed in Phase 1, so
    // `FlushAllAndRecord(&state_->tracker)` records exact spill deltas with
    // zero disk I/O, zero coordinator spill files, and zero LZ4 re-compression.
    EnsurePendingHandleSlots(state_.get());
    for (HashAggState* local : locals) {
      if (local->sink_partitions.NumPartitions() > 0) {
        if (Status st =
                local->sink_partitions.FlushAllAndRecord(&state_->tracker);
            !st.ok()) {
          cleanup_all();
          return st;
        }
        local->sink_partitions.ReleaseWriteBuffers();
        for (size_t p = 0; p < local->sink_partitions.NumPartitions(); ++p) {
          state_->pending_raw_handles[p].Append(
              local->sink_partitions.TakePartition(p));
        }
        local->sink_partitions.Reset();
      }
      if (local->partial_agg_partitions.NumPartitions() > 0) {
        if (Status st = local->partial_agg_partitions.FlushAllAndRecord(
                &state_->tracker);
            !st.ok()) {
          cleanup_all();
          return st;
        }
        local->partial_agg_partitions.ReleaseWriteBuffers();
        for (size_t p = 0; p < local->partial_agg_partitions.NumPartitions();
             ++p) {
          state_->pending_partial_handles[p].Append(
              local->partial_agg_partitions.TakePartition(p));
        }
        local->partial_agg_partitions.Reset();
      }
      local->Cleanup();
    }

    state_->spilled = true;
    state_->resident_flushed_to_partial = true;
    if (Status fin_st = Finalize(); !fin_st.ok()) {
      state_->Cleanup();
      return fin_st;
    }
    return true;
  }

  // ---------------------------------------------------------------------------
  // Path B: In-Memory 16-Way Radix-Partitioned Parallel Finalize
  // ---------------------------------------------------------------------------
  struct GroupRef {
    uint32_t gid = 0;
    uint64_t hash = 0;
  };

  // Phase 1: Parallel per-input hashing and 16-way index classification
  // (zero row/state copying; workers only hash their own `group_keys`).
  const size_t num_inputs = inputs.size();
  std::vector<std::array<std::vector<GroupRef>, HashAggState::kNumPartitions>>
      part_refs(num_inputs);
  const uint64_t seed0 = HashSeedForDepth(0);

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
          const HashAggState* src = inputs[idx];
          const size_t n_groups = src->groups.size();
          if (n_groups == 0 || src->group_keys == nullptr) {
            continue;
          }

          // Phase 1 zero-rehash harvest: `src->group_ht` already holds the
          // exact `seed0` 64-bit hash for every group `gid`, eliminating
          // `RowPtr` + `HashCompactRow` per worker group (falling back to
          // `HashCompactRow` only if table size diverges from `groups.size()`).
          auto& buckets = part_refs[idx];
          if (src->group_ht.Size() == n_groups) {
            Status cancel_st = Status::Ok();
            size_t visited = 0;
            src->group_ht.ForEachEntry([&](uint64_t h, uint64_t payload) {
              if (!cancel_st.ok()) {
                return;
              }
              if ((visited++ % kCancelCheckStride) == 0 &&
                  exec_ctx_ != nullptr) {
                if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                  cancel_st = std::move(st);
                  return;
                }
              }
              buckets[PartitionOfHash(h)].push_back(
                  GroupRef{static_cast<uint32_t>(payload), h});
            });
            if (!cancel_st.ok()) {
              return cancel_st;
            }
          } else {
            for (size_t gid = 0; gid < n_groups; ++gid) {
              if ((gid % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
                if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                  return st;
                }
              }
              const uint8_t* key_ptr =
                  src->group_keys->RowPtr(static_cast<uint64_t>(gid));
              const uint64_t h = state_->group_layout.HashCompactRow(
                  key_ptr, seed0, &jsonb_scratch);
              buckets[PartitionOfHash(h)].push_back(
                  GroupRef{static_cast<uint32_t>(gid), h});
            }
          }
        }
        return Status::Ok();
      });

  if (!hash_st.ok()) {
    cleanup_all();
    return hash_st;
  }

  const CombineModeFlags combine_modes = ClassifyCombineModes(*state_);

  // Phase 2: Dynamically claim radix partitions `p in [0..15]` across workers,
  // merging into isolated partition-local `HashAggState`s with scaled
  // `work_mem` and finalizing each partition directly into its own
  // `TupleDataCollection` (or spilling overflow to depth-1 `PendingPartition`s
  // with per-partition spill counters to avoid concurrent `RecordSpill` races).
  const uint32_t part_w = static_cast<uint32_t>(
      std::min<size_t>(pool_workers, HashAggState::kNumPartitions));
  const uint64_t part_work_mem = ComputeParallelWorkerWorkMem(*state_, part_w);

  std::array<std::unique_ptr<HashAggState>, HashAggState::kNumPartitions>
      part_states;
  std::array<std::vector<HashAggState::PendingPartition>,
             HashAggState::kNumPartitions>
      part_pending;
  std::array<uint64_t, HashAggState::kNumPartitions> part_spill_bytes{};
  std::array<uint64_t, HashAggState::kNumPartitions> part_spill_uncomp{};
  std::array<uint32_t, HashAggState::kNumPartitions> part_spill_runs{};

  // Pre-create the stage group on the coordinator thread strictly BEFORE
  // launching parallel workers so `stage_group_` is never mutated concurrently.
  auto stage_group = state_->tracker.EnsureStageGroup();
  std::atomic<size_t> next_part{0};

  Status part_st = exec_ctx_->services.scheduler->RunParallel(
      part_w, exec_ctx_->CurrentWorkloadTier(), check_cancelled,
      [&](uint32_t /*wid*/) -> Status {
        std::string jsonb_scratch;
        std::string key_buf;
        std::string agg_buf;
        std::string rec_buf;
        std::vector<const uint8_t*> batch_src_states;
        std::vector<uint8_t*> batch_dst_states;

        while (true) {
          const size_t p = next_part.fetch_add(1, std::memory_order_relaxed);
          if (p >= HashAggState::kNumPartitions) {
            break;
          }

          size_t total_refs = 0;
          size_t max_input_refs = 0;
          for (size_t i = 0; i < num_inputs; ++i) {
            const size_t n = part_refs[i][p].size();
            total_refs += n;
            max_input_refs = std::max(max_input_refs, n);
          }
          if (total_refs == 0) {
            continue;
          }

          // Construct partition-local `HashAggState` with `telemetry = nullptr`
          // so coordinator folds peak RAM & spill deltas once without races.
          // Attach to the parent stage group so 16 radix partitions count as 1
          // global arbitration slot rather than 16.
          auto ps =
              std::make_unique<HashAggState>(state_->exec_ctx, /*tel=*/nullptr,
                                             /*node=*/nullptr, part_work_mem);
          ps->tracker.AttachStageGroup(stage_group);
          CopyHashAggStateMetadata(*state_, ps.get());

          // Pre-size partition `group_ht` and `groups` using `max_input_refs`
          // (exact lower bound on distinct groups in partition `p`, since keys
          // within each worker input are already deduplicated), strictly
          // bounded to 1/4 of partition budget so tight `work_mem` never
          // triggers false premature depth-1 spills.
          uint64_t max_ht_bytes =
              (part_work_mem > 0u)
                  ? (std::min(part_work_mem,
                              ps->tracker.EffectiveWorkMemBytes()) /
                     4u)
                  : kDefaultMaxPreSizeHtBytes;
          if (ps->tracker.Root() != nullptr &&
              ps->tracker.Root()->MaxQueryMemoryBytes() > 0u) {
            max_ht_bytes = std::min(
                max_ht_bytes, ps->tracker.Root()->MaxQueryMemoryBytes() / 4u);
          }
          const uint64_t planned_ht_bytes =
              PlannedReserveBoundedBytes(max_input_refs, max_ht_bytes);
          if (planned_ht_bytes > 0u &&
              !ps->tracker.ShouldSpill(planned_ht_bytes)) {
            ps->group_ht.ReserveBounded(max_input_refs, max_ht_bytes);
          }
          const size_t max_groups_by_budget =
              static_cast<size_t>(max_ht_bytes / sizeof(HashAggGroupState));
          const size_t reserve_groups =
              std::min<size_t>({max_input_refs, kMaxEstimatedPreSizeEntries,
                                max_groups_by_budget});
          if (reserve_groups > 0u) {
            const uint64_t groups_bytes =
                static_cast<uint64_t>(reserve_groups) *
                sizeof(HashAggGroupState);
            if (!ps->tracker.ShouldSpill(groups_bytes)) {
              ps->groups.reserve(reserve_groups);
              ps->SyncGroupVecTrackedBytes();
            }
          }

          const uint64_t seed1 = HashSeedForDepth(1);
          batch_src_states.clear();
          batch_dst_states.clear();
          if (combine_modes.has_batch_combine) {
            batch_src_states.reserve(total_refs);
            batch_dst_states.reserve(total_refs);
          }

          uint64_t new_groups_checked = 0;
          for (size_t i = 0; i < num_inputs; ++i) {
            const HashAggState* src = inputs[i];
            const auto& refs = part_refs[i][p];
            for (size_t ri = 0; ri < refs.size(); ++ri) {
              if ((ri % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
                if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                  ps->Cleanup();
                  return st;
                }
              }

              const GroupRef& ref = refs[ri];
              const uint8_t* key_ptr = src->group_keys->RowPtr(ref.gid);
              const uint64_t* found =
                  ps->group_ht.Find(ref.hash, [&](uint64_t existing_gid) {
                    return ps->group_layout.EqualCompactRows(
                        ps->group_keys->RowPtr(existing_gid), key_ptr);
                  });

              if (found != nullptr) {
                const size_t dst_idx = static_cast<size_t>(*found);
                if (combine_modes.has_immediate_combine) {
                  if (Status st = MergeImmediateAggs(
                          ps.get(), src->groups[ref.gid], &ps->groups[dst_idx]);
                      !st.ok()) {
                    ps->Cleanup();
                    return st;
                  }
                }
                if (combine_modes.has_batch_combine) {
                  batch_src_states.push_back(src->groups[ref.gid].state_buf);
                  batch_dst_states.push_back(ps->groups[dst_idx].state_buf);
                }
                continue;
              }

              if (!ps->spilled && !ps->spill_dir.empty() &&
                  ps->group_keys->RowCount() > 0) {
                const uint64_t growth = NextNewGroupGrowthBytes(*ps);
                if ((growth > 0u ||
                     (new_groups_checked++ & kSpillCheckStrideMask) == 0u) &&
                    ps->tracker.ShouldSpill(growth)) {
                  EnsurePartialAggPartitions(ps.get());
                  ps->spilled = true;
                }
              }

              if (ps->spilled) {
                // Partition-Freeze overflow: stream unseen keys into depth-1
                // sub-partitions keyed by `seed1` so resident groups stay 100%
                // disjoint from spilled partial records.
                if (Status st = SerializePartialGroupRecord(
                        *src, key_ptr, src->groups[ref.gid], &key_buf, &agg_buf,
                        &rec_buf);
                    !st.ok()) {
                  ps->Cleanup();
                  return st;
                }
                const uint64_t h1 = ps->group_layout.HashCompactRow(
                    key_ptr, seed1, &jsonb_scratch);
                if (Status st = ps->partial_agg_partitions.AppendRecord(
                        PartitionOfHash(h1), rec_buf);
                    !st.ok()) {
                  ps->Cleanup();
                  return st;
                }
                continue;
              }

              const uint64_t used_before = ps->tracker.UsedBytes();
              const uint64_t new_gid =
                  ps->group_keys->AppendCompactRow(key_ptr);
              const size_t dst_idx = static_cast<size_t>(new_gid);
              ps->groups.emplace_back();
              ps->SyncGroupVecTrackedBytes();
              if (Status st =
                      InitGroupAggBuffer(ps.get(), &ps->groups[dst_idx]);
                  !st.ok()) {
                ps->Cleanup();
                return st;
              }
              if (combine_modes.has_immediate_combine) {
                if (Status st = MergeImmediateAggs(
                        ps.get(), src->groups[ref.gid], &ps->groups[dst_idx]);
                    !st.ok()) {
                  ps->Cleanup();
                  return st;
                }
              }
              if (combine_modes.has_batch_combine) {
                batch_src_states.push_back(src->groups[ref.gid].state_buf);
                batch_dst_states.push_back(ps->groups[dst_idx].state_buf);
              }
              (void)ps->group_ht.InsertUnique(ref.hash, new_gid);

              if (!ps->spill_dir.empty() &&
                  ps->tracker.UsedBytes() != used_before &&
                  ps->tracker.ShouldSpill()) {
                EnsurePartialAggPartitions(ps.get());
                ps->spilled = true;
              }
            }
          }

          if (combine_modes.has_batch_combine && !batch_src_states.empty()) {
            if (Status st = RunBatchCombines(ps.get(), batch_src_states,
                                             batch_dst_states);
                !st.ok()) {
              ps->Cleanup();
              return st;
            }
          }

          // Finalize partition `p`'s resident groups directly into
          // `ps->active_results` and release `group_ht`/`state_arena`/`groups`.
          if (Status st = FinalizeActiveGroupsToResults(ps.get()); !st.ok()) {
            ps->Cleanup();
            return st;
          }

          // Flush any depth-1 overflow partial partitions for `HashAggSource`.
          if (ps->spilled && ps->partial_agg_partitions.NumPartitions() > 0) {
            if (Status st = ps->partial_agg_partitions.FlushAll(); !st.ok()) {
              ps->Cleanup();
              return st;
            }
            ps->partial_agg_partitions.ReleaseWriteBuffers();
            for (size_t sp = 0; sp < ps->partial_agg_partitions.NumPartitions();
                 ++sp) {
              SpillPartitionHandle pf =
                  ps->partial_agg_partitions.TakePartition(sp);
              if (pf.Empty()) {
                continue;
              }
              part_spill_bytes[p] += pf.TotalDiskBytes();
              part_spill_uncomp[p] += pf.TotalUncompressedBytes();
              ++part_spill_runs[p];
              part_pending[p].push_back(HashAggState::PendingPartition{
                  SpillPartitionHandle{}, std::move(pf), /*depth=*/1});
            }
            ps->partial_agg_partitions.Reset();
            ps->worker_spill_file.reset();
          }

          part_states[p] = std::move(ps);
        }
        return Status::Ok();
      });

  if (!part_st.ok()) {
    for (auto& ps : part_states) {
      if (ps != nullptr) {
        ps->Cleanup();
      }
    }
    for (auto& pend : part_pending) {
      for (auto& pp : pend) {
        pp.raw_part.Reset();
        pp.partial_part.Reset();
      }
      pend.clear();
    }
    cleanup_all();
    return part_st;
  }

  // Phase 3: Coordinator zero-copy assembly. Release all worker inputs and
  // coordinator active groups first, then transfer completed per-partition
  // `TupleDataCollection`s directly onto `state_->tracker`.
  for (HashAggState* local : locals) {
    local->Cleanup();
  }
  state_->DestroyActiveGroups();

  state_->partitioned_results.reserve(HashAggState::kNumPartitions);
  for (size_t p = 0; p < HashAggState::kNumPartitions; ++p) {
    if (part_states[p] != nullptr) {
      if (state_->telemetry != nullptr && state_->plan_node != nullptr &&
          part_states[p]->tracker.PeakBytes() > 0) {
        state_->telemetry->RecordMemoryStats(
            state_->plan_node, part_states[p]->tracker.PeakBytes(), 0, 0);
      }
      if (part_states[p]->active_results != nullptr &&
          part_states[p]->active_results->RowCount() > 0) {
        part_states[p]->active_results->RebindTracker(&state_->tracker);
        state_->partitioned_results.push_back(
            std::move(part_states[p]->active_results));
      }
      if (!part_pending[p].empty()) {
        state_->spilled = true;
        state_->tracker.RecordSpill(part_spill_uncomp[p], part_spill_bytes[p],
                                    part_spill_runs[p]);
        for (auto& pp : part_pending[p]) {
          state_->pending_partitions.push_back(std::move(pp));
        }
        part_pending[p].clear();
      }
      part_states[p]->Cleanup();
    } else if (!part_pending[p].empty()) {
      state_->spilled = true;
      state_->tracker.RecordSpill(part_spill_uncomp[p], part_spill_bytes[p],
                                  part_spill_runs[p]);
      for (auto& pp : part_pending[p]) {
        state_->pending_partitions.push_back(std::move(pp));
      }
      part_pending[p].clear();
    }
  }

  state_->ReportTelemetry();
  state_->finalized = true;
  return true;
}

}  // namespace rocksql
