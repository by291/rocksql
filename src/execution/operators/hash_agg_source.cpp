// =============================================================================
// execution/operators/hash_agg_source.cpp — Spilled Partition Load & Sources
// =============================================================================
//
// Implements spilled partition replay and post-breaker output streaming for
// `HashAgg`:
//   - `LoadSingleHashAggPartition`: replays both spilled partial-agg records
//     and raw spilled tuples for one `PendingPartition` with recursive
//     Partition-Freeze skew splitting up to `kMaxPartitionDepth` and immediate
//     parent-file unlinking.
//   - `HashAggSource`: sequential streaming drain over `active_results`,
//     zero-copy `partitioned_results`, and `pending_partitions`.
//   - `HashAggGlobalState` & `HashAggWorkerSource`: lock-free parallel drain
//     over resident result slices plus concurrent work-stealing over spilled
//     `pending_partitions`.
// =============================================================================

#include "execution/operators/hash_agg_internal.hpp"

#include "common/obs/logging.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocksql {

using hash_agg_detail::AlignedScratchBuf;
using hash_agg_detail::ComputeParallelWorkerWorkMem;
using hash_agg_detail::CopyHashAggStateMetadata;
using hash_agg_detail::DeserializeAndCombinePartialAggs;
using hash_agg_detail::FinalizeActiveGroupsToResults;
using hash_agg_detail::HashSeedForDepth;
using hash_agg_detail::HasUnboundedDynamicBytesAgg;
using hash_agg_detail::InitGroupAggBuffer;
using hash_agg_detail::kCancelCheckStride;
using hash_agg_detail::NextNewGroupGrowthBytes;
using hash_agg_detail::PartitionOfHash;
using hash_agg_detail::ReadLenPrefixedBytes;
using hash_agg_detail::RunAggUpdateBatchWithTracking;
using hash_agg_detail::UpdateGroupAggregate;

// =============================================================================
// Spilled Partition Aggregation
// =============================================================================

namespace {

// Aggregates one spilled `PendingPartition` (replaying both `partial_part` and
// raw `raw_part`) into `state->active_results`, pushing any recursive
// Partition-Freeze skew children onto `*out_children` and releasing consumed
// parent handles immediately so backing files unlink promptly.
Status LoadSingleHashAggPartition(
    HashAggState* state, HashAggState::PendingPartition&& part,
    std::vector<HashAggState::PendingPartition>* out_children) {
  const RowLayout& group_layout = state->group_layout;
  const RowLayout& spill_layout = state->spill_layout;
  const size_t g = state->NumKeyCols();
  const size_t agg_count = state->agg_specs.size();

  DataChunk batch;
  batch.Initialize(spill_layout.types(), kStandardVectorSize);

  std::vector<std::vector<const Vector*>> agg_arg_ptrs(agg_count);
  std::vector<std::vector<const Vector*>> agg_order_ptrs(agg_count);
  std::vector<const Vector*> agg_filter_ptrs(agg_count, nullptr);
  for (size_t j = 0; j < agg_count; ++j) {
    const size_t base_col = state->arg_col_offsets[j];
    const size_t arity = state->agg_specs[j].arg_types.size();
    agg_arg_ptrs[j].reserve(arity);
    for (size_t a = 0; a < arity; ++a) {
      agg_arg_ptrs[j].push_back(&batch.data(base_col + a));
    }
    if (j < state->order_col_offsets.size() &&
        state->order_col_offsets[j] != HashAggState::kInvalidColOffset &&
        j < state->agg_order_keys.size()) {
      const size_t ord_base = state->order_col_offsets[j];
      const size_t ord_arity = state->agg_order_keys[j].size();
      agg_order_ptrs[j].reserve(ord_arity);
      for (size_t k = 0; k < ord_arity; ++k) {
        agg_order_ptrs[j].push_back(&batch.data(ord_base + k));
      }
    }
    if (j < state->filter_col_offsets.size() &&
        state->filter_col_offsets[j] != HashAggState::kInvalidColOffset) {
      agg_filter_ptrs[j] = &batch.data(state->filter_col_offsets[j]);
    }
  }

  std::vector<std::vector<Vector>> agg_distinct_vecs(agg_count);
  std::string jsonb_scratch;

  state->DestroyActiveGroups();
  if (state->active_results != nullptr) {
    state->active_results->Reset();
  }

  const uint64_t seed = HashSeedForDepth(part.depth + 1);
  bool part_frozen = false;
  // Share ONE `SpillBackingFile` across `child_partitions` and
  // `child_partial_partitions` (1 OS fd instead of 32 OS fds per skew split).
  std::shared_ptr<SpillBackingFile> child_spill_file;
  PartitionedSpillWriter child_partitions;
  PartitionedSpillWriter child_partial_partitions;
  bool logged_max_depth_hit = false;

  auto maybe_log_max_depth_hit = [&]() {
    if (!logged_max_depth_hit &&
        part.depth >= HashAggState::kMaxPartitionDepth) {
      logged_max_depth_hit = true;
      RSQL_LOG_EVERY_N_MS(
          EXEC, WARN, 5000, "hash_agg_max_partition_depth_hit",
          KV("depth", part.depth),
          KV("max_depth", HashAggState::kMaxPartitionDepth),
          KV("groups", state->group_keys->RowCount()),
          KV("used_bytes", state->tracker.UsedBytes()),
          KV("work_mem_bytes", state->tracker.EffectiveWorkMemBytes()));
    }
  };

  auto freeze_partition = [&]() {
    const SpillCompressionCodec compress =
        SpillCompressionForExec(state->exec_ctx);
    SpillEngine* engine = SpillEngineForExec(state->exec_ctx);
    const std::string child_prefix = fmt::format("hashagg_d{}", part.depth + 1);
    child_spill_file = std::make_shared<SpillBackingFile>(state->spill_dir,
                                                          child_prefix, engine);
    child_partitions.Init(HashAggState::kNumPartitions, state->spill_dir,
                          child_prefix, compress, engine,
                          &state->spill_scratch_pool, child_spill_file);
    child_partial_partitions.Init(
        HashAggState::kNumPartitions, state->spill_dir, child_prefix, compress,
        engine, &state->spill_scratch_pool, child_spill_file);
    part_frozen = true;
  };

  // Phase A: Replay spilled partial aggregate states (`part.partial_part`)
  // from parallel worker combines into `state->group_ht` / `state->groups`.
  if (!part.partial_part.Empty()) {
    AlignedScratchBuf tmp_agg_buf;
    tmp_agg_buf.Allocate(state->group_state_bytes, state->group_state_align);

    RowLayout::RowBuffer key_buf;
    {
      SpillPartitionHandle::Reader p_reader =
          part.partial_part.NewReader(&state->spill_scratch_pool);
      if (!p_reader.status().ok()) {
        return p_reader.status();
      }

      size_t p_seen = 0;
      while (p_reader.Valid()) {
        if ((p_seen % kCancelCheckStride) == 0 && state->exec_ctx != nullptr) {
          if (Status st = state->exec_ctx->CheckCancelled(); !st.ok()) {
            return st;
          }
        }

        const std::string_view rec = p_reader.Payload();
        size_t off = 0;
        std::string_view key_bytes;
        if (Status st = ReadLenPrefixedBytes(rec, &off, &key_bytes); !st.ok()) {
          return st;
        }
        if (Status st =
                group_layout.DeserializeRowToBuffer(key_bytes, &key_buf);
            !st.ok()) {
          return st;
        }

        const uint8_t* key_ptr = key_buf.Data();
        const uint64_t h =
            group_layout.HashCompactRow(key_ptr, seed, &jsonb_scratch);

        const uint64_t* found =
            state->group_ht.Find(h, [&](uint64_t existing_gid) {
              return group_layout.EqualCompactRows(
                  state->group_keys->RowPtr(existing_gid), key_ptr);
            });

        size_t group_idx = 0;
        if (found != nullptr) {
          group_idx = static_cast<size_t>(*found);
        } else {
          if (!part_frozen && state->group_keys->RowCount() > 0 &&
              state->tracker.ShouldSpill(NextNewGroupGrowthBytes(*state))) {
            if (part.depth < HashAggState::kMaxPartitionDepth) {
              freeze_partition();
            } else {
              maybe_log_max_depth_hit();
            }
          }

          if (part_frozen) {
            const size_t c_idx = PartitionOfHash(h);
            if (Status st = child_partial_partitions.AppendRecord(c_idx, rec);
                !st.ok()) {
              return st;
            }
            ++p_seen;
            p_reader.Next();
            continue;
          }

          const uint64_t new_gid = state->group_keys->AppendCompactRow(key_ptr);
          group_idx = static_cast<size_t>(new_gid);
          state->groups.emplace_back();
          state->SyncGroupVecTrackedBytes();
          if (Status init_st =
                  InitGroupAggBuffer(state, &state->groups[group_idx]);
              !init_st.ok()) {
            return init_st;
          }
          (void)state->group_ht.InsertUnique(h, new_gid);

          if (!part_frozen && state->group_keys->RowCount() > 0 &&
              part.depth < HashAggState::kMaxPartitionDepth &&
              state->tracker.ShouldSpill()) {
            freeze_partition();
          }
        }

        if (Status st = DeserializeAndCombinePartialAggs(
                state, rec, &off, tmp_agg_buf.ptr, &state->groups[group_idx]);
            !st.ok()) {
          return st;
        }

        if (off != rec.size()) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "HashAgg: trailing bytes in partial agg spill record");
        }

        if (!part_frozen && state->group_keys->RowCount() > 0 &&
            part.depth < HashAggState::kMaxPartitionDepth &&
            state->tracker.ShouldSpill()) {
          freeze_partition();
        }

        ++p_seen;
        p_reader.Next();
      }
      if (!p_reader.status().ok()) {
        return p_reader.status();
      }
    }

    part.partial_part.Reset();
  }

  // Phase B: Replay spilled raw tuples (`part.raw_part`) into the SAME
  // `state->group_ht` / `state->groups`.
  if (!part.raw_part.Empty()) {
    SpillPartitionHandle::Reader reader =
        part.raw_part.NewReader(&state->spill_scratch_pool);
    if (!reader.status().ok()) {
      return reader.status();
    }

    const bool has_unbounded_dynamic_agg =
        HasUnboundedDynamicBytesAgg(state->agg_specs);
    std::string spill_buf;
    std::vector<uint64_t> batch_hashes;
    std::vector<uint32_t> batch_active_rows;
    std::vector<size_t> batch_group_ids;
    std::vector<uint8_t*> batch_active_states;
    std::vector<uint32_t> batch_filtered_rows;
    std::vector<uint8_t*> batch_filtered_states;
    UnifiedVectorFormat key_fmt;
    size_t records_seen = 0;

    while (reader.Valid()) {
      if ((records_seen % kCancelCheckStride) == 0 &&
          state->exec_ctx != nullptr) {
        if (Status st = state->exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      for (auto& dv : agg_distinct_vecs) {
        dv.clear();
      }

      batch.Reset();
      size_t batch_rows = 0;

      while (reader.Valid() && batch_rows < kStandardVectorSize) {
        const std::string_view payload = reader.Payload();
        if (Status st = spill_layout.DeserializeRowToChunkAt(
                payload, 0, spill_layout.column_count(), &batch, batch_rows, 0);
            !st.ok()) {
          return st;
        }
        ++batch_rows;
        ++records_seen;
        reader.Next();
      }
      if (!reader.status().ok()) {
        return reader.status();
      }
      batch.SetCardinality(batch_rows);

      for (size_t j = 0; j < agg_count; ++j) {
        if (!state->agg_specs[j].is_distinct ||
            state->agg_specs[j].has_order_by) {
          continue;
        }
        const size_t base_col = state->arg_col_offsets[j];
        const size_t arity = state->agg_specs[j].arg_types.size();
        agg_distinct_vecs[j].clear();
        agg_distinct_vecs[j].reserve(1 + arity);
        agg_distinct_vecs[j].emplace_back(Value::MakeInt8(0));
        for (size_t a = 0; a < arity; ++a) {
          agg_distinct_vecs[j].push_back(batch.data(base_col + a));
        }
      }

      const std::span<const Vector> gb_span = batch.columns().subspan(0, g);
      batch_hashes.resize(batch_rows);
      group_layout.HashVectorTupleBatch(gb_span, batch_rows, seed,
                                        batch_hashes.data(), &jsonb_scratch,
                                        &key_fmt);

      constexpr size_t kPrefetchDist = 16;

      if (has_unbounded_dynamic_agg) {
        for (size_t r = 0; r < batch_rows; ++r) {
          if (r + kPrefetchDist < batch_rows) {
            state->group_ht.PrefetchGroup(batch_hashes[r + kPrefetchDist]);
          }
          const uint64_t h = batch_hashes[r];

          const uint64_t* found =
              state->group_ht.Find(h, [&](uint64_t existing_gid) {
                return group_layout.EqualCompactRowRangeToVectors(
                    state->group_keys->RowPtr(existing_gid), 0, gb_span, r);
              });

          size_t group_idx = 0;
          if (found != nullptr) {
            group_idx = static_cast<size_t>(*found);
          } else {
            if (!part_frozen && state->group_keys->RowCount() > 0 &&
                state->tracker.ShouldSpill(NextNewGroupGrowthBytes(*state))) {
              if (part.depth < HashAggState::kMaxPartitionDepth) {
                freeze_partition();
              } else {
                maybe_log_max_depth_hit();
              }
            }

            if (part_frozen) {
              if (Status st = spill_layout.SerializeVectorTuple(batch.columns(),
                                                                r, &spill_buf);
                  !st.ok()) {
                return st;
              }
              const size_t c_idx = PartitionOfHash(h);
              if (Status st = child_partitions.AppendRecord(c_idx, spill_buf);
                  !st.ok()) {
                return st;
              }
              continue;
            }

            const uint64_t new_gid =
                state->group_keys->AppendRowFromVectors(gb_span, r);
            group_idx = static_cast<size_t>(new_gid);
            state->groups.emplace_back();
            state->SyncGroupVecTrackedBytes();
            if (Status init_st =
                    InitGroupAggBuffer(state, &state->groups[group_idx]);
                !init_st.ok()) {
              return init_st;
            }
            (void)state->group_ht.InsertUnique(h, new_gid);

            if (!part_frozen && state->group_keys->RowCount() > 0 &&
                part.depth < HashAggState::kMaxPartitionDepth &&
                state->tracker.ShouldSpill()) {
              freeze_partition();
            }
          }

          for (size_t j = 0; j < agg_count; ++j) {
            if (Status st = UpdateGroupAggregate(
                    state, j, group_idx, agg_arg_ptrs[j], agg_order_ptrs[j],
                    agg_filter_ptrs[j], &agg_distinct_vecs[j], r,
                    &jsonb_scratch, &spill_buf);
                !st.ok()) {
              return st;
            }
          }

          if (!part_frozen && state->group_keys->RowCount() > 0 &&
              part.depth < HashAggState::kMaxPartitionDepth &&
              state->tracker.ShouldSpill()) {
            freeze_partition();
          }
        }
        continue;
      }

      batch_active_rows.clear();
      batch_group_ids.clear();
      batch_active_states.clear();
      batch_active_rows.reserve(batch_rows);
      batch_group_ids.reserve(batch_rows);
      batch_active_states.reserve(batch_rows);

      for (size_t r = 0; r < batch_rows; ++r) {
        if (r + kPrefetchDist < batch_rows) {
          state->group_ht.PrefetchGroup(batch_hashes[r + kPrefetchDist]);
        }
        const uint64_t h = batch_hashes[r];

        const uint64_t* found =
            state->group_ht.Find(h, [&](uint64_t existing_gid) {
              return group_layout.EqualCompactRowRangeToVectors(
                  state->group_keys->RowPtr(existing_gid), 0, gb_span, r);
            });

        size_t group_idx = 0;
        if (found != nullptr) {
          group_idx = static_cast<size_t>(*found);
        } else {
          if (!part_frozen && state->group_keys->RowCount() > 0 &&
              state->tracker.ShouldSpill(NextNewGroupGrowthBytes(*state))) {
            if (part.depth < HashAggState::kMaxPartitionDepth) {
              freeze_partition();
            } else {
              maybe_log_max_depth_hit();
            }
          }

          if (part_frozen) {
            if (Status st = spill_layout.SerializeVectorTuple(batch.columns(),
                                                              r, &spill_buf);
                !st.ok()) {
              return st;
            }
            const size_t c_idx = PartitionOfHash(h);
            if (Status st = child_partitions.AppendRecord(c_idx, spill_buf);
                !st.ok()) {
              return st;
            }
            continue;
          }

          const uint64_t new_gid =
              state->group_keys->AppendRowFromVectors(gb_span, r);
          group_idx = static_cast<size_t>(new_gid);
          state->groups.emplace_back();
          state->SyncGroupVecTrackedBytes();
          if (Status init_st =
                  InitGroupAggBuffer(state, &state->groups[group_idx]);
              !init_st.ok()) {
            return init_st;
          }
          (void)state->group_ht.InsertUnique(h, new_gid);

          if (!part_frozen && state->group_keys->RowCount() > 0 &&
              part.depth < HashAggState::kMaxPartitionDepth &&
              state->tracker.ShouldSpill()) {
            freeze_partition();
          }
        }

        batch_active_rows.push_back(static_cast<uint32_t>(r));
        batch_group_ids.push_back(group_idx);
        batch_active_states.push_back(state->groups[group_idx].state_buf);
      }

      const size_t active_count = batch_active_rows.size();
      if (active_count > 0) {
        for (size_t j = 0; j < agg_count; ++j) {
          const AggregateExecSpec& spec = state->agg_specs[j];
          if (!spec.is_distinct && !spec.has_order_by &&
              spec.func->update_batch != nullptr) {
            if (Status st = RunAggUpdateBatchWithTracking(
                    state, spec, agg_arg_ptrs[j], agg_filter_ptrs[j],
                    batch_rows, batch_active_rows.data(), active_count,
                    batch_active_states.data(), /*single_state=*/nullptr,
                    &batch_filtered_rows, &batch_filtered_states);
                !st.ok()) {
              return st;
            }
          } else {
            for (size_t idx = 0; idx < active_count; ++idx) {
              if (Status st = UpdateGroupAggregate(
                      state, j, batch_group_ids[idx], agg_arg_ptrs[j],
                      agg_order_ptrs[j], agg_filter_ptrs[j],
                      &agg_distinct_vecs[j], batch_active_rows[idx],
                      &jsonb_scratch, &spill_buf);
                  !st.ok()) {
                return st;
              }
            }
          }
        }

        if (!part_frozen && state->group_keys->RowCount() > 0 &&
            part.depth < HashAggState::kMaxPartitionDepth &&
            state->tracker.ShouldSpill()) {
          freeze_partition();
        }
      }
    }
  }

  // Readers are closed; drop consumed parent partition handles immediately so
  // parent backing files unlink as soon as all sibling partitions complete.
  part.raw_part.Reset();
  part.partial_part.Reset();

  if (part_frozen) {
    if (Status st = child_partitions.FlushAllAndRecord(&state->tracker);
        !st.ok()) {
      return st;
    }
    child_partitions.ReleaseWriteBuffers();

    if (Status st = child_partial_partitions.FlushAllAndRecord(&state->tracker);
        !st.ok()) {
      return st;
    }
    child_partial_partitions.ReleaseWriteBuffers();

    for (size_t c = 0; c < HashAggState::kNumPartitions; ++c) {
      SpillPartitionHandle raw_child = child_partitions.TakePartition(c);
      SpillPartitionHandle partial_child =
          child_partial_partitions.TakePartition(c);
      if (!raw_child.Empty() || !partial_child.Empty()) {
        out_children->push_back(HashAggState::PendingPartition{
            std::move(raw_child), std::move(partial_child), part.depth + 1});
      }
    }

    child_partitions.Reset();
    child_partial_partitions.Reset();
    child_spill_file.reset();
  }

  if (Status st = FinalizeActiveGroupsToResults(state); !st.ok()) {
    return st;
  }
  state->ReportTelemetry();
  return Status::Ok();
}

}  // namespace

// =============================================================================
// HashAggSource — Sequential Streaming Output
// =============================================================================

HashAggSource::HashAggSource(std::shared_ptr<HashAggState> state,
                             std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

Status HashAggSource::LoadNextPartition() {
  while (!state_->pending_partitions.empty()) {
    if (state_->exec_ctx != nullptr) {
      if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    HashAggState::PendingPartition part =
        std::move(state_->pending_partitions.back());
    state_->pending_partitions.pop_back();
    cursor_ = 0;

    if (Status st = LoadSingleHashAggPartition(state_.get(), std::move(part),
                                               &state_->pending_partitions);
        !st.ok()) {
      return st;
    }

    if (state_->active_results != nullptr &&
        state_->active_results->RowCount() > 0) {
      return Status::Ok();
    }
  }
  return Status::Ok();
}

Result<SourceResult> HashAggSource::GetData(DataChunk* chunk) {
  if (state_ == nullptr || !state_->finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashAggSource::GetData called with unfinalized state");
  }
  if (chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSource::GetData called with null chunk");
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

  // Drain resident `active_results` (sequential or spilled-partition load),
  // then zero-copy `partitioned_results` (parallel radix finalize), and finally
  // any spilled `pending_partitions`.
  while (true) {
    const uint64_t active_count = (state_->active_results != nullptr)
                                      ? state_->active_results->RowCount()
                                      : 0;
    if (cursor_ < active_count) {
      const uint64_t remaining = active_count - cursor_;
      const size_t batch = static_cast<size_t>(
          std::min<uint64_t>(remaining, kStandardVectorSize));
      state_->active_results->GatherRangeToChunk(cursor_, batch, 0,
                                                 output_types_.size(), chunk);
      cursor_ += batch;

      if (cursor_ >= active_count) {
        state_->active_results->Reset();
        cursor_ = 0;
        if (part_result_idx_ >= state_->partitioned_results.size() &&
            state_->pending_partitions.empty()) {
          state_->Cleanup();
        }
      }
      return SourceResult::HAVE_MORE_OUTPUT;
    }

    if (state_->active_results != nullptr) {
      state_->active_results->Reset();
    }
    cursor_ = 0;

    // Advance across `partitioned_results` populated by Radix parallel
    // finalize.
    while (part_result_idx_ < state_->partitioned_results.size()) {
      auto& part_coll = state_->partitioned_results[part_result_idx_];
      if (part_coll == nullptr || part_coll->RowCount() == 0) {
        part_coll.reset();
        ++part_result_idx_;
        continue;
      }
      // Adopt into `active_results` in O(1) (both bound to `state_->tracker`).
      state_->active_results = std::move(part_coll);
      ++part_result_idx_;
      break;
    }

    if (state_->active_results != nullptr &&
        state_->active_results->RowCount() > 0) {
      continue;
    }

    if (state_->pending_partitions.empty()) {
      state_->Cleanup();
      return SourceResult::FINISHED;
    }

    if (Status st = LoadNextPartition(); !st.ok()) {
      state_->Cleanup();
      return st;
    }

    if (state_->active_results == nullptr ||
        state_->active_results->RowCount() == 0) {
      state_->Cleanup();
      return SourceResult::FINISHED;
    }
  }
}

void HashAggSource::Close() noexcept {
  if (state_ != nullptr) {
    state_->Cleanup();
  }
}

// =============================================================================
// HashAggGlobalState & HashAggWorkerSource — Parallel Output Drain
// =============================================================================

namespace {

struct HashAggGlobalState final : public GlobalSourceState {
  ~HashAggGlobalState() noexcept override { Close(); }

  void Close() noexcept override {
    std::lock_guard<std::mutex> lk(part_mu);
    for (auto& part : pending_partitions) {
      part.raw_part.Reset();
      part.partial_part.Reset();
    }
    pending_partitions.clear();
  }

  [[nodiscard]] bool IsShortCircuited() const noexcept override {
    return short_circuited;
  }

  [[nodiscard]] uint32_t EffectiveWorkers(
      uint32_t requested) const noexcept override {
    return std::min<uint32_t>(requested, effective_workers_cap);
  }

  struct ResultSlice {
    const TupleDataCollection* coll = nullptr;
    uint64_t start_row = 0;
    uint64_t row_count = 0;
  };

  std::shared_ptr<HashAggState> state;
  std::vector<LogicalType> output_types;
  bool has_spilled_partitions = false;
  bool short_circuited = false;
  uint32_t effective_workers_cap = 1;
  uint64_t worker_work_mem_bytes = kDefaultWorkMemBytes;

  std::vector<ResultSlice> resident_slices;
  std::atomic<size_t> next_slice_idx{0};
  std::mutex part_mu;
  std::vector<HashAggState::PendingPartition> pending_partitions;
};

class HashAggWorkerSource final : public PhysicalSource {
 public:
  explicit HashAggWorkerSource(std::shared_ptr<HashAggGlobalState> global)
      : global_(std::move(global)) {
    if (global_ != nullptr && global_->has_spilled_partitions &&
        global_->state != nullptr) {
      const HashAggState& parent = *global_->state;
      worker_state_ = std::make_shared<HashAggState>(
          parent.exec_ctx, parent.telemetry, parent.plan_node,
          global_->worker_work_mem_bytes);
      worker_state_->tracker.AttachStageGroup(
          global_->state->tracker.EnsureStageGroup());
      CopyHashAggStateMetadata(parent, worker_state_.get());

      worker_state_->distinct_trackers.reserve(parent.agg_specs.size());
      worker_state_->ordered_trackers.reserve(parent.agg_specs.size());
      for (size_t j = 0; j < parent.agg_specs.size(); ++j) {
        const AggregateExecSpec& spec = parent.agg_specs[j];
        if (spec.is_distinct && !spec.has_order_by) {
          std::vector<LogicalType> dist_key_types;
          dist_key_types.reserve(1 + spec.arg_types.size());
          dist_key_types.push_back(LogicalType{TypeId::INT8});
          for (const LogicalType& t : spec.arg_types) {
            dist_key_types.push_back(t);
          }
          worker_state_->distinct_trackers.push_back(
              std::make_unique<HashAggState::DistinctAggTracker>(
                  RowLayout(std::move(dist_key_types)),
                  &worker_state_->tracker));
        } else {
          worker_state_->distinct_trackers.push_back(nullptr);
        }

        if (spec.has_order_by && j < parent.agg_order_keys.size()) {
          worker_state_->ordered_trackers.push_back(
              std::make_unique<OrderedAggTracker>(
                  spec.arg_types, parent.agg_order_keys[j], spec.is_distinct,
                  &worker_state_->tracker, &worker_state_->spill_scratch_pool,
                  worker_state_->exec_ctx, worker_state_->spill_dir,
                  fmt::format("hashagg_ord_w_a{}", j)));
        } else {
          worker_state_->ordered_trackers.push_back(nullptr);
        }
      }

      worker_state_->spilled = true;
      worker_state_->finalized = true;
    }
  }

  ~HashAggWorkerSource() override { Close(); }

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return global_->output_types;
  }

  void Close() noexcept override {
    if (worker_state_ != nullptr) {
      worker_state_->Cleanup();
    }
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override {
    if (chunk == nullptr || global_ == nullptr || global_->state == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "HashAggWorkerSource::GetData null argument");
    }

    chunk->Reset();
    if (global_->state->exec_ctx != nullptr) {
      if (Status st = global_->state->exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    // Phase 1: Drain shared resident slices (`active_results` +
    // `partitioned_results`) lock-free across workers.
    if (!global_->resident_slices.empty()) {
      const size_t sidx =
          global_->next_slice_idx.fetch_add(1, std::memory_order_relaxed);
      if (sidx < global_->resident_slices.size()) {
        const auto& sl = global_->resident_slices[sidx];
        sl.coll->GatherRangeToChunk(sl.start_row, sl.row_count, 0,
                                    global_->output_types.size(), chunk);
        return SourceResult::HAVE_MORE_OUTPUT;
      }
    }

    if (!global_->has_spilled_partitions) {
      return SourceResult::FINISHED;
    }

    // Phase 2: Concurrently claim and aggregate spilled `PendingPartition`s
    // inside `worker_state_` (with `work_mem` scaled across workers).
    while (worker_state_->active_results == nullptr ||
           worker_cursor_ >= worker_state_->active_results->RowCount()) {
      if (worker_state_->active_results != nullptr) {
        worker_state_->active_results->Reset();
      }
      worker_cursor_ = 0;

      HashAggState::PendingPartition part;
      {
        std::lock_guard<std::mutex> lk(global_->part_mu);
        if (global_->pending_partitions.empty()) {
          return SourceResult::FINISHED;
        }
        part = std::move(global_->pending_partitions.back());
        global_->pending_partitions.pop_back();
      }
      std::vector<HashAggState::PendingPartition> local_children;
      if (Status st = LoadSingleHashAggPartition(
              worker_state_.get(), std::move(part), &local_children);
          !st.ok()) {
        for (auto& c : local_children) {
          c.raw_part.Reset();
          c.partial_part.Reset();
        }
        return st;
      }

      if (!local_children.empty()) {
        std::lock_guard<std::mutex> lk(global_->part_mu);
        for (auto& c : local_children) {
          global_->pending_partitions.push_back(std::move(c));
        }
      }
    }

    const uint64_t remaining =
        worker_state_->active_results->RowCount() - worker_cursor_;
    const size_t batch =
        static_cast<size_t>(std::min<uint64_t>(remaining, kStandardVectorSize));
    worker_state_->active_results->GatherRangeToChunk(
        worker_cursor_, batch, 0, global_->output_types.size(), chunk);
    worker_cursor_ += batch;

    if (worker_cursor_ >= worker_state_->active_results->RowCount()) {
      worker_state_->active_results->Reset();
      worker_cursor_ = 0;
    }
    return SourceResult::HAVE_MORE_OUTPUT;
  }

 private:
  std::shared_ptr<HashAggGlobalState> global_;
  std::shared_ptr<HashAggState> worker_state_;
  uint64_t worker_cursor_ = 0;
};

}  // namespace

Result<std::shared_ptr<GlobalSourceState>>
HashAggSource::CreateGlobalSourceState(const ParallelSourceRequest& req) {
  if (state_ == nullptr || !state_->finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashAggSource::CreateGlobalSourceState called with unfinalized state");
  }

  auto gs = std::make_shared<HashAggGlobalState>();
  gs->state = state_;
  gs->output_types = output_types_;

  auto append_slices = [&](const TupleDataCollection* coll) {
    if (coll == nullptr) {
      return;
    }
    const uint64_t total = coll->RowCount();
    for (uint64_t off = 0; off < total; off += kStandardVectorSize) {
      const uint64_t cnt = std::min<uint64_t>(total - off, kStandardVectorSize);
      gs->resident_slices.push_back(
          HashAggGlobalState::ResultSlice{coll, off, cnt});
    }
  };

  append_slices(state_->active_results.get());
  for (const auto& part_res : state_->partitioned_results) {
    append_slices(part_res.get());
  }

  uint64_t active_rows = 0;
  for (const auto& sl : gs->resident_slices) {
    active_rows += sl.row_count;
  }
  const size_t part_count = state_->pending_partitions.size();

  if (active_rows == 0 && part_count == 0) {
    gs->short_circuited = true;
    return gs;
  }

  if (part_count == 0) {
    // Pure in-memory `HashAggSource`.
    gs->has_spilled_partitions = false;
    gs->effective_workers_cap =
        (gs->resident_slices.size() <= 1)
            ? 1u
            : static_cast<uint32_t>(std::min<size_t>(
                  req.max_workers, gs->resident_slices.size()));
    return gs;
  }

  // Spilled `HashAggSource`: leave `state_->pending_partitions` untouched if
  // total work units <= 1 so `EffectiveWorkers <= 1` falls back cleanly.
  const size_t work_units = part_count + gs->resident_slices.size();
  if (work_units <= 1) {
    gs->effective_workers_cap = 1;
    return gs;
  }

  const uint32_t eff_w =
      static_cast<uint32_t>(std::min<size_t>(req.max_workers, work_units));
  gs->has_spilled_partitions = true;
  gs->effective_workers_cap = eff_w;
  gs->worker_work_mem_bytes = ComputeParallelWorkerWorkMem(*state_, eff_w);
  gs->pending_partitions = std::move(state_->pending_partitions);
  state_->pending_partitions.clear();
  return gs;
}

std::unique_ptr<PhysicalSource> HashAggSource::CreateWorkerSource(
    std::shared_ptr<GlobalSourceState> global_state,
    uint32_t /*worker_id*/) const {
  auto typed =
      std::static_pointer_cast<HashAggGlobalState>(std::move(global_state));
  return std::make_unique<HashAggWorkerSource>(std::move(typed));
}

}  // namespace rocksql
