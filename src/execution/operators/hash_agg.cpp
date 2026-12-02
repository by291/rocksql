// =============================================================================
// execution/operators/hash_agg.cpp — Partition-Freeze Spillable Hash Aggregate
// =============================================================================
//
// Implements `HashAggState`, `HashAggSink`, and `HashAggSource` generically
// over `AggregateFunction` descriptors from `FunctionRegistry`:
//   - Stores group keys compactly in `TupleDataCollection` and indexes groups
//     via `LinearProbingHashTable` (eliminating `std::unordered_map<string>`
//     and per-group `std::vector<Value>` boxing).
//   - Packs all aggregate states for each group into one over-aligned byte
//     buffer (`std::align_val_t`) tracked accurately in `MemoryTracker`, with
//     deterministic RAII `destroy` hooks on completion, cancel, or error.
//   - Partition-Freeze Spill: when `num_group_cols > 0` and resident memory
//     exceeds `work_mem` (or `max_query_memory_bytes`), freezes the active
//     in-memory hash table so hot existing groups continue updating in place
//     while unseen groups stream to 16 lazy partition files (`[gb...,
//     flattened_agg_args...]`). Works generically for 100% of all registered
//     aggregate functions without requiring custom state serialization.
//   - Streaming `HashAggSource`: emits finalized frozen groups first, then
//     aggregates spilled partitions one at a time with recursive Partition-
//     Freeze skew splitting (`depth < kMaxPartitionDepth`) and immediate
//     partition unlink + `Close()` cleanup.
// =============================================================================

#include "execution/analytics_operators.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = 1024;

constexpr bool IsPowerOfTwo(size_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

constexpr size_t AlignUp(size_t offset, size_t align) noexcept {
  return (offset + align - 1) & ~(align - 1);
}

[[nodiscard]] constexpr uint64_t HashSeedForDepth(uint32_t depth) noexcept {
  return static_cast<uint64_t>(depth) * 0x9e3779b97f4a7c15ULL;
}

[[nodiscard]] constexpr size_t PartitionOfHash(uint64_t hash) noexcept {
  return static_cast<size_t>((hash >> 32) % HashAggState::kNumPartitions);
}

// Allocates a group's over-aligned aggregate state buffer, placement-
// initializes every aggregate slot via `spec.func->init`, and accounts for
// exact allocated bytes inside `state->tracker`.
Status InitGroupAggBuffer(HashAggState* state, HashAggGroupState* group) {
  group->state_buf = nullptr;
  group->state_align = state->group_state_align;
  group->initialized_count = 0;

  if (state->agg_specs.empty() || state->group_state_bytes == 0) {
    return Status::Ok();
  }

  group->state_buf = static_cast<uint8_t*>(::operator new(
      state->group_state_bytes, std::align_val_t{state->group_state_align}));
  state->tracked_group_state_bytes +=
      static_cast<uint64_t>(state->group_state_bytes);
  state->tracker.Reserve(static_cast<uint64_t>(state->group_state_bytes));

  for (size_t j = 0; j < state->agg_specs.size(); ++j) {
    const AggregateExecSpec& spec = state->agg_specs[j];
    if (spec.func == nullptr || spec.func->init == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "HashAgg: aggregate spec missing AggregateFunction::init");
    }
    spec.func->init(spec, group->state_buf + spec.state_offset);
    group->initialized_count = j + 1;
  }

  return Status::Ok();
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

// Updates a single aggregate `agg_idx` on active group `group_idx` for row `r`,
// enforcing optional `FILTER (WHERE ...)` and spillable `DISTINCT`
// deduplication (`DistinctAggTracker`).
//
// `distinct_vecs` (when `spec.is_distinct`) must be `[CONSTANT INT8(gid),
// arg_0, ..., arg_{m-1}]`; this helper updates slot 0's `int64_t` in place
// with zero per-row heap allocation.
Status UpdateGroupAggregate(HashAggState* state, size_t agg_idx,
                            size_t group_idx,
                            const std::vector<const Vector*>& arg_ptrs,
                            const Vector* filter_vec,
                            std::vector<Vector>* distinct_vecs, size_t r,
                            std::string* jsonb_scratch,
                            std::string* spill_buf) {
  if (!RowPassesAggFilter(filter_vec, r)) {
    return Status::Ok();
  }

  const AggregateExecSpec& spec = state->agg_specs[agg_idx];
  HashAggGroupState& grp = state->groups[group_idx];

  if (!spec.is_distinct) {
    return spec.func->update(spec, arg_ptrs, r,
                             grp.state_buf + spec.state_offset);
  }

  // Generalized `agg(DISTINCT ...)` path: deduplicate `(group_id, args...)`
  // using PG-canonical `IS NOT DISTINCT FROM` equality.
  HashAggState::DistinctAggTracker* dt =
      (agg_idx < state->distinct_trackers.size())
          ? state->distinct_trackers[agg_idx].get()
          : nullptr;
  if (dt == nullptr || distinct_vecs == nullptr || distinct_vecs->empty()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAgg: missing DistinctAggTracker for DISTINCT agg");
  }

  (*distinct_vecs)[0].GetData<int64_t>()[0] = static_cast<int64_t>(group_idx);

  const uint64_t seed0 = HashSeedForDepth(0);
  const uint64_t h =
      dt->layout.HashVectorTuple(*distinct_vecs, r, seed0, jsonb_scratch);

  const uint64_t* found = dt->ht.Find(h, [&](uint64_t existing_row) {
    return dt->layout.EqualCompactRowRangeToVectors(
        dt->keys->RowPtr(existing_row), 0, *distinct_vecs, r);
  });
  if (found != nullptr) {
    // Already observed for this `(group_id, args...)` in RAM: skip.
    return Status::Ok();
  }

  // Trigger Partition-Freeze on this `DistinctAggTracker` if inserting another
  // unique key would exceed `work_mem`.
  if (!dt->spilled && !state->spill_dir.empty() && dt->keys->RowCount() > 0 &&
      state->tracker.ShouldSpill(dt->ht.NextGrowthBytes())) {
    dt->spill_partitions.clear();
    dt->spill_partitions.reserve(HashAggState::kNumPartitions);
    for (size_t p = 0; p < HashAggState::kNumPartitions; ++p) {
      dt->spill_partitions.emplace_back(
          state->spill_dir, fmt::format("hashagg_dist_a{}_d0_p{}", agg_idx, p));
    }
    dt->spilled = true;
  }

  if (dt->spilled) {
    if (Status st = dt->layout.SerializeVectorTuple(*distinct_vecs, r, spill_buf);
        !st.ok()) {
      return st;
    }
    const size_t part_idx = PartitionOfHash(h);
    return dt->spill_partitions[part_idx].AppendRecord(*spill_buf);
  }

  // Record unseen `(group_id, args...)` in RAM and update aggregate state once.
  const uint64_t new_row = dt->keys->AppendRowFromVectors(*distinct_vecs, r);
  (void)dt->ht.InsertUnique(h, new_row);

  if (Status st = spec.func->update(spec, arg_ptrs, r,
                                    grp.state_buf + spec.state_offset);
      !st.ok()) {
    return st;
  }

  // Post-append check for wide variable-length distinct payloads (`TEXT`,
  // `BYTEA`, `JSONB`).
  if (!dt->spilled && !state->spill_dir.empty() && state->tracker.ShouldSpill()) {
    dt->spill_partitions.clear();
    dt->spill_partitions.reserve(HashAggState::kNumPartitions);
    for (size_t p = 0; p < HashAggState::kNumPartitions; ++p) {
      dt->spill_partitions.emplace_back(
          state->spill_dir, fmt::format("hashagg_dist_a{}_d0_p{}", agg_idx, p));
    }
    dt->spilled = true;
  }

  return Status::Ok();
}

// Drains all spilled Grace-Hash partitions across `state->distinct_trackers`
// into active `state->groups` before finalizing group aggregate states.
//
// Invariant:
//   Each spilled tracker drops its frozen in-memory `ht` + `keys` BEFORE
//   loading its spill partitions one at a time (with recursive Partition-Freeze
//   skew splitting up to `kMaxPartitionDepth`). Because every tuple present in
//   the frozen in-memory table was never spilled and equal tuples map to the
//   same partition, every unique `(group_id, args...)` updates its target group
//   aggregate state **exactly once**.
Status DrainSpilledDistinctTrackers(HashAggState* state) {
  std::string jsonb_scratch;
  std::string spill_buf;

  for (size_t j = 0; j < state->distinct_trackers.size(); ++j) {
    HashAggState::DistinctAggTracker* dt = state->distinct_trackers[j].get();
    if (dt == nullptr || !dt->spilled) {
      continue;
    }

    const AggregateExecSpec& spec = state->agg_specs[j];

    // Flush all non-empty top-level distinct spill files onto a local worklist.
    std::vector<HashAggState::PendingPartition> worklist;
    for (SequentialSpillFile& part : dt->spill_partitions) {
      if (part.RecordCount() == 0) {
        part.Reset();
        continue;
      }
      if (Status st = part.Flush(); !st.ok()) {
        return st;
      }
      state->tracker.RecordSpill(part.TotalDiskBytes(), 1);
      worklist.push_back(
          HashAggState::PendingPartition{std::move(part), /*depth=*/0});
    }
    dt->spill_partitions.clear();

    // Release frozen in-memory hash table & keys to reclaim RAM before reading
    // spilled distinct partitions.
    dt->ht.Reset();
    if (dt->keys != nullptr) {
      dt->keys->Reset();
    }
    dt->spilled = false;

    DataChunk d_batch;
    d_batch.Initialize(dt->layout.types(), kStandardVectorSize);

    const size_t arity = spec.arg_types.size();
    std::vector<const Vector*> arg_ptrs;
    arg_ptrs.reserve(arity);
    for (size_t a = 0; a < arity; ++a) {
      arg_ptrs.push_back(&d_batch.data(1 + a));
    }

    while (!worklist.empty()) {
      if (state->exec_ctx != nullptr) {
        if (Status st = state->exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      HashAggState::PendingPartition part = std::move(worklist.back());
      worklist.pop_back();

      dt->ht.Reset();
      dt->keys->Reset();

      const uint64_t seed = HashSeedForDepth(part.depth + 1);
      bool part_frozen = false;
      std::vector<SequentialSpillFile> child_parts;

      auto freeze_distinct_part = [&]() {
        child_parts.clear();
        child_parts.reserve(HashAggState::kNumPartitions);
        for (size_t p = 0; p < HashAggState::kNumPartitions; ++p) {
          child_parts.emplace_back(
              state->spill_dir,
              fmt::format("hashagg_dist_a{}_d{}_p{}", j, part.depth + 1, p));
        }
        part_frozen = true;
      };

      {
        SequentialSpillFile::Reader reader = part.file.NewReader();
        if (!reader.status().ok()) {
          return reader.status();
        }

        size_t records_seen = 0;
        while (reader.Valid()) {
          if ((records_seen % kCancelCheckStride) == 0 &&
              state->exec_ctx != nullptr) {
            if (Status st = state->exec_ctx->CheckCancelled(); !st.ok()) {
              return st;
            }
          }

          d_batch.Reset();
          size_t batch_rows = 0;
          while (reader.Valid() && batch_rows < kStandardVectorSize) {
            if (Status st = dt->layout.DeserializeRowToChunkAt(
                    reader.Payload(), 0, dt->layout.column_count(), &d_batch,
                    batch_rows, 0);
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
          d_batch.SetCardinality(batch_rows);

          for (size_t r = 0; r < batch_rows; ++r) {
            const uint64_t h = dt->layout.HashVectorTuple(
                d_batch.columns(), r, seed, &jsonb_scratch);

            const uint64_t* found = dt->ht.Find(h, [&](uint64_t existing_row) {
              return dt->layout.EqualCompactRowRangeToVectors(
                  dt->keys->RowPtr(existing_row), 0, d_batch.columns(), r);
            });
            if (found != nullptr) {
              continue;
            }

            if (!part_frozen && dt->keys->RowCount() > 0 &&
                part.depth < HashAggState::kMaxPartitionDepth &&
                state->tracker.ShouldSpill(dt->ht.NextGrowthBytes())) {
              freeze_distinct_part();
            }

            if (part_frozen) {
              if (Status st = dt->layout.SerializeVectorTuple(
                      d_batch.columns(), r, &spill_buf);
                  !st.ok()) {
                return st;
              }
              const size_t c_idx = PartitionOfHash(h);
              if (Status st = child_parts[c_idx].AppendRecord(spill_buf);
                  !st.ok()) {
                return st;
              }
              continue;
            }

            const uint64_t new_row =
                dt->keys->AppendRowFromVectors(d_batch.columns(), r);
            (void)dt->ht.InsertUnique(h, new_row);

            const size_t gid = static_cast<size_t>(d_batch.data(0).GetInt8(r));
            if (gid >= state->groups.size()) {
              return Status::Error(
                  SqlState::INTERNAL_ERROR,
                  "HashAgg: spilled distinct tuple references invalid group");
            }
            HashAggGroupState& grp = state->groups[gid];
            if (Status st = spec.func->update(spec, arg_ptrs, r,
                                              grp.state_buf + spec.state_offset);
                !st.ok()) {
              return st;
            }

            if (!part_frozen && dt->keys->RowCount() > 0 &&
                part.depth < HashAggState::kMaxPartitionDepth &&
                state->tracker.ShouldSpill()) {
              freeze_distinct_part();
            }
          }
        }
      }

      // Unlink consumed partition file immediately.
      part.file.Reset();

      if (part_frozen) {
        for (SequentialSpillFile& child : child_parts) {
          if (child.RecordCount() == 0) {
            child.Reset();
            continue;
          }
          if (Status st = child.Flush(); !st.ok()) {
            return st;
          }
          state->tracker.RecordSpill(child.TotalDiskBytes(), 1);
          worklist.push_back(HashAggState::PendingPartition{
              std::move(child), part.depth + 1});
        }
      }
    }

    dt->ht.Reset();
    dt->keys->Reset();
  }

  return Status::Ok();
}

// Finalizes all currently active groups (`state->group_keys` + `state->groups`)
// into `state->active_results` (`TupleDataCollection(output_types)`), then
// releases `group_ht` and destroys all active group aggregate buffers eagerly.
Status FinalizeActiveGroupsToResults(HashAggState* state) {
  // Drop hash-table buckets before draining spilled distinct partitions and
  // materializing output rows to cut peak RAM.
  state->group_ht.Reset();

  if (Status st = DrainSpilledDistinctTrackers(state); !st.ok()) {
    state->DestroyActiveGroups();
    return st;
  }

  // Release any remaining in-memory distinct hash tables before finalizing.
  for (auto& dt : state->distinct_trackers) {
    if (dt != nullptr) {
      dt->Reset();
    }
  }

  if (state->active_results == nullptr) {
    state->active_results = std::make_unique<TupleDataCollection>(
        state->output_types, &state->tracker);
  } else {
    state->active_results->Reset();
  }

  const size_t g = state->num_group_cols;
  const size_t a = state->agg_specs.size();
  const size_t f_count = state->num_grouping_funcs;
  const size_t group_count = state->groups.size();
  if (group_count == 0) {
    state->DestroyActiveGroups();
    return Status::Ok();
  }

  // Finalize groups in bounded `kStandardVectorSize` batches into a reusable
  // `DataChunk`, then append each batch into compact `active_results`.
  DataChunk batch;
  batch.Initialize(state->output_types, kStandardVectorSize);

  // Scratch 1-column chunk used only when `has_set_id_col == true` to decode
  // the leading `INT4 set_id` key slot for `GROUPING(...)` bitmask lookup.
  DataChunk set_id_batch;
  if (state->has_set_id_col && f_count > 0) {
    const std::vector<LogicalType> set_id_types{LogicalType{TypeId::INT4}};
    set_id_batch.Initialize(set_id_types, kStandardVectorSize);
  }

  size_t idx = 0;
  while (idx < group_count) {
    if (state->exec_ctx != nullptr) {
      if (Status st = state->exec_ctx->CheckCancelled(); !st.ok()) {
        state->DestroyActiveGroups();
        return st;
      }
    }

    batch.Reset();
    if (state->has_set_id_col && f_count > 0) {
      set_id_batch.Reset();
    }
    const size_t take = std::min<size_t>(kStandardVectorSize, group_count - idx);

    for (size_t row = 0; row < take; ++row) {
      const size_t gid = idx + row;
      size_t set_id = 0;

      if (state->has_set_id_col) {
        if (f_count > 0) {
          state->group_layout.WriteCompactRowToChunkAt(
              state->group_keys->RowPtr(static_cast<uint64_t>(gid)), 0, 1,
              &set_id_batch, row, 0);
          set_id = static_cast<size_t>(set_id_batch.data(0).GetInt4(row));
        }
        if (g > 0) {
          state->group_layout.WriteCompactRowToChunkAt(
              state->group_keys->RowPtr(static_cast<uint64_t>(gid)), 1, g,
              &batch, row, 0);
        }
      } else if (g > 0) {
        state->group_layout.WriteCompactRowToChunkAt(
            state->group_keys->RowPtr(static_cast<uint64_t>(gid)), 0, g, &batch,
            row, 0);
      }

      const HashAggGroupState& grp = state->groups[gid];
      for (size_t j = 0; j < a; ++j) {
        const AggregateExecSpec& spec = state->agg_specs[j];
        if (spec.func == nullptr || spec.func->finalize == nullptr) {
          state->DestroyActiveGroups();
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "HashAgg: missing AggregateFunction::finalize");
        }
        auto val_res =
            spec.func->finalize(spec, grp.state_buf + spec.state_offset);
        if (!val_res.ok()) {
          state->DestroyActiveGroups();
          return val_res.status();
        }
        batch.data(g + j).SetValue(row, val_res.value());
      }

      for (size_t f = 0; f < f_count; ++f) {
        int32_t mask = 0;
        if (state->has_set_id_col &&
            set_id < state->grouping_bitmasks.size() &&
            f < state->grouping_bitmasks[set_id].size()) {
          mask = state->grouping_bitmasks[set_id][f];
        }
        batch.data(g + a + f).SetValue(row, Value::MakeInt4(mask));
      }
    }

    batch.SetCardinality(take);
    state->active_results->AppendChunk(batch);
    idx += take;
  }

  state->DestroyActiveGroups();
  return Status::Ok();
}

}  // namespace

// =============================================================================
// HashAggState
// =============================================================================

HashAggState::HashAggState(const ExecContext* ctx,
                           detail::PipelineTelemetryTable* tel,
                           const PhysicalPlanNode* node)
    : tracker((ctx != nullptr) ? ctx->memory_manager : nullptr,
              (ctx != nullptr) ? ctx->work_mem_bytes : kDefaultWorkMemBytes),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      spill_dir((ctx != nullptr) ? ctx->spill_dir : std::string{}),
      group_ht(&tracker) {}

HashAggState::~HashAggState() noexcept { Cleanup(); }

void HashAggState::SyncGroupVecTrackedBytes() noexcept {
  const uint64_t desired =
      static_cast<uint64_t>(groups.capacity()) * sizeof(HashAggGroupState);
  if (desired > tracked_group_vec_bytes) {
    tracker.Reserve(desired - tracked_group_vec_bytes);
    tracked_group_vec_bytes = desired;
  } else if (desired < tracked_group_vec_bytes) {
    tracker.Release(tracked_group_vec_bytes - desired);
    tracked_group_vec_bytes = desired;
  }
}

void HashAggState::DestroyActiveGroups() noexcept {
  for (HashAggGroupState& grp : groups) {
    if (grp.state_buf == nullptr) {
      continue;
    }

    const size_t limit = std::min(grp.initialized_count, agg_specs.size());
    for (size_t j = limit; j > 0; --j) {
      const AggregateExecSpec& spec = agg_specs[j - 1];
      if (spec.func != nullptr && spec.func->destroy != nullptr) {
        spec.func->destroy(spec, grp.state_buf + spec.state_offset);
      }
    }

    ::operator delete(grp.state_buf, std::align_val_t{grp.state_align});
    grp.state_buf = nullptr;
    grp.initialized_count = 0;
  }

  std::vector<HashAggGroupState>{}.swap(groups);
  SyncGroupVecTrackedBytes();

  if (tracked_group_state_bytes > 0) {
    tracker.Release(tracked_group_state_bytes);
    tracked_group_state_bytes = 0;
  }

  group_ht.Reset();
  if (group_keys != nullptr) {
    group_keys->Reset();
  }

  for (auto& dt : distinct_trackers) {
    if (dt != nullptr) {
      dt->Reset();
    }
  }
}

void HashAggState::ReportTelemetry() noexcept {
  if (telemetry == nullptr || plan_node == nullptr) {
    return;
  }

  const uint64_t total_spilled = tracker.spilled_bytes();
  const uint32_t total_runs = tracker.spill_count();
  const uint64_t spilled_delta = (total_spilled >= reported_spilled_bytes)
                                     ? (total_spilled - reported_spilled_bytes)
                                     : 0;
  const uint32_t runs_delta = (total_runs >= reported_spill_runs)
                                  ? (total_runs - reported_spill_runs)
                                  : 0;

  if (tracker.peak_bytes() > 0 || spilled_delta > 0 || runs_delta > 0) {
    telemetry->RecordMemoryStats(plan_node, tracker.peak_bytes(), spilled_delta,
                                 runs_delta);
  }

  reported_spilled_bytes = total_spilled;
  reported_spill_runs = total_runs;
}

void HashAggState::Cleanup() noexcept {
  DestroyActiveGroups();

  if (active_results != nullptr) {
    active_results->Reset();
  }

  for (SequentialSpillFile& part : sink_partitions) {
    part.Reset();
  }
  sink_partitions.clear();

  for (PendingPartition& part : pending_partitions) {
    part.file.Reset();
  }
  pending_partitions.clear();

  ReportTelemetry();
  closed = true;
}

// =============================================================================
// HashAggSink
// =============================================================================

HashAggSink::HashAggSink(
    std::shared_ptr<HashAggState> state,
    std::vector<std::unique_ptr<BoundExpr>> group_by,
    std::vector<std::unique_ptr<BoundAggExpr>> aggregates,
    const ExecContext* exec_ctx,
    std::vector<std::vector<size_t>> grouping_sets,
    std::vector<std::vector<size_t>> grouping_func_args)
    : state_(std::move(state)),
      group_by_(std::move(group_by)),
      aggregates_(std::move(aggregates)),
      exec_ctx_(exec_ctx) {
  if (state_ == nullptr) {
    return;
  }

  if (state_->exec_ctx == nullptr && exec_ctx_ != nullptr) {
    state_->exec_ctx = exec_ctx_;
  }

  state_->num_group_cols = group_by_.size();
  state_->num_grouping_funcs = grouping_func_args.size();
  state_->grouping_sets = std::move(grouping_sets);
  state_->has_set_id_col = !state_->grouping_sets.empty();
  state_->total_input_rows = 0;

  // Precompute `INT4` `GROUPING(...)` bitmasks for every `(set_id, func_idx)`:
  // bit `(k - 1 - i)` is 1 iff `arg_i` is rolled up (absent from `set_id`).
  state_->grouping_bitmasks.clear();
  if (state_->has_set_id_col && state_->num_grouping_funcs > 0) {
    state_->grouping_bitmasks.resize(state_->grouping_sets.size());
    for (size_t s = 0; s < state_->grouping_sets.size(); ++s) {
      const auto& active = state_->grouping_sets[s];
      state_->grouping_bitmasks[s].reserve(state_->num_grouping_funcs);
      for (const auto& gb_indices : grouping_func_args) {
        int32_t mask = 0;
        const size_t k = gb_indices.size();
        for (size_t i = 0; i < k; ++i) {
          const bool is_active =
              std::binary_search(active.begin(), active.end(), gb_indices[i]);
          if (!is_active) {
            mask |= (static_cast<int32_t>(1) << (k - 1 - i));
          }
        }
        state_->grouping_bitmasks[s].push_back(mask);
      }
    }
  }

  state_->agg_specs.clear();
  state_->agg_specs.reserve(aggregates_.size());

  // Build group key layout: prepend `INT4 set_id` when `has_set_id_col == true`,
  // followed by `output_types[0..g)` (falling back to expression return types).
  std::vector<LogicalType> group_types;
  group_types.reserve(state_->NumKeyCols());
  if (state_->has_set_id_col) {
    group_types.push_back(LogicalType{TypeId::INT4});
  }
  for (size_t i = 0; i < group_by_.size(); ++i) {
    if (i < state_->output_types.size()) {
      group_types.push_back(state_->output_types[i]);
    } else if (group_by_[i] != nullptr) {
      group_types.push_back(group_by_[i]->return_type);
    } else {
      group_types.push_back(LogicalType{TypeId::SQL_NULL});
    }
  }

  std::vector<LogicalType> spill_types = group_types;
  state_->arg_col_offsets.clear();
  state_->arg_col_offsets.reserve(aggregates_.size());
  state_->filter_col_offsets.clear();
  state_->filter_col_offsets.reserve(aggregates_.size());
  state_->distinct_trackers.clear();
  state_->distinct_trackers.reserve(aggregates_.size());

  size_t cur_offset = 0;
  size_t max_align = alignof(std::max_align_t);

  for (const auto& agg : aggregates_) {
    AggregateExecSpec spec;
    state_->arg_col_offsets.push_back(spill_types.size());
    state_->filter_col_offsets.push_back(HashAggState::kInvalidColOffset);

    if (agg != nullptr) {
      spec.func = agg->func;
      spec.is_star = agg->is_star;
      spec.is_distinct = agg->is_distinct;
      spec.has_filter = (agg->filter_expr != nullptr);
      spec.return_type = agg->return_type;
      spec.arg_types.reserve(agg->args.size());
      for (const auto& arg : agg->args) {
        const LogicalType arg_t =
            arg ? arg->return_type : LogicalType{TypeId::INVALID};
        spec.arg_types.push_back(arg_t);
        spill_types.push_back(arg_t);
      }

      if (spec.is_distinct) {
        std::vector<LogicalType> dist_key_types;
        dist_key_types.reserve(1 + spec.arg_types.size());
        dist_key_types.push_back(LogicalType{TypeId::INT8});
        for (const LogicalType& t : spec.arg_types) {
          dist_key_types.push_back(t);
        }
        state_->distinct_trackers.push_back(
            std::make_unique<HashAggState::DistinctAggTracker>(
                RowLayout(std::move(dist_key_types)), &state_->tracker));
      } else {
        state_->distinct_trackers.push_back(nullptr);
      }

      if (spec.func == nullptr) {
        layout_status_ = Status::Error(
            SqlState::INTERNAL_ERROR,
            "HashAggSink: aggregate expression missing AggregateFunction");
      } else if (spec.func->state_size == 0 ||
                 !IsPowerOfTwo(spec.func->state_align)) {
        layout_status_ = Status::Error(
            SqlState::INTERNAL_ERROR,
            "HashAggSink: aggregate descriptor has invalid state layout");
      } else {
        cur_offset = AlignUp(cur_offset, spec.func->state_align);
        spec.state_offset = cur_offset;
        cur_offset += spec.func->state_size;
        max_align = std::max(max_align, spec.func->state_align);
      }
    } else {
      state_->distinct_trackers.push_back(nullptr);
      layout_status_ = Status::Error(
          SqlState::INTERNAL_ERROR,
          "HashAggSink: encountered null BoundAggExpr");
    }

    state_->agg_specs.push_back(std::move(spec));
  }

  // Append one `BOOLEAN` pass-flag column per filtered aggregate at the tail of
  // `spill_types` so Partition-Freeze replay does not need original input columns.
  for (size_t j = 0; j < state_->agg_specs.size(); ++j) {
    if (state_->agg_specs[j].has_filter) {
      state_->filter_col_offsets[j] = spill_types.size();
      spill_types.push_back(LogicalType{TypeId::BOOLEAN});
    }
  }

  state_->group_state_align = max_align;
  state_->group_state_bytes =
      (cur_offset > 0) ? AlignUp(cur_offset, max_align) : 0;
  state_->group_layout = RowLayout(std::move(group_types));
  state_->spill_layout = RowLayout(std::move(spill_types));
  state_->group_keys = std::make_unique<TupleDataCollection>(
      state_->group_layout, &state_->tracker);
}

Result<SinkResult> HashAggSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Consume called with null state");
  }
  if (!layout_status_.ok()) {
    return layout_status_;
  }

  if (state_->output_types.size() !=
      group_by_.size() + aggregates_.size() + state_->num_grouping_funcs) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Consume: schema arity mismatch");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }
  state_->total_input_rows += row_count;

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  // 1. Evaluate all GROUP BY key expressions over the incoming batch.
  std::vector<Vector> gb_vecs;
  gb_vecs.reserve(group_by_.size());
  for (const auto& gb : group_by_) {
    if (gb == nullptr) {
      state_->Cleanup();
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "HashAggSink encountered null group_by expression");
    }
    gb_vecs.emplace_back(gb->return_type, row_count);
    if (Status st = ExpressionExecutor::Evaluate(*gb, chunk, &gb_vecs.back(),
                                                 exec_ctx_);
        !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  // 2. Evaluate every argument expression and optional `FILTER (WHERE ...)`
  //    predicate of every registered aggregate once for the batch.
  const size_t agg_count = aggregates_.size();
  std::vector<std::vector<Vector>> agg_arg_vecs(agg_count);
  std::vector<std::vector<const Vector*>> agg_arg_ptrs(agg_count);
  std::vector<std::optional<Vector>> agg_filter_vecs(agg_count);
  std::vector<const Vector*> agg_filter_ptrs(agg_count, nullptr);
  std::vector<std::vector<Vector>> agg_distinct_vecs(agg_count);

  for (size_t j = 0; j < agg_count; ++j) {
    const auto& agg = aggregates_[j];
    if (agg == nullptr || agg->func == nullptr || agg->func->update == nullptr) {
      state_->Cleanup();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "HashAggSink encountered null aggregate expr or descriptor");
    }

    // Evaluate optional `FILTER (WHERE ...)` FIRST so argument expressions
    // (which may divide by zero, cast invalid text, or invoke volatile
    // functions like `nextval`) are NEVER evaluated on rows excluded by the
    // filter (essential for Count-Bug-free `D LEFT JOIN` NULL-padded rows!).
    SelectionVector filter_sel;
    size_t pass_count = row_count;
    bool has_selective_filter = false;

    if (agg->filter_expr != nullptr) {
      agg_filter_vecs[j].emplace(LogicalType{TypeId::BOOLEAN}, row_count);
      if (Status st = ExpressionExecutor::Evaluate(
              *agg->filter_expr, chunk, &(*agg_filter_vecs[j]), exec_ctx_);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      agg_filter_ptrs[j] = &(*agg_filter_vecs[j]);

      const Vector& fvec = *agg_filter_vecs[j];
      filter_sel.reserve(row_count);
      for (size_t r = 0; r < row_count; ++r) {
        if (!fvec.IsNull(r) && fvec.GetBool(r)) {
          filter_sel.indices.push_back(static_cast<uint32_t>(r));
        }
      }
      pass_count = filter_sel.size();
      has_selective_filter = (pass_count < row_count);
    }

    DataChunk filtered_chunk;
    if (has_selective_filter && pass_count > 0) {
      filtered_chunk.Reference(chunk);
      filtered_chunk.Slice(filter_sel, pass_count);
    }

    agg_arg_vecs[j].reserve(agg->args.size());
    agg_arg_ptrs[j].reserve(agg->args.size());
    for (const auto& arg : agg->args) {
      if (arg == nullptr) {
        state_->Cleanup();
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "HashAggSink: aggregate missing argument expr");
      }

      if (!has_selective_filter) {
        agg_arg_vecs[j].emplace_back(arg->return_type, row_count);
        if (Status st = ExpressionExecutor::Evaluate(
                *arg, chunk, &agg_arg_vecs[j].back(), exec_ctx_);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
      } else {
        // Pre-fill excluded slots with typed NULLs so spill serialization of
        // excluded rows never touches uninitialized slots, and evaluate `arg`
        // strictly on the `pass_count` passing rows.
        agg_arg_vecs[j].emplace_back(arg->return_type, row_count);
        Vector& dst_vec = agg_arg_vecs[j].back();
        for (size_t r = 0; r < row_count; ++r) {
          dst_vec.SetNull(r);
        }

        if (pass_count > 0) {
          Vector eval_vec(arg->return_type, pass_count);
          if (Status st = ExpressionExecutor::Evaluate(
                  *arg, filtered_chunk, &eval_vec, exec_ctx_);
              !st.ok()) {
            state_->Cleanup();
            return st;
          }
          for (size_t idx = 0; idx < pass_count; ++idx) {
            const size_t dst_row = filter_sel.indices[idx];
            if (eval_vec.type().id == TypeId::SQL_NULL || eval_vec.IsNull(idx)) {
              dst_vec.SetNull(dst_row);
            } else {
              dst_vec.SetValue(dst_row, eval_vec.GetValue(idx));
            }
          }
        }
      }
    }
    for (const Vector& v : agg_arg_vecs[j]) {
      agg_arg_ptrs[j].push_back(&v);
    }

    if (agg->is_distinct) {
      agg_distinct_vecs[j].reserve(1 + agg_arg_vecs[j].size());
      agg_distinct_vecs[j].emplace_back(Value::MakeInt8(0));
      for (const Vector& v : agg_arg_vecs[j]) {
        agg_distinct_vecs[j].push_back(v);
      }
    }
  }

  auto init_sink_partitions = [&]() {
    state_->sink_partitions.clear();
    state_->sink_partitions.reserve(HashAggState::kNumPartitions);
    for (size_t p = 0; p < HashAggState::kNumPartitions; ++p) {
      state_->sink_partitions.emplace_back(
          state_->spill_dir, fmt::format("hashagg_d0_p{}", p));
    }
    state_->spilled = true;
  };

  std::string jsonb_scratch;
  std::string spill_buf;

  // 3. Ungrouped global aggregate fast path (`GROUP BY` absent and no explicit
  //    grouping sets): single group; any `agg(DISTINCT ...)` spills
  //    independently via `DistinctAggTracker`.
  if (!state_->has_set_id_col && state_->num_group_cols == 0) {
    if (state_->groups.empty()) {
      state_->groups.emplace_back();
      state_->SyncGroupVecTrackedBytes();
      if (Status init_st = InitGroupAggBuffer(state_.get(), &state_->groups[0]);
          !init_st.ok()) {
        state_->Cleanup();
        return init_st;
      }
    }

    for (size_t r = 0; r < row_count; ++r) {
      for (size_t j = 0; j < agg_count; ++j) {
        if (Status st = UpdateGroupAggregate(
                state_.get(), j, 0, agg_arg_ptrs[j], agg_filter_ptrs[j],
                &agg_distinct_vecs[j], r, &jsonb_scratch, &spill_buf);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
      }
    }
    return SinkResult::NEED_MORE_INPUT;
  }

  // 4. Grouped aggregation using compact `TupleDataCollection` +
  //    `LinearProbingHashTable` with Partition-Freeze spilling.
  //    Shared lambda processes one `(key_vecs)` view across all rows of `chunk`
  //    so standard `GROUP BY` runs once and `GROUPING SETS / ROLLUP / CUBE`
  //    loops over `set_id = 0..K-1` reusing the already-evaluated vectors.
  const RowLayout& group_layout = state_->group_layout;
  const uint64_t seed0 = HashSeedForDepth(0);

  auto consume_key_view = [&](const std::vector<Vector>& key_vecs) -> Status {
    std::vector<Vector> local_spill_cols;
    auto ensure_local_spill = [&]() {
      if (!local_spill_cols.empty() || state_->spill_layout.column_count() == 0) {
        return;
      }
      local_spill_cols.reserve(state_->spill_layout.column_count());
      for (const Vector& v : key_vecs) {
        local_spill_cols.push_back(v);
      }
      for (size_t j = 0; j < agg_count; ++j) {
        for (const Vector& v : agg_arg_vecs[j]) {
          local_spill_cols.push_back(v);
        }
      }
      for (size_t j = 0; j < agg_count; ++j) {
        if (agg_filter_vecs[j].has_value()) {
          local_spill_cols.push_back(*agg_filter_vecs[j]);
        }
      }
    };

    for (size_t r = 0; r < row_count; ++r) {
      const uint64_t h =
          group_layout.HashVectorTuple(key_vecs, r, seed0, &jsonb_scratch);

      const uint64_t* found =
          state_->group_ht.Find(h, [&](uint64_t existing_gid) {
            return group_layout.EqualCompactRowRangeToVectors(
                state_->group_keys->RowPtr(existing_gid), 0, key_vecs, r);
          });

      size_t group_idx = 0;
      if (found != nullptr) {
        group_idx = static_cast<size_t>(*found);
      } else {
        const uint64_t group_vec_growth =
            (state_->groups.size() == state_->groups.capacity())
                ? std::max<uint64_t>(state_->groups.capacity(), 1) *
                      sizeof(HashAggGroupState)
                : 0;
        if (!state_->spilled && !state_->spill_dir.empty() &&
            state_->group_keys->RowCount() > 0 &&
            state_->tracker.ShouldSpill(state_->group_ht.NextGrowthBytes() +
                                        state_->group_state_bytes +
                                        group_vec_growth)) {
          init_sink_partitions();
        }

        if (state_->spilled) {
          ensure_local_spill();
          if (Status st = state_->spill_layout.SerializeVectorTuple(
                  local_spill_cols, r, &spill_buf);
              !st.ok()) {
            return st;
          }
          const size_t part_idx = PartitionOfHash(h);
          if (Status st =
                  state_->sink_partitions[part_idx].AppendRecord(spill_buf);
              !st.ok()) {
            return st;
          }
          continue;
        }

        const uint64_t new_gid =
            state_->group_keys->AppendRowFromVectors(key_vecs, r);
        group_idx = static_cast<size_t>(new_gid);
        state_->groups.emplace_back();
        state_->SyncGroupVecTrackedBytes();
        if (Status init_st =
                InitGroupAggBuffer(state_.get(), &state_->groups[group_idx]);
            !init_st.ok()) {
          return init_st;
        }
        (void)state_->group_ht.InsertUnique(h, new_gid);

        if (!state_->spill_dir.empty() && state_->tracker.ShouldSpill()) {
          init_sink_partitions();
        }
      }

      for (size_t j = 0; j < agg_count; ++j) {
        if (Status st = UpdateGroupAggregate(
                state_.get(), j, group_idx, agg_arg_ptrs[j], agg_filter_ptrs[j],
                &agg_distinct_vecs[j], r, &jsonb_scratch, &spill_buf);
            !st.ok()) {
          return st;
        }
      }

      if (!state_->spilled && !state_->spill_dir.empty() &&
          state_->group_keys->RowCount() > 0 && state_->tracker.ShouldSpill()) {
        init_sink_partitions();
      }
    }
    return Status::Ok();
  };

  if (!state_->has_set_id_col) {
    if (Status st = consume_key_view(gb_vecs); !st.ok()) {
      state_->Cleanup();
      return st;
    }
    return SinkResult::NEED_MORE_INPUT;
  }

  // Multi-set / explicit grouping-set single-pass loop: prepend `CONSTANT
  // INT4(set_id)` and mask inactive columns to `CONSTANT NULL` per set.
  std::vector<Vector> null_gb_vecs;
  null_gb_vecs.reserve(gb_vecs.size());
  for (size_t i = 0; i < gb_vecs.size(); ++i) {
    null_gb_vecs.emplace_back(Value::Null(group_layout.types()[1 + i]));
  }

  std::vector<Vector> set_key_vecs;
  set_key_vecs.reserve(state_->NumKeyCols());
  for (size_t set_id = 0; set_id < state_->grouping_sets.size(); ++set_id) {
    const auto& active = state_->grouping_sets[set_id];
    set_key_vecs.clear();
    set_key_vecs.emplace_back(Value::MakeInt4(static_cast<int32_t>(set_id)));
    for (size_t i = 0; i < gb_vecs.size(); ++i) {
      const bool is_active =
          std::binary_search(active.begin(), active.end(), i);
      set_key_vecs.push_back(is_active ? gb_vecs[i] : null_gb_vecs[i]);
    }
    if (Status st = consume_key_view(set_key_vecs); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status HashAggSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Finalize called with null state");
  }
  if (!layout_status_.ok()) {
    return layout_status_;
  }
  if (state_->finalized) {
    return Status::Ok();
  }

  if (state_->output_types.size() !=
      state_->num_group_cols + state_->agg_specs.size() +
          state_->num_grouping_funcs) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink::Finalize: schema arity mismatch");
  }

  // Empty-table SQL semantics:
  //   - Ungrouped global aggregate (`GROUP BY` absent, `!has_set_id_col`) with
  //     0 input rows synthesizes 1 default group emitting `(0, NULL, ...)`.
  //   - Explicit grouping sets (`has_set_id_col`) with 0 input rows synthesize
  //     1 empty-group row for EVERY grouping set `s` whose active set is empty
  //     `{}` (so `ROLLUP(a)` emits 1 grand-total row, `GROUPING SETS ((), ())`
  //     emits 2 rows, and `GROUPING SETS ((a))` emits 0 rows).
  //   - Ordinary grouped aggregate (`GROUP BY a`) with 0 input rows emits 0 rows.
  if (!state_->has_set_id_col && state_->num_group_cols == 0 &&
      state_->groups.empty()) {
    state_->groups.emplace_back();
    state_->SyncGroupVecTrackedBytes();
    if (Status init_st = InitGroupAggBuffer(state_.get(), &state_->groups.back());
        !init_st.ok()) {
      state_->Cleanup();
      return init_st;
    }
  } else if (state_->has_set_id_col && state_->total_input_rows == 0) {
    for (size_t s = 0; s < state_->grouping_sets.size(); ++s) {
      if (!state_->grouping_sets[s].empty()) {
        continue;
      }
      std::vector<Vector> empty_key_vecs;
      empty_key_vecs.reserve(state_->NumKeyCols());
      empty_key_vecs.emplace_back(Value::MakeInt4(static_cast<int32_t>(s)));
      for (size_t i = 0; i < state_->num_group_cols; ++i) {
        empty_key_vecs.emplace_back(
            Value::Null(state_->group_layout.types()[1 + i]));
      }
      (void)state_->group_keys->AppendRowFromVectors(empty_key_vecs, 0);
      state_->groups.emplace_back();
      state_->SyncGroupVecTrackedBytes();
      if (Status init_st =
              InitGroupAggBuffer(state_.get(), &state_->groups.back());
          !init_st.ok()) {
        state_->Cleanup();
        return init_st;
      }
    }
  }

  if (Status st = FinalizeActiveGroupsToResults(state_.get()); !st.ok()) {
    state_->Cleanup();
    return st;
  }

  // Flush all non-empty spilled partitions onto `pending_partitions` so
  // `HashAggSource` aggregates them one partition at a time.
  if (state_->spilled) {
    for (SequentialSpillFile& part : state_->sink_partitions) {
      if (part.RecordCount() == 0) {
        part.Reset();
        continue;
      }
      if (Status st = part.Flush(); !st.ok()) {
        state_->Cleanup();
        return st;
      }
      state_->tracker.RecordSpill(part.TotalDiskBytes(), 1);
      state_->pending_partitions.push_back(
          HashAggState::PendingPartition{std::move(part), /*depth=*/0});
    }
    state_->sink_partitions.clear();
  }

  state_->ReportTelemetry();
  state_->finalized = true;
  return Status::Ok();
}

// =============================================================================
// HashAggSource
// =============================================================================

HashAggSource::HashAggSource(std::shared_ptr<HashAggState> state,
                             std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

Status HashAggSource::LoadNextPartition() {
  const RowLayout& group_layout = state_->group_layout;
  const RowLayout& spill_layout = state_->spill_layout;
  const size_t g = state_->NumKeyCols();
  const size_t agg_count = state_->agg_specs.size();

  DataChunk batch;
  batch.Initialize(spill_layout.types(), kStandardVectorSize);

  // Build reusable aggregate argument, filter, and distinct-key vector views
  // referencing `batch`. Note: `batch.Reset()` preserves `VectorBuffer`
  // pointers unless shared, so refresh `agg_distinct_vecs` after each
  // `batch.Reset()` inside the loop below.
  std::vector<std::vector<const Vector*>> agg_arg_ptrs(agg_count);
  std::vector<const Vector*> agg_filter_ptrs(agg_count, nullptr);
  for (size_t j = 0; j < agg_count; ++j) {
    const size_t base_col = state_->arg_col_offsets[j];
    const size_t arity = state_->agg_specs[j].arg_types.size();
    agg_arg_ptrs[j].reserve(arity);
    for (size_t a = 0; a < arity; ++a) {
      agg_arg_ptrs[j].push_back(&batch.data(base_col + a));
    }
    if (j < state_->filter_col_offsets.size() &&
        state_->filter_col_offsets[j] != HashAggState::kInvalidColOffset) {
      agg_filter_ptrs[j] = &batch.data(state_->filter_col_offsets[j]);
    }
  }

  std::vector<std::vector<Vector>> agg_distinct_vecs(agg_count);
  std::string jsonb_scratch;

  while (!state_->pending_partitions.empty()) {
    if (state_->exec_ctx != nullptr) {
      if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    HashAggState::PendingPartition part =
        std::move(state_->pending_partitions.back());
    state_->pending_partitions.pop_back();

    state_->DestroyActiveGroups();
    if (state_->active_results != nullptr) {
      state_->active_results->Reset();
    }
    cursor_ = 0;

    const uint64_t seed = HashSeedForDepth(part.depth + 1);
    bool part_frozen = false;
    std::vector<SequentialSpillFile> child_partitions;

    auto freeze_partition = [&]() {
      child_partitions.clear();
      child_partitions.reserve(HashAggState::kNumPartitions);
      for (size_t p = 0; p < HashAggState::kNumPartitions; ++p) {
        child_partitions.emplace_back(
            state_->spill_dir,
            fmt::format("hashagg_d{}_p{}", part.depth + 1, p));
      }
      part_frozen = true;
    };

    {
      SequentialSpillFile::Reader reader = part.file.NewReader();
      if (!reader.status().ok()) {
        return reader.status();
      }

      std::string spill_buf;
      size_t records_seen = 0;

      while (reader.Valid()) {
        if ((records_seen % kCancelCheckStride) == 0 &&
            state_->exec_ctx != nullptr) {
          if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
            return st;
          }
        }

        // Release shared `VectorBuffer` handles before `batch.Reset()` so the
        // batch reuses its buffers in place without reallocating.
        for (auto& dv : agg_distinct_vecs) {
          dv.clear();
        }

        // Decode up to `kStandardVectorSize` spilled records into `batch` so
        // `AggregateFunction::update` runs over standard `FLAT` `Vector`s.
        batch.Reset();
        size_t batch_rows = 0;

        while (reader.Valid() && batch_rows < kStandardVectorSize) {
          const std::string_view payload = reader.Payload();
          if (Status st = spill_layout.DeserializeRowToChunkAt(
                  payload, 0, spill_layout.column_count(), &batch, batch_rows,
                  0);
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

        // Bind fresh `Vector` handles for any `DISTINCT` aggregates after
        // `batch.Reset()` populated this batch's buffers.
        for (size_t j = 0; j < agg_count; ++j) {
          if (!state_->agg_specs[j].is_distinct) {
            continue;
          }
          const size_t base_col = state_->arg_col_offsets[j];
          const size_t arity = state_->agg_specs[j].arg_types.size();
          agg_distinct_vecs[j].clear();
          agg_distinct_vecs[j].reserve(1 + arity);
          agg_distinct_vecs[j].emplace_back(Value::MakeInt8(0));
          for (size_t a = 0; a < arity; ++a) {
            agg_distinct_vecs[j].push_back(batch.data(base_col + a));
          }
        }

        const std::span<const Vector> gb_span = batch.columns().subspan(0, g);

        for (size_t r = 0; r < batch_rows; ++r) {
          const uint64_t h =
              group_layout.HashVectorTuple(gb_span, r, seed, &jsonb_scratch);

          const uint64_t* found =
              state_->group_ht.Find(h, [&](uint64_t existing_gid) {
                return group_layout.EqualCompactRowRangeToVectors(
                    state_->group_keys->RowPtr(existing_gid), 0, gb_span, r);
              });

          size_t group_idx = 0;
          if (found != nullptr) {
            group_idx = static_cast<size_t>(*found);
          } else {
            // Recursive Partition-Freeze skew guard: freeze once `>= 1` group is
            // resident and `work_mem` is hit. Because Partition-Freeze retains
            // and finalizes resident groups in place (instead of migrating them
            // back to disk), freezing at `RowCount() > 0` guarantees >= 1 group
            // finalized per pass without allowing a 2x oversized-group overshoot.
            const uint64_t group_vec_growth =
                (state_->groups.size() == state_->groups.capacity())
                    ? std::max<uint64_t>(state_->groups.capacity(), 1) *
                          sizeof(HashAggGroupState)
                    : 0;
            if (!part_frozen && state_->group_keys->RowCount() > 0 &&
                part.depth < HashAggState::kMaxPartitionDepth &&
                state_->tracker.ShouldSpill(
                    state_->group_ht.NextGrowthBytes() +
                    state_->group_state_bytes + group_vec_growth)) {
              freeze_partition();
            }

            if (part_frozen) {
              // Serialize lazily only once `part_frozen` engages so the common
              // non-frozen partition pass incurs zero duplicate record copies.
              if (Status st = spill_layout.SerializeVectorTuple(
                      batch.columns(), r, &spill_buf);
                  !st.ok()) {
                return st;
              }
              const size_t c_idx = PartitionOfHash(h);
              if (Status st = child_partitions[c_idx].AppendRecord(spill_buf);
                  !st.ok()) {
                return st;
              }
              continue;
            }

            const uint64_t new_gid =
                state_->group_keys->AppendRowFromVectors(gb_span, r);
            group_idx = static_cast<size_t>(new_gid);
            state_->groups.emplace_back();
            state_->SyncGroupVecTrackedBytes();
            if (Status init_st = InitGroupAggBuffer(
                    state_.get(), &state_->groups[group_idx]);
                !init_st.ok()) {
              return init_st;
            }
            (void)state_->group_ht.InsertUnique(h, new_gid);

            if (!part_frozen && state_->group_keys->RowCount() > 0 &&
                part.depth < HashAggState::kMaxPartitionDepth &&
                state_->tracker.ShouldSpill()) {
              freeze_partition();
            }
          }

          for (size_t j = 0; j < agg_count; ++j) {
            if (Status st = UpdateGroupAggregate(
                    state_.get(), j, group_idx, agg_arg_ptrs[j],
                    agg_filter_ptrs[j], &agg_distinct_vecs[j], r,
                    &jsonb_scratch, &spill_buf);
                !st.ok()) {
              return st;
            }
          }

          if (!part_frozen && state_->group_keys->RowCount() > 0 &&
              part.depth < HashAggState::kMaxPartitionDepth &&
              state_->tracker.ShouldSpill()) {
            freeze_partition();
          }
        }
      }
    }

    // Reader is closed; unlink the consumed parent partition immediately.
    part.file.Reset();

    // Flush and enqueue any recursive child partitions produced by skew freeze.
    if (part_frozen) {
      for (SequentialSpillFile& child : child_partitions) {
        if (child.RecordCount() == 0) {
          child.Reset();
          continue;
        }
        if (Status st = child.Flush(); !st.ok()) {
          return st;
        }
        state_->tracker.RecordSpill(child.TotalDiskBytes(), 1);
        state_->pending_partitions.push_back(
            HashAggState::PendingPartition{std::move(child), part.depth + 1});
      }
    }

    if (Status st = FinalizeActiveGroupsToResults(state_.get()); !st.ok()) {
      return st;
    }

    state_->ReportTelemetry();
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

  const uint64_t active_count =
      (state_->active_results != nullptr) ? state_->active_results->RowCount()
                                          : 0;
  if (cursor_ >= active_count) {
    if (state_->active_results != nullptr) {
      state_->active_results->Reset();
    }
    cursor_ = 0;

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

  const uint64_t remaining = state_->active_results->RowCount() - cursor_;
  const size_t batch =
      static_cast<size_t>(std::min<uint64_t>(remaining, kStandardVectorSize));
  state_->active_results->GatherRangeToChunk(cursor_, batch, 0,
                                             output_types_.size(), chunk);
  cursor_ += batch;

  if (cursor_ >= state_->active_results->RowCount()) {
    state_->active_results->Reset();
    cursor_ = 0;
    if (state_->pending_partitions.empty()) {
      state_->Cleanup();
    }
  }

  return SourceResult::HAVE_MORE_OUTPUT;
}

void HashAggSource::Close() noexcept {
  if (state_ != nullptr) {
    state_->Cleanup();
  }
}

}  // namespace rocksql
