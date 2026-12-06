// =============================================================================
// execution/operators/hash_agg.cpp — Partition-Freeze Spillable Hash Aggregate
// =============================================================================
//
// Implements `HashAggState`, `HashAggSink`, and `HashAggSource` generically
// over `AggregateFunction` descriptors from `FunctionRegistry`:
//   - Stores group keys compactly in `TupleDataCollection` and indexes groups
//     via `LinearProbingHashTable` (eliminating `std::unordered_map<string>`
//     and per-group `std::vector<Value>` boxing).
//   - Packs all aggregate states for each group into pointer-stable,
//     over-aligned slots allocated from progressive `AggStateArena` blocks
//     (4 KiB -> 64 KiB cap) tracked accurately in `MemoryTracker`, dispatches
//     vectorized `AggregateFunction::update_batch`/`combine_batch` kernels
//     column-major (with automatic scalar fallback), and invokes deterministic
//     RAII `destroy` hooks strictly before arena teardown.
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

#include "execution/operators/hash_agg_distinct_operators.hpp"
#include "execution/parallel_executor.hpp"
#include "execution/spill_partition_set.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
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

constexpr size_t kCancelCheckStride = kSpillCancelCheckStride;

constexpr bool IsPowerOfTwo(size_t value) noexcept {
  return value != 0 && (value & (value - 1)) == 0;
}

constexpr size_t AlignUp(size_t offset, size_t align) noexcept {
  return (offset + align - 1) & ~(align - 1);
}

[[nodiscard]] constexpr uint64_t HashSeedForDepth(uint32_t depth) noexcept {
  return SpillHashSeedForDepth(depth);
}

[[nodiscard]] constexpr size_t PartitionOfHash(uint64_t hash) noexcept {
  return SpillPartitionOfHash(hash, HashAggState::kNumPartitions);
}

// Returns true iff any registered aggregate reports variable-sized dynamic heap
// bytes (e.g. `STRING_AGG`, `ARRAY_AGG`), requiring per-row hot-group spill
// checks rather than chunk-deferred column-major `update_batch`.
[[nodiscard]] bool HasDynamicBytesAgg(
    const std::vector<AggregateExecSpec>& specs) noexcept {
  for (const AggregateExecSpec& spec : specs) {
    if (spec.func != nullptr && spec.func->dynamic_bytes != nullptr) {
      return true;
    }
  }
  return false;
}

// Allocates a group's over-aligned aggregate state slot from
// `state->state_arena` and placement-initializes every aggregate slot via
// `spec.func->init`.
Status InitGroupAggBuffer(HashAggState* state, HashAggGroupState* group) {
  group->state_buf = nullptr;
  group->initialized_count = 0;

  if (state->agg_specs.empty() || state->group_state_bytes == 0) {
    return Status::Ok();
  }

  group->state_buf = state->state_arena.Allocate(state->group_state_bytes,
                                                 state->group_state_align);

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

// Invokes `spec.func->update` and reconciles any dynamic heap growth (e.g.
// `array_agg` / `string_agg`) with `state->tracker`.
Status UpdateAggSlotWithTracking(HashAggState* state,
                                 const AggregateExecSpec& spec,
                                 const std::vector<const Vector*>& arg_ptrs,
                                 size_t r, uint8_t* slot) {
  const uint64_t before = (spec.func->dynamic_bytes != nullptr)
                              ? spec.func->dynamic_bytes(spec, slot)
                              : 0;
  Status st = spec.func->update(spec, arg_ptrs, r, slot);
  if (spec.func->dynamic_bytes != nullptr) {
    const uint64_t after = spec.func->dynamic_bytes(spec, slot);
    state->AdjustTrackedAggDynamicBytes(before, after);
  }
  return st;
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
    return UpdateAggSlotWithTracking(state, spec, arg_ptrs, r,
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
          state->spill_dir, fmt::format("hashagg_dist_a{}_d0_p{}", agg_idx, p),
          SpillCompressionForExec(state->exec_ctx));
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

  if (Status st = UpdateAggSlotWithTracking(state, spec, arg_ptrs, r,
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
          state->spill_dir, fmt::format("hashagg_dist_a{}_d0_p{}", agg_idx, p),
          SpillCompressionForExec(state->exec_ctx));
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
      state->tracker.RecordSpill(part.TotalDiskBytes(), 1,
                                 part.TotalUncompressedBytes());
      worklist.push_back(HashAggState::PendingPartition{
          std::move(part), SequentialSpillFile{}, /*depth=*/0});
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
              fmt::format("hashagg_dist_a{}_d{}_p{}", j, part.depth + 1, p),
              SpillCompressionForExec(state->exec_ctx));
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
            if (Status st = UpdateAggSlotWithTracking(
                    state, spec, arg_ptrs, r,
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
          state->tracker.RecordSpill(child.TotalDiskBytes(), 1,
                                     child.TotalUncompressedBytes());
          worklist.push_back(HashAggState::PendingPartition{
              std::move(child), SequentialSpillFile{}, part.depth + 1});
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

// Appends a 32-bit little-endian length prefix followed by `payload` to `*out`.
void AppendLenPrefixedBytes(std::string_view payload, std::string* out) {
  const uint32_t len = static_cast<uint32_t>(payload.size());
  const size_t pos = out->size();
  out->resize(pos + sizeof(uint32_t));
  std::memcpy(out->data() + pos, &len, sizeof(uint32_t));
  out->append(payload.data(), payload.size());
}

// Reads a 32-bit little-endian length-prefixed slice from `rec` at `*offset`.
Status ReadLenPrefixedBytes(std::string_view rec, size_t* offset,
                            std::string_view* out) {
  if (*offset + sizeof(uint32_t) > rec.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashAgg: truncated length prefix in partial agg spill record");
  }
  uint32_t len = 0;
  std::memcpy(&len, rec.data() + *offset, sizeof(uint32_t));
  *offset += sizeof(uint32_t);
  if (*offset + len > rec.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashAgg: truncated payload in partial agg spill record");
  }
  *out = rec.substr(*offset, len);
  *offset += len;
  return Status::Ok();
}

// Combines every aggregate slot from `src` into `dst`, reconciling any dynamic
// heap growth with `dst_state->tracker`.
Status MergeGroupStates(HashAggState* dst_state,
                        const std::vector<AggregateExecSpec>& specs,
                        const HashAggGroupState& src,
                        HashAggGroupState* dst) {
  for (size_t j = 0; j < specs.size(); ++j) {
    const AggregateExecSpec& spec = specs[j];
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
    if (spec.func->dynamic_bytes != nullptr && dst_state != nullptr) {
      const uint64_t after = spec.func->dynamic_bytes(spec, dst_slot);
      dst_state->AdjustTrackedAggDynamicBytes(before, after);
    }
    if (!st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

// Serializes one group `(compact_key, partial_agg_states...)` into a
// self-contained length-prefixed binary record for `partial_agg_partitions`.
Status SerializePartialGroupRecord(const HashAggState& state,
                                   const uint8_t* compact_key,
                                   const HashAggGroupState& grp,
                                   std::string* key_buf, std::string* agg_buf,
                                   std::string* out) {
  out->clear();
  key_buf->clear();
  if (Status st = state.group_layout.SerializeRow(compact_key, key_buf);
      !st.ok()) {
    return st;
  }
  AppendLenPrefixedBytes(*key_buf, out);

  for (size_t j = 0; j < state.agg_specs.size(); ++j) {
    const AggregateExecSpec& spec = state.agg_specs[j];
    if (spec.func == nullptr || spec.func->serialize == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "HashAgg: aggregate function missing serialize callback for spilled "
          "parallel combine");
    }
    agg_buf->clear();
    if (Status st = spec.func->serialize(
            spec, grp.state_buf + spec.state_offset, agg_buf);
        !st.ok()) {
      return st;
    }
    AppendLenPrefixedBytes(*agg_buf, out);
  }
  return Status::Ok();
}

void EnsurePartialAggPartitions(HashAggState* state) {
  if (!state->partial_agg_partitions.empty()) {
    return;
  }
  state->partial_agg_partitions.reserve(HashAggState::kNumPartitions);
  const SpillCompressionCodec compress = SpillCompressionForExec(state->exec_ctx);
  for (size_t p = 0; p < HashAggState::kNumPartitions; ++p) {
    state->partial_agg_partitions.emplace_back(
        state->spill_dir, fmt::format("hashagg_pagg_d0_p{}", p), compress);
  }
}

void EnsureGlobalPartialAggFile(HashAggState* state) {
  if (!state->partial_agg_partitions.empty()) {
    return;
  }
  state->partial_agg_partitions.emplace_back(
      state->spill_dir, "hashagg_pagg_global",
      SpillCompressionForExec(state->exec_ctx));
}

// Serializes the single ungrouped global group (`src->groups[0]`) into
// `dst->partial_agg_partitions[0]` so unbounded accumulators (e.g. `array_agg`)
// stay within `work_mem` during `Consume`.
Status SpillUngroupedGlobalToPartial(HashAggState* src, HashAggState* dst,
                                     std::string* agg_buf,
                                     std::string* rec_buf) {
  if (src->groups.empty()) {
    return Status::Ok();
  }
  EnsureGlobalPartialAggFile(dst);
  rec_buf->clear();
  for (size_t j = 0; j < src->agg_specs.size(); ++j) {
    const AggregateExecSpec& spec = src->agg_specs[j];
    if (spec.func == nullptr || spec.func->serialize == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "HashAgg: aggregate missing serialize callback for global spill");
    }
    agg_buf->clear();
    if (Status st = spec.func->serialize(
            spec, src->groups[0].state_buf + spec.state_offset, agg_buf);
        !st.ok()) {
      return st;
    }
    AppendLenPrefixedBytes(*agg_buf, rec_buf);
  }
  return dst->partial_agg_partitions[0].AppendRecord(*rec_buf);
}

// Replays all spilled global partial aggregate records from `file` into
// `state->groups[0]` via `deserialize` + `combine`, then unlinks `file`.
Status ReplayUngroupedPartialFile(HashAggState* state,
                                  SequentialSpillFile* file) {
  if (file == nullptr || file->RecordCount() == 0) {
    if (file != nullptr) {
      file->Reset();
    }
    return Status::Ok();
  }
  if (Status st = file->Flush(); !st.ok()) {
    return st;
  }
  state->tracker.RecordSpill(file->TotalDiskBytes(), 1,
                             file->TotalUncompressedBytes());

  if (state->groups.empty()) {
    state->groups.emplace_back();
    state->SyncGroupVecTrackedBytes();
    if (Status init_st = InitGroupAggBuffer(state, &state->groups[0]);
        !init_st.ok()) {
      return init_st;
    }
  }

  struct AlignedScratchBuf {
    uint8_t* ptr = nullptr;
    size_t align = alignof(std::max_align_t);
    ~AlignedScratchBuf() noexcept {
      if (ptr != nullptr) {
        ::operator delete(ptr, std::align_val_t{align});
      }
    }
  } tmp_agg_buf;

  if (state->group_state_bytes > 0) {
    tmp_agg_buf.align = state->group_state_align;
    tmp_agg_buf.ptr = static_cast<uint8_t*>(
        ::operator new(state->group_state_bytes,
                       std::align_val_t{state->group_state_align}));
  }

  {
    SequentialSpillFile::Reader reader = file->NewReader();
    if (!reader.status().ok()) {
      return reader.status();
    }
    size_t seen = 0;
    while (reader.Valid()) {
      if ((seen % kCancelCheckStride) == 0 && state->exec_ctx != nullptr) {
        if (Status st = state->exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }
      const std::string_view rec = reader.Payload();
      size_t off = 0;
      for (size_t j = 0; j < state->agg_specs.size(); ++j) {
        const AggregateExecSpec& spec = state->agg_specs[j];
        std::string_view agg_bytes;
        if (Status st = ReadLenPrefixedBytes(rec, &off, &agg_bytes); !st.ok()) {
          return st;
        }
        if (spec.func == nullptr || spec.func->init == nullptr ||
            spec.func->deserialize == nullptr ||
            spec.func->combine == nullptr) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "HashAgg: aggregate missing init/deserialize/combine");
        }
        uint8_t* tmp_slot = tmp_agg_buf.ptr + spec.state_offset;
        spec.func->init(spec, tmp_slot);
        struct SlotDestroyGuard {
          const AggregateExecSpec* spec_ptr;
          uint8_t* slot;
          ~SlotDestroyGuard() noexcept {
            if (spec_ptr->func->destroy != nullptr) {
              spec_ptr->func->destroy(*spec_ptr, slot);
            }
          }
        } destroy_guard{&spec, tmp_slot};

        if (Status st = spec.func->deserialize(spec, agg_bytes, tmp_slot);
            !st.ok()) {
          return st;
        }
        uint8_t* dst_slot = state->groups[0].state_buf + spec.state_offset;
        const uint64_t before = (spec.func->dynamic_bytes != nullptr)
                                    ? spec.func->dynamic_bytes(spec, dst_slot)
                                    : 0;
        Status cst = spec.func->combine(spec, tmp_slot, dst_slot);
        if (spec.func->dynamic_bytes != nullptr) {
          const uint64_t after = spec.func->dynamic_bytes(spec, dst_slot);
          state->AdjustTrackedAggDynamicBytes(before, after);
        }
        if (!cst.ok()) {
          return cst;
        }
      }
      if (off != rec.size()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "HashAgg: trailing bytes in global partial agg spill record");
      }
      ++seen;
      reader.Next();
    }
    if (!reader.status().ok()) {
      return reader.status();
    }
  }

  file->Reset();
  return Status::Ok();
}

void EnsureSinkPartitions(HashAggState* state) {
  if (!state->sink_partitions.empty()) {
    return;
  }
  state->sink_partitions.reserve(HashAggState::kNumPartitions);
  const SpillCompressionCodec compress = SpillCompressionForExec(state->exec_ctx);
  for (size_t p = 0; p < HashAggState::kNumPartitions; ++p) {
    state->sink_partitions.emplace_back(
        state->spill_dir, fmt::format("hashagg_d0_p{}", p), compress);
  }
}

// Streams all records from `src` into `dst`, then unlinks `src` immediately.
Status CopySpillFileRecords(SequentialSpillFile* src, SequentialSpillFile* dst,
                            const ExecContext* exec_ctx) {
  if (src == nullptr || dst == nullptr || src->RecordCount() == 0) {
    if (src != nullptr) {
      src->Reset();
    }
    return Status::Ok();
  }
  if (Status st = src->Flush(); !st.ok()) {
    return st;
  }
  {
    SequentialSpillFile::Reader reader = src->NewReader();
    if (!reader.status().ok()) {
      return reader.status();
    }
    size_t count = 0;
    while (reader.Valid()) {
      if ((count % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }
      if (Status st = dst->AppendRecord(reader.Payload()); !st.ok()) {
        return st;
      }
      ++count;
      reader.Next();
    }
    if (!reader.status().ok()) {
      return reader.status();
    }
  }
  src->Reset();
  return Status::Ok();
}

// Serializes every resident group in `src` into `dst->partial_agg_partitions`
// using depth-0 partition hashing (`HashSeedForDepth(0)`).
Status SpillResidentGroupsToPartialPartitions(HashAggState* src,
                                              HashAggState* dst,
                                              std::string* jsonb_scratch,
                                              std::string* key_buf,
                                              std::string* agg_buf,
                                              std::string* rec_buf) {
  if (src->groups.empty()) {
    return Status::Ok();
  }
  EnsurePartialAggPartitions(dst);

  const uint64_t seed0 = HashSeedForDepth(0);
  for (size_t gid = 0; gid < src->groups.size(); ++gid) {
    if ((gid % kCancelCheckStride) == 0 && dst->exec_ctx != nullptr) {
      if (Status st = dst->exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    const uint8_t* key_ptr = src->group_keys->RowPtr(static_cast<uint64_t>(gid));
    const uint64_t h =
        src->group_layout.HashCompactRow(key_ptr, seed0, jsonb_scratch);
    if (Status st = SerializePartialGroupRecord(*src, key_ptr, src->groups[gid],
                                                key_buf, agg_buf, rec_buf);
        !st.ok()) {
      return st;
    }
    const size_t p = PartitionOfHash(h);
    if (Status st = dst->partial_agg_partitions[p].AppendRecord(*rec_buf);
        !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

}  // namespace

// =============================================================================
// AggStateArena
// =============================================================================

AggStateArena::AggStateArena(MemoryTracker* tracker) noexcept
    : tracker_(tracker) {}

AggStateArena::~AggStateArena() noexcept { Reset(); }

size_t AggStateArena::ComputeNextBlockSize(size_t slot_bytes,
                                           size_t block_align) const noexcept {
  size_t base = kInitialBlockBytes;
  if (!blocks_.empty()) {
    const size_t prev_cap = blocks_.back().capacity;
    base = (prev_cap >= kMaxBlockBytes)
               ? kMaxBlockBytes
               : std::min<size_t>(prev_cap * 2, kMaxBlockBytes);
  }
  const size_t min_needed = AlignUp(slot_bytes, block_align);
  return std::max<size_t>(base, min_needed);
}

uint64_t AggStateArena::NextBlockGrowthBytes(size_t slot_bytes,
                                             size_t slot_align) const noexcept {
  // Zero-aggregate `GROUP BY` queries never allocate aggregate state slots and
  // must report 0 growth bytes so tight `work_mem` queries never freeze early.
  if (slot_bytes == 0) {
    return 0;
  }

  const size_t safe_align =
      (slot_align == 0) ? alignof(std::max_align_t) : slot_align;
  const size_t block_align = std::max(safe_align, alignof(std::max_align_t));

  if (!blocks_.empty()) {
    const Block& tail = blocks_.back();
    const size_t aligned_used = AlignUp(tail.used, safe_align);
    if (tail.align >= block_align && aligned_used <= tail.capacity &&
        slot_bytes <= tail.capacity - aligned_used) {
      return 0;
    }
  }

  return static_cast<uint64_t>(ComputeNextBlockSize(slot_bytes, block_align));
}

uint8_t* AggStateArena::Allocate(size_t slot_bytes, size_t slot_align) {
  if (slot_bytes == 0) {
    return nullptr;
  }

  const size_t safe_align =
      (slot_align == 0) ? alignof(std::max_align_t) : slot_align;
  const size_t block_align = std::max(safe_align, alignof(std::max_align_t));

  if (!blocks_.empty()) {
    Block& tail = blocks_.back();
    const size_t aligned_used = AlignUp(tail.used, safe_align);
    if (tail.align >= block_align && aligned_used <= tail.capacity &&
        slot_bytes <= tail.capacity - aligned_used) {
      uint8_t* ptr = tail.data + aligned_used;
      tail.used = aligned_used + slot_bytes;
      return ptr;
    }
  }

  const size_t cap = ComputeNextBlockSize(slot_bytes, block_align);
  auto* mem =
      static_cast<uint8_t*>(::operator new(cap, std::align_val_t{block_align}));
  blocks_.push_back(Block{mem, cap, slot_bytes, block_align});

  const uint64_t cap_u64 = static_cast<uint64_t>(cap);
  tracked_bytes_ += cap_u64;
  if (tracker_ != nullptr) {
    tracker_->Reserve(cap_u64);
  }
  return mem;
}

void AggStateArena::Reset() noexcept {
  for (Block& b : blocks_) {
    if (b.data != nullptr) {
      ::operator delete(b.data, std::align_val_t{b.align});
    }
  }
  blocks_.clear();

  if (tracked_bytes_ > 0) {
    if (tracker_ != nullptr) {
      tracker_->Release(tracked_bytes_);
    }
    tracked_bytes_ = 0;
  }
}

// =============================================================================
// HashAggState
// =============================================================================

HashAggState::HashAggState(const ExecContext* ctx,
                           detail::PipelineTelemetryTable* tel,
                           const PhysicalPlanNode* node,
                           uint64_t work_mem_override)
    : tracker((ctx != nullptr) ? ctx->services.memory_manager : nullptr,
              (work_mem_override > 0)
                  ? work_mem_override
                  : ((ctx != nullptr) ? ctx->config.work_mem_bytes
                                      : kDefaultWorkMemBytes),
              ExecMemoryClass(ctx)),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      spill_dir((ctx != nullptr) ? ctx->config.spill_dir : std::string{}),
      group_ht(&tracker),
      state_arena(&tracker) {}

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

void HashAggState::AdjustTrackedAggDynamicBytes(uint64_t before,
                                                uint64_t after) noexcept {
  if (after > before) {
    const uint64_t delta = after - before;
    tracked_agg_dynamic_bytes += delta;
    tracker.Reserve(delta);
  } else if (before > after) {
    const uint64_t delta = std::min(before - after, tracked_agg_dynamic_bytes);
    tracked_agg_dynamic_bytes -= delta;
    tracker.Release(delta);
  }
}

void HashAggState::DestroyActiveGroups() noexcept {
  // Destroy every initialized aggregate state strictly BEFORE resetting
  // `state_arena` so non-trivial destructors (`std::string`, `std::vector`,
  // `std::optional<Value>`) run while arena memory is still valid.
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

    grp.state_buf = nullptr;
    grp.initialized_count = 0;
  }

  state_arena.Reset();

  std::vector<HashAggGroupState>{}.swap(groups);
  SyncGroupVecTrackedBytes();

  if (tracked_agg_dynamic_bytes > 0) {
    tracker.Release(tracked_agg_dynamic_bytes);
    tracked_agg_dynamic_bytes = 0;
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
  ReportSpillTelemetry(telemetry, plan_node, tracker, &reported_spilled_bytes,
                       &reported_spill_runs,
                       &reported_spilled_uncompressed_bytes);
}

void HashAggState::Cleanup() noexcept {
  DestroyActiveGroups();

  if (active_results != nullptr) {
    active_results->Reset();
  }

  for (auto& part_res : partitioned_results) {
    if (part_res != nullptr) {
      part_res->Reset();
    }
  }
  partitioned_results.clear();

  for (SequentialSpillFile& part : sink_partitions) {
    part.Reset();
  }
  sink_partitions.clear();

  for (SequentialSpillFile& part : partial_agg_partitions) {
    part.Reset();
  }
  partial_agg_partitions.clear();

  for (PendingPartition& part : pending_partitions) {
    part.file.Reset();
    part.partial_agg_file.Reset();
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
      grouping_sets_orig_(grouping_sets),
      grouping_func_args_orig_(grouping_func_args),
      exec_ctx_(exec_ctx),
      gb_exec_(exec_ctx) {
  // Initialize persistent stateful executors for `group_by_` and every
  // aggregate's optional `FILTER` and argument expressions.
  gb_vecs_.reserve(group_by_.size());
  for (const auto& gb : group_by_) {
    if (gb == nullptr) {
      gb_exec_valid_ = false;
      gb_exec_.ClearExpressions();
      gb_vecs_.clear();
      break;
    }
    gb_exec_.AddExpression(*gb);
    gb_vecs_.emplace_back(gb->return_type, kStandardVectorSize);
  }

  agg_slots_.resize(aggregates_.size());
  for (size_t j = 0; j < aggregates_.size(); ++j) {
    AggExprSlots& slot = agg_slots_[j];
    slot.filter_exec.SetContext(exec_ctx);
    slot.arg_exec.SetContext(exec_ctx);
    const auto& agg = aggregates_[j];
    if (agg == nullptr) {
      slot.arg_exec_valid = false;
      continue;
    }

    if (agg->filter_expr != nullptr) {
      slot.filter_exec.AddExpression(*agg->filter_expr);
      slot.filter_vec.emplace(LogicalType{TypeId::BOOLEAN},
                              kStandardVectorSize);
    }

    slot.arg_vecs.reserve(agg->args.size());
    slot.eval_vecs.reserve(agg->args.size());
    for (const auto& arg : agg->args) {
      if (arg == nullptr) {
        slot.arg_exec_valid = false;
        slot.arg_exec.ClearExpressions();
        slot.arg_vecs.clear();
        slot.eval_vecs.clear();
        break;
      }
      slot.arg_exec.AddExpression(*arg);
      slot.arg_vecs.emplace_back(arg->return_type, kStandardVectorSize);
      slot.eval_vecs.emplace_back(arg->return_type, kStandardVectorSize);
    }
  }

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

  // RAII guard ensures every reusable `Vector` (including shallow copies inside
  // `distinct_vecs`) releases upstream `chunk` buffer references before
  // `Consume()` returns so `source_chunk.Reset()` reuses its buffers in-place.
  struct ConsumeRefGuard {
    std::vector<Vector>* gb_vecs;
    std::vector<AggExprSlots>* slots;
    ~ConsumeRefGuard() noexcept {
      for (AggExprSlots& slot : *slots) {
        slot.distinct_vecs.clear();
        if (slot.filter_vec.has_value()) {
          slot.filter_vec->ReleaseSharedRef();
        }
        for (Vector& v : slot.arg_vecs) {
          v.ReleaseSharedRef();
        }
        for (Vector& v : slot.eval_vecs) {
          v.ReleaseSharedRef();
        }
      }
      for (Vector& v : *gb_vecs) {
        v.ReleaseSharedRef();
      }
    }
  } ref_guard{&gb_vecs_, &agg_slots_};

  // 1. Evaluate all GROUP BY key expressions over the incoming batch.
  if (!gb_exec_valid_ || gb_exec_.expression_count() != group_by_.size()) {
    state_->Cleanup();
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashAggSink encountered null group_by expression");
  }
  for (size_t i = 0; i < group_by_.size(); ++i) {
    if (Status st = gb_exec_.EvaluateExpression(i, chunk, &gb_vecs_[i]);
        !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  // 2. Evaluate every argument expression and optional `FILTER (WHERE ...)`
  //    predicate of every registered aggregate once for the batch.
  const size_t agg_count = aggregates_.size();
  std::vector<std::vector<const Vector*>> agg_arg_ptrs(agg_count);
  std::vector<const Vector*> agg_filter_ptrs(agg_count, nullptr);

  for (size_t j = 0; j < agg_count; ++j) {
    const auto& agg = aggregates_[j];
    AggExprSlots& slot = agg_slots_[j];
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
    filter_sel_.indices.clear();
    size_t pass_count = row_count;
    bool has_selective_filter = false;

    if (agg->filter_expr != nullptr) {
      if (Status st =
              slot.filter_exec.EvaluateExpression(0, chunk, &(*slot.filter_vec));
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      agg_filter_ptrs[j] = &(*slot.filter_vec);

      const Vector& fvec = *slot.filter_vec;
      filter_sel_.reserve(row_count);
      for (size_t r = 0; r < row_count; ++r) {
        if (!fvec.IsNull(r) && fvec.GetBool(r)) {
          filter_sel_.indices.push_back(static_cast<uint32_t>(r));
        }
      }
      pass_count = filter_sel_.size();
      has_selective_filter = (pass_count < row_count);
    }

    DataChunk filtered_chunk;
    if (has_selective_filter && pass_count > 0) {
      filtered_chunk.Reference(chunk);
      filtered_chunk.Slice(filter_sel_, pass_count);
    }

    if (!slot.arg_exec_valid ||
        slot.arg_exec.expression_count() != agg->args.size()) {
      state_->Cleanup();
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "HashAggSink: aggregate missing argument expr");
    }

    agg_arg_ptrs[j].reserve(agg->args.size());
    for (size_t a = 0; a < agg->args.size(); ++a) {
      Vector& dst_vec = slot.arg_vecs[a];
      if (!has_selective_filter) {
        if (Status st = slot.arg_exec.EvaluateExpression(a, chunk, &dst_vec);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
      } else {
        // Pre-fill excluded slots with typed NULLs so spill serialization of
        // excluded rows never touches uninitialized slots, and evaluate `arg`
        // strictly on the `pass_count` passing rows.
        dst_vec.Reset(row_count);
        for (size_t r = 0; r < row_count; ++r) {
          dst_vec.SetNull(r);
        }

        if (pass_count > 0) {
          Vector& eval_vec = slot.eval_vecs[a];
          if (Status st = slot.arg_exec.EvaluateExpression(a, filtered_chunk,
                                                           &eval_vec);
              !st.ok()) {
            state_->Cleanup();
            return st;
          }
          for (size_t idx = 0; idx < pass_count; ++idx) {
            const size_t dst_row = filter_sel_.indices[idx];
            if (eval_vec.type().id == TypeId::SQL_NULL || eval_vec.IsNull(idx)) {
              dst_vec.SetNull(dst_row);
            } else {
              dst_vec.SetValue(dst_row, eval_vec.GetValue(idx));
            }
          }
          eval_vec.ReleaseSharedRef();
        }
      }
    }
    for (const Vector& v : slot.arg_vecs) {
      agg_arg_ptrs[j].push_back(&v);
    }

    slot.distinct_vecs.clear();
    if (agg->is_distinct) {
      slot.distinct_vecs.reserve(1 + slot.arg_vecs.size());
      slot.distinct_vecs.emplace_back(Value::MakeInt8(0));
      for (const Vector& v : slot.arg_vecs) {
        slot.distinct_vecs.push_back(v);
      }
    }
  }

  auto init_sink_partitions = [&]() {
    state_->sink_partitions.clear();
    state_->sink_partitions.reserve(HashAggState::kNumPartitions);
    const SpillCompressionCodec compress = SpillCompressionForExec(exec_ctx_);
    for (size_t p = 0; p < HashAggState::kNumPartitions; ++p) {
      state_->sink_partitions.emplace_back(
          state_->spill_dir, fmt::format("hashagg_d0_p{}", p), compress);
    }
    state_->spilled = true;
  };

  const bool has_distinct_agg = HasDistinctAgg();
  const bool has_dynamic_agg = HasDynamicBytesAgg(state_->agg_specs);

  // 3. Ungrouped global aggregate fast path (`GROUP BY` absent and no explicit
  //    grouping sets): single group; any `agg(DISTINCT ...)` spills
  //    independently via `DistinctAggTracker`, while unbounded variable-size
  //    accumulators (`array_agg`, `string_agg`) flush partial states to disk
  //    whenever `work_mem` is exceeded.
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

    if (!has_distinct_agg && !has_dynamic_agg) {
      uint8_t* single_state = state_->groups[0].state_buf;
      for (size_t j = 0; j < agg_count; ++j) {
        const AggregateExecSpec& spec = state_->agg_specs[j];
        if (spec.func->update_batch != nullptr) {
          if (agg_filter_ptrs[j] == nullptr) {
            if (Status st = spec.func->update_batch(
                    spec, agg_arg_ptrs[j], row_count, /*row_indices=*/nullptr,
                    row_count, /*group_states=*/nullptr, single_state,
                    spec.state_offset);
                !st.ok()) {
              state_->Cleanup();
              return st;
            }
          } else {
            batch_filtered_rows_.clear();
            batch_filtered_rows_.reserve(row_count);
            for (size_t r = 0; r < row_count; ++r) {
              if (RowPassesAggFilter(agg_filter_ptrs[j], r)) {
                batch_filtered_rows_.push_back(static_cast<uint32_t>(r));
              }
            }
            if (!batch_filtered_rows_.empty()) {
              if (Status st = spec.func->update_batch(
                      spec, agg_arg_ptrs[j], row_count,
                      batch_filtered_rows_.data(), batch_filtered_rows_.size(),
                      /*group_states=*/nullptr, single_state,
                      spec.state_offset);
                  !st.ok()) {
                state_->Cleanup();
                return st;
              }
            }
          }
        } else {
          for (size_t r = 0; r < row_count; ++r) {
            if (Status st = UpdateGroupAggregate(
                    state_.get(), j, 0, agg_arg_ptrs[j], agg_filter_ptrs[j],
                    &agg_slots_[j].distinct_vecs, r, &jsonb_scratch_,
                    &spill_buf_);
                !st.ok()) {
              state_->Cleanup();
              return st;
            }
          }
        }
      }
      return SinkResult::NEED_MORE_INPUT;
    }

    for (size_t r = 0; r < row_count; ++r) {
      for (size_t j = 0; j < agg_count; ++j) {
        if (Status st = UpdateGroupAggregate(
                state_.get(), j, 0, agg_arg_ptrs[j], agg_filter_ptrs[j],
                &agg_slots_[j].distinct_vecs, r, &jsonb_scratch_, &spill_buf_);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
      }

      if (!has_distinct_agg && !state_->spill_dir.empty() &&
          state_->tracked_agg_dynamic_bytes > 0 &&
          state_->tracker.ShouldSpill()) {
        if (Status st = SpillUngroupedGlobalToPartial(
                state_.get(), state_.get(), &agg_buf_, &rec_buf_);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        state_->DestroyActiveGroups();
        state_->groups.emplace_back();
        state_->SyncGroupVecTrackedBytes();
        if (Status init_st =
                InitGroupAggBuffer(state_.get(), &state_->groups[0]);
            !init_st.ok()) {
          state_->Cleanup();
          return init_st;
        }
        state_->spilled = true;
        state_->resident_flushed_to_partial = true;
      }
    }
    return SinkResult::NEED_MORE_INPUT;
  }

  // 4. Grouped aggregation using compact `TupleDataCollection` +
  //    `LinearProbingHashTable` + `AggStateArena` with Partition-Freeze
  //    spilling. Shared lambda processes one `(key_vecs)` view across all rows
  //    of `chunk` so standard `GROUP BY` runs once and `GROUPING SETS / ROLLUP
  //    / CUBE` loops over `set_id = 0..K-1` reusing already-evaluated vectors.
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
        for (const Vector& v : agg_slots_[j].arg_vecs) {
          local_spill_cols.push_back(v);
        }
      }
      for (size_t j = 0; j < agg_count; ++j) {
        if (agg_slots_[j].filter_vec.has_value()) {
          local_spill_cols.push_back(*agg_slots_[j].filter_vec);
        }
      }
    };

    // Stage 1: Vectorized column-major batch hashing for the entire chunk.
    batch_hashes_.resize(row_count);
    group_layout.HashVectorTupleBatch(key_vecs, row_count, seed0,
                                      batch_hashes_.data(), &jsonb_scratch_,
                                      &key_fmt_);

    constexpr size_t kPrefetchDist = 16;

    // Stage 2 (Dynamic-bytes aggregates path): retain per-row hot-group
    // partial flush guards because `DestroyActiveGroups()` can reclaim RAM
    // mid-chunk while still benefitting from batch hashing, prefetching, and
    // arena state slots.
    if (has_dynamic_agg) {
      for (size_t r = 0; r < row_count; ++r) {
        if (r + kPrefetchDist < row_count) {
          state_->group_ht.PrefetchGroup(batch_hashes_[r + kPrefetchDist]);
        }
        const uint64_t h = batch_hashes_[r];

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
          const uint64_t arena_growth = state_->state_arena.NextBlockGrowthBytes(
              state_->group_state_bytes, state_->group_state_align);
          const bool raw_frozen =
              state_->spilled && !state_->sink_partitions.empty();
          if (!raw_frozen && !state_->spill_dir.empty() &&
              state_->group_keys->RowCount() > 0 &&
              state_->tracker.ShouldSpill(state_->group_ht.NextGrowthBytes() +
                                          arena_growth + group_vec_growth)) {
            init_sink_partitions();
          }

          if (state_->spilled && !state_->sink_partitions.empty()) {
            ensure_local_spill();
            if (Status st = state_->spill_layout.SerializeVectorTuple(
                    local_spill_cols, r, &spill_buf_);
                !st.ok()) {
              return st;
            }
            const size_t part_idx = PartitionOfHash(h);
            if (Status st =
                    state_->sink_partitions[part_idx].AppendRecord(spill_buf_);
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

          if (!state_->spill_dir.empty() && state_->sink_partitions.empty() &&
              state_->tracker.ShouldSpill()) {
            init_sink_partitions();
          }
        }

        for (size_t j = 0; j < agg_count; ++j) {
          if (Status st = UpdateGroupAggregate(
                  state_.get(), j, group_idx, agg_arg_ptrs[j],
                  agg_filter_ptrs[j], &agg_slots_[j].distinct_vecs, r,
                  &jsonb_scratch_, &spill_buf_);
              !st.ok()) {
            return st;
          }
        }

        // Hot-group dynamic-accumulator spill guard: when unbounded
        // accumulators (`array_agg`, `string_agg`) exceed `work_mem`, flush
        // resident groups into `partial_agg_partitions` and reclaim RAM.
        if (!has_distinct_agg && !state_->spill_dir.empty() &&
            state_->tracked_agg_dynamic_bytes > 0 &&
            state_->group_keys->RowCount() > 0 &&
            state_->tracker.ShouldSpill()) {
          if (Status st = SpillResidentGroupsToPartialPartitions(
                  state_.get(), state_.get(), &jsonb_scratch_, &key_buf_,
                  &agg_buf_, &rec_buf_);
              !st.ok()) {
            return st;
          }
          state_->DestroyActiveGroups();
          state_->spilled = true;
          state_->resident_flushed_to_partial = true;
        } else if (state_->sink_partitions.empty() &&
                   !state_->spill_dir.empty() &&
                   state_->group_keys->RowCount() > 0 &&
                   state_->tracker.ShouldSpill()) {
          init_sink_partitions();
        }
      }
      return Status::Ok();
    }

    // Stage 2 (Standard analytical batch path): resolve / allocate every
    // resident group with software prefetching and collect ONLY resident rows
    // into `(batch_active_rows_, batch_group_ids_, batch_active_states_)`.
    // Spilled rows skip insertion cleanly without relying on `state_buf ==
    // nullptr` as a sentinel (so 0-aggregate `GROUP BY` works seamlessly).
    batch_active_rows_.clear();
    batch_group_ids_.clear();
    batch_active_states_.clear();
    batch_active_rows_.reserve(row_count);
    batch_group_ids_.reserve(row_count);
    batch_active_states_.reserve(row_count);

    for (size_t r = 0; r < row_count; ++r) {
      if (r + kPrefetchDist < row_count) {
        state_->group_ht.PrefetchGroup(batch_hashes_[r + kPrefetchDist]);
      }
      const uint64_t h = batch_hashes_[r];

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
        const uint64_t arena_growth = state_->state_arena.NextBlockGrowthBytes(
            state_->group_state_bytes, state_->group_state_align);
        const bool raw_frozen =
            state_->spilled && !state_->sink_partitions.empty();
        if (!raw_frozen && !state_->spill_dir.empty() &&
            state_->group_keys->RowCount() > 0 &&
            state_->tracker.ShouldSpill(state_->group_ht.NextGrowthBytes() +
                                        arena_growth + group_vec_growth)) {
          init_sink_partitions();
        }

        if (state_->spilled && !state_->sink_partitions.empty()) {
          ensure_local_spill();
          if (Status st = state_->spill_layout.SerializeVectorTuple(
                  local_spill_cols, r, &spill_buf_);
              !st.ok()) {
            return st;
          }
          const size_t part_idx = PartitionOfHash(h);
          if (Status st =
                  state_->sink_partitions[part_idx].AppendRecord(spill_buf_);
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

        if (!state_->spill_dir.empty() && state_->sink_partitions.empty() &&
            state_->tracker.ShouldSpill()) {
          init_sink_partitions();
        }
      }

      batch_active_rows_.push_back(static_cast<uint32_t>(r));
      batch_group_ids_.push_back(group_idx);
      batch_active_states_.push_back(state_->groups[group_idx].state_buf);
    }

    // Stage 3: Column-major batch aggregate updates across all resident rows.
    const size_t active_count = batch_active_rows_.size();
    if (active_count == 0) {
      return Status::Ok();
    }

    for (size_t j = 0; j < agg_count; ++j) {
      const AggregateExecSpec& spec = state_->agg_specs[j];
      if (!spec.is_distinct && spec.func->update_batch != nullptr) {
        if (agg_filter_ptrs[j] == nullptr) {
          if (Status st = spec.func->update_batch(
                  spec, agg_arg_ptrs[j], row_count, batch_active_rows_.data(),
                  active_count, batch_active_states_.data(),
                  /*single_state=*/nullptr, spec.state_offset);
              !st.ok()) {
            return st;
          }
        } else {
          batch_filtered_rows_.clear();
          batch_filtered_states_.clear();
          batch_filtered_rows_.reserve(active_count);
          batch_filtered_states_.reserve(active_count);
          for (size_t idx = 0; idx < active_count; ++idx) {
            const uint32_t r = batch_active_rows_[idx];
            if (RowPassesAggFilter(agg_filter_ptrs[j], r)) {
              batch_filtered_rows_.push_back(r);
              batch_filtered_states_.push_back(batch_active_states_[idx]);
            }
          }
          if (!batch_filtered_rows_.empty()) {
            if (Status st = spec.func->update_batch(
                    spec, agg_arg_ptrs[j], row_count,
                    batch_filtered_rows_.data(), batch_filtered_rows_.size(),
                    batch_filtered_states_.data(), /*single_state=*/nullptr,
                    spec.state_offset);
                !st.ok()) {
              return st;
            }
          }
        }
      } else {
        for (size_t idx = 0; idx < active_count; ++idx) {
          if (Status st = UpdateGroupAggregate(
                  state_.get(), j, batch_group_ids_[idx], agg_arg_ptrs[j],
                  agg_filter_ptrs[j], &agg_slots_[j].distinct_vecs,
                  batch_active_rows_[idx], &jsonb_scratch_, &spill_buf_);
              !st.ok()) {
            return st;
          }
        }
      }
    }

    // Re-check Partition-Freeze after Stage 3 in case `agg(DISTINCT ...)`
    // trackers grew RAM past `work_mem` during this chunk.
    if (state_->sink_partitions.empty() && !state_->spill_dir.empty() &&
        state_->group_keys->RowCount() > 0 && state_->tracker.ShouldSpill()) {
      init_sink_partitions();
    }

    return Status::Ok();
  };

  if (!state_->has_set_id_col) {
    if (Status st = consume_key_view(gb_vecs_); !st.ok()) {
      state_->Cleanup();
      return st;
    }
    return SinkResult::NEED_MORE_INPUT;
  }

  // Multi-set / explicit grouping-set single-pass loop: prepend `CONSTANT
  // INT4(set_id)` and mask inactive columns to `CONSTANT NULL` per set.
  std::vector<Vector> null_gb_vecs;
  null_gb_vecs.reserve(gb_vecs_.size());
  for (size_t i = 0; i < gb_vecs_.size(); ++i) {
    null_gb_vecs.emplace_back(Value::Null(group_layout.types()[1 + i]));
  }

  std::vector<Vector> set_key_vecs;
  set_key_vecs.reserve(state_->NumKeyCols());
  for (size_t set_id = 0; set_id < state_->grouping_sets.size(); ++set_id) {
    const auto& active = state_->grouping_sets[set_id];
    set_key_vecs.clear();
    set_key_vecs.emplace_back(Value::MakeInt4(static_cast<int32_t>(set_id)));
    for (size_t i = 0; i < gb_vecs_.size(); ++i) {
      const bool is_active =
          std::binary_search(active.begin(), active.end(), i);
      set_key_vecs.push_back(is_active ? gb_vecs_[i] : null_gb_vecs[i]);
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

  // Reconcile any hot-group partial aggregate flushes before finalizing active
  // groups so no group key is ever double-emitted across RAM and disk.
  if (state_->resident_flushed_to_partial) {
    std::string jsonb_scratch;
    std::string key_buf;
    std::string agg_buf;
    std::string rec_buf;
    if (!state_->has_set_id_col && state_->num_group_cols == 0) {
      if (!state_->groups.empty()) {
        if (Status st = SpillUngroupedGlobalToPartial(
                state_.get(), state_.get(), &agg_buf, &rec_buf);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        state_->DestroyActiveGroups();
      }
      if (!state_->partial_agg_partitions.empty()) {
        if (Status st = ReplayUngroupedPartialFile(
                state_.get(), &state_->partial_agg_partitions[0]);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        state_->partial_agg_partitions.clear();
      }
      state_->spilled = false;
      state_->resident_flushed_to_partial = false;
    } else if (!state_->groups.empty()) {
      if (Status st = SpillResidentGroupsToPartialPartitions(
              state_.get(), state_.get(), &jsonb_scratch, &key_buf, &agg_buf,
              &rec_buf);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      state_->DestroyActiveGroups();
    }
  }

  if (Status st = FinalizeActiveGroupsToResults(state_.get()); !st.ok()) {
    state_->Cleanup();
    return st;
  }

  // Flush all non-empty spilled partitions (pairing raw `sink_partitions[p]`
  // with parallel-combine `partial_agg_partitions[p]`) onto
  // `pending_partitions` so `HashAggSource` reconciles them one partition at a
  // time.
  if (state_->spilled || state_->resident_flushed_to_partial) {
    for (size_t p = 0; p < HashAggState::kNumPartitions; ++p) {
      const bool has_raw = (p < state_->sink_partitions.size() &&
                            state_->sink_partitions[p].RecordCount() > 0);
      const bool has_partial =
          (p < state_->partial_agg_partitions.size() &&
           state_->partial_agg_partitions[p].RecordCount() > 0);

      SequentialSpillFile raw_file;
      if (p < state_->sink_partitions.size()) {
        if (has_raw) {
          if (Status st = state_->sink_partitions[p].Flush(); !st.ok()) {
            state_->Cleanup();
            return st;
          }
          state_->tracker.RecordSpill(
              state_->sink_partitions[p].TotalDiskBytes(), 1,
              state_->sink_partitions[p].TotalUncompressedBytes());
          raw_file = std::move(state_->sink_partitions[p]);
        } else {
          state_->sink_partitions[p].Reset();
        }
      }

      SequentialSpillFile partial_file;
      if (p < state_->partial_agg_partitions.size()) {
        if (has_partial) {
          if (Status st = state_->partial_agg_partitions[p].Flush(); !st.ok()) {
            state_->Cleanup();
            return st;
          }
          state_->tracker.RecordSpill(
              state_->partial_agg_partitions[p].TotalDiskBytes(), 1,
              state_->partial_agg_partitions[p].TotalUncompressedBytes());
          partial_file = std::move(state_->partial_agg_partitions[p]);
        } else {
          state_->partial_agg_partitions[p].Reset();
        }
      }

      if (has_raw || has_partial) {
        state_->pending_partitions.push_back(HashAggState::PendingPartition{
            std::move(raw_file), std::move(partial_file), /*depth=*/0});
      }
    }
    state_->sink_partitions.clear();
    state_->partial_agg_partitions.clear();
  }

  state_->ReportTelemetry();
  state_->finalized = true;
  return Status::Ok();
}

bool HashAggSink::HasDistinctAgg() const noexcept {
  for (const auto& agg : aggregates_) {
    if (agg != nullptr && agg->is_distinct) {
      return true;
    }
  }
  if (state_ != nullptr) {
    for (const AggregateExecSpec& spec : state_->agg_specs) {
      if (spec.is_distinct) {
        return true;
      }
    }
  }
  return false;
}

std::unique_ptr<PhysicalSink> HashAggSink::CreateWorkerSink() const {
  auto local_state =
      std::make_shared<HashAggState>(exec_ctx_, /*tel=*/nullptr,
                                     /*node=*/nullptr);
  if (state_ != nullptr) {
    local_state->output_types = state_->output_types;
    local_state->tracker.AttachStageGroup(state_->tracker.EnsureStageGroup());
  }

  std::vector<std::unique_ptr<BoundExpr>> gb_clone;
  gb_clone.reserve(group_by_.size());
  for (const auto& e : group_by_) {
    gb_clone.push_back(e ? e->Clone() : nullptr);
  }

  std::vector<std::unique_ptr<BoundAggExpr>> agg_clone;
  agg_clone.reserve(aggregates_.size());
  for (const auto& a : aggregates_) {
    agg_clone.push_back(a ? a->CloneAgg() : nullptr);
  }

  return std::make_unique<HashAggSink>(
      std::move(local_state), std::move(gb_clone), std::move(agg_clone),
      exec_ctx_, grouping_sets_orig_, grouping_func_args_orig_);
}

Status HashAggSink::CombineWorkerSinks(
    std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks) {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashAggSink::CombineWorkerSinks called with null state");
  }
  if (!layout_status_.ok()) {
    return layout_status_;
  }
  if (worker_sinks == nullptr || worker_sinks->empty()) {
    return Status::Ok();
  }

  std::vector<HashAggState*> locals;
  locals.reserve(worker_sinks->size());
  bool any_spilled = state_->spilled || state_->resident_flushed_to_partial;

  for (auto& ws : *worker_sinks) {
    auto* hs = dynamic_cast<HashAggSink*>(ws.get());
    if (hs == nullptr || hs->state_ == nullptr) {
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
        local->tracker.peak_bytes() > 0) {
      state_->telemetry->RecordMemoryStats(state_->plan_node,
                                           local->tracker.peak_bytes(), 0, 0);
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
        if (!local->partial_agg_partitions.empty()) {
          EnsureGlobalPartialAggFile(state_.get());
          if (Status st = CopySpillFileRecords(
                  &local->partial_agg_partitions[0],
                  &state_->partial_agg_partitions[0], state_->exec_ctx);
              !st.ok()) {
            local->Cleanup();
            state_->Cleanup();
            return st;
          }
        }
        if (!local->groups.empty()) {
          if (Status st = SpillUngroupedGlobalToPartial(
                  local, state_.get(), &agg_buf, &rec_buf);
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

  // Case 2a: At least one worker spilled raw tuples into `sink_partitions[0..15]`
  // or flushed partial states into `partial_agg_partitions[0..15]`.
  // To preserve strict disjointness, spill EVERY worker's resident groups into
  // `partial_agg_partitions[0..15]` and concatenate all partial and raw spill
  // partitions, leaving `state_->groups` empty so `HashAggSource::LoadNextPartition`
  // reconciles each partition once.
  if (any_spilled) {
    state_->spilled = true;
    state_->resident_flushed_to_partial = true;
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
      if (!local->partial_agg_partitions.empty()) {
        EnsurePartialAggPartitions(state_.get());
        for (size_t p = 0; p < local->partial_agg_partitions.size(); ++p) {
          if (Status st = CopySpillFileRecords(
                  &local->partial_agg_partitions[p],
                  &state_->partial_agg_partitions[p], state_->exec_ctx);
              !st.ok()) {
            local->Cleanup();
            state_->Cleanup();
            return st;
          }
        }
      }
      if (Status st = SpillResidentGroupsToPartialPartitions(
              local, state_.get(), &jsonb_scratch, &key_buf, &agg_buf,
              &rec_buf);
          !st.ok()) {
        local->Cleanup();
        state_->Cleanup();
        return st;
      }
      if (!local->sink_partitions.empty()) {
        EnsureSinkPartitions(state_.get());
        for (size_t p = 0; p < local->sink_partitions.size(); ++p) {
          if (Status st = CopySpillFileRecords(
                  &local->sink_partitions[p], &state_->sink_partitions[p],
                  state_->exec_ctx);
              !st.ok()) {
            local->Cleanup();
            state_->Cleanup();
            return st;
          }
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
  //
  // Mixed `dynamic_bytes` Spill Visibility Invariant:
  //   Aggregates with `combine_batch == nullptr || dynamic_bytes != nullptr`
  //   merge immediately inside the `gid` loop (before post-insert
  //   `ShouldSpill()`) so variable-sized heap growth (`STRING_AGG`,
  //   `ARRAY_AGG`) is visible to the spill guard immediately. Fixed-size
  //   aggregates with `combine_batch != nullptr && dynamic_bytes == nullptr`
  //   accumulate pointer-stable `(src_state_buf, dst_state_buf)` pairs and run
  //   column-major via `combine_batch` right after the `gid` loop — strictly
  //   BEFORE `local->Cleanup()` frees `local->state_arena`.
  bool has_batch_combine = false;
  bool has_immediate_combine = false;
  for (const AggregateExecSpec& spec : state_->agg_specs) {
    if (spec.func != nullptr && spec.func->combine_batch != nullptr &&
        spec.func->dynamic_bytes == nullptr) {
      has_batch_combine = true;
    } else {
      has_immediate_combine = true;
    }
  }

  auto merge_immediate_aggs = [&](const HashAggGroupState& src,
                                  HashAggGroupState* dst) -> Status {
    for (size_t j = 0; j < state_->agg_specs.size(); ++j) {
      const AggregateExecSpec& spec = state_->agg_specs[j];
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
        state_->AdjustTrackedAggDynamicBytes(before, after);
      }
      if (!st.ok()) {
        return st;
      }
    }
    return Status::Ok();
  };

  std::vector<const uint8_t*> batch_src_states;
  std::vector<uint8_t*> batch_dst_states;

  const uint64_t seed0 = HashSeedForDepth(0);
  for (HashAggState* local : locals) {
    batch_src_states.clear();
    batch_dst_states.clear();
    if (has_batch_combine) {
      batch_src_states.reserve(local->groups.size());
      batch_dst_states.reserve(local->groups.size());
    }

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

      const uint64_t* found =
          state_->group_ht.Find(h, [&](uint64_t existing_gid) {
            return state_->group_layout.EqualCompactRows(
                state_->group_keys->RowPtr(existing_gid), key_ptr);
          });

      if (found != nullptr) {
        const size_t dst_idx = static_cast<size_t>(*found);
        if (has_immediate_combine) {
          if (Status st = merge_immediate_aggs(local->groups[gid],
                                               &state_->groups[dst_idx]);
              !st.ok()) {
            local->Cleanup();
            state_->Cleanup();
            return st;
          }
        }
        if (has_batch_combine) {
          batch_src_states.push_back(local->groups[gid].state_buf);
          batch_dst_states.push_back(state_->groups[dst_idx].state_buf);
        }
        continue;
      }

      const uint64_t group_vec_growth =
          (state_->groups.size() == state_->groups.capacity())
              ? std::max<uint64_t>(state_->groups.capacity(), 1) *
                    sizeof(HashAggGroupState)
              : 0;
      const uint64_t arena_growth = state_->state_arena.NextBlockGrowthBytes(
          state_->group_state_bytes, state_->group_state_align);
      if (!state_->spilled && !state_->spill_dir.empty() &&
          state_->group_keys->RowCount() > 0 &&
          state_->tracker.ShouldSpill(state_->group_ht.NextGrowthBytes() +
                                      arena_growth + group_vec_growth)) {
        EnsurePartialAggPartitions(state_.get());
        state_->spilled = true;
      }

      if (state_->spilled) {
        if (Status st = SerializePartialGroupRecord(
                *local, key_ptr, local->groups[gid], &key_buf, &agg_buf,
                &rec_buf);
            !st.ok()) {
          local->Cleanup();
          state_->Cleanup();
          return st;
        }
        const size_t p = PartitionOfHash(h);
        if (Status st = state_->partial_agg_partitions[p].AppendRecord(rec_buf);
            !st.ok()) {
          local->Cleanup();
          state_->Cleanup();
          return st;
        }
        continue;
      }

      const uint64_t new_gid = state_->group_keys->AppendCompactRow(key_ptr);
      const size_t dst_idx = static_cast<size_t>(new_gid);
      state_->groups.emplace_back();
      state_->SyncGroupVecTrackedBytes();
      if (Status st =
              InitGroupAggBuffer(state_.get(), &state_->groups[dst_idx]);
          !st.ok()) {
        local->Cleanup();
        state_->Cleanup();
        return st;
      }
      if (has_immediate_combine) {
        if (Status st = merge_immediate_aggs(local->groups[gid],
                                             &state_->groups[dst_idx]);
            !st.ok()) {
          local->Cleanup();
          state_->Cleanup();
          return st;
        }
      }
      if (has_batch_combine) {
        batch_src_states.push_back(local->groups[gid].state_buf);
        batch_dst_states.push_back(state_->groups[dst_idx].state_buf);
      }
      (void)state_->group_ht.InsertUnique(h, new_gid);

      if (!state_->spill_dir.empty() && state_->tracker.ShouldSpill()) {
        EnsurePartialAggPartitions(state_.get());
        state_->spilled = true;
      }
    }

    if (has_batch_combine && !batch_src_states.empty()) {
      for (size_t j = 0; j < state_->agg_specs.size(); ++j) {
        const AggregateExecSpec& spec = state_->agg_specs[j];
        if (spec.func == nullptr || spec.func->combine_batch == nullptr ||
            spec.func->dynamic_bytes != nullptr) {
          continue;
        }
        if (Status st = spec.func->combine_batch(
                spec, batch_src_states.data(), batch_dst_states.data(),
                batch_src_states.size(), spec.state_offset);
            !st.ok()) {
          local->Cleanup();
          state_->Cleanup();
          return st;
        }
      }
    }

    local->Cleanup();
  }

  return Status::Ok();
}

Result<bool> HashAggSink::CombineAndFinalizeParallel(
    std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks,
    uint32_t effective_workers) {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashAggSink::CombineAndFinalizeParallel called with null state");
  }
  if (!layout_status_.ok()) {
    return layout_status_;
  }
  if (state_->finalized) {
    return true;
  }
  if (worker_sinks == nullptr || worker_sinks->empty()) {
    return false;
  }

  // Guardrails G1/G2: bypass radix partitioning completely when sequential,
  // nested inside a pool worker, ungrouped global aggregate (O(W) 1-row merge),
  // or below the minimum parallel-finalize group threshold.
  constexpr size_t kMinParallelFinalizeGroups = 2048;
  if (effective_workers <= 1 || exec_ctx_ == nullptr ||
      exec_ctx_->services.parallel_executor == nullptr ||
      ParallelExecutor::InParallelWorker() || state_->NumKeyCols() == 0) {
    return false;
  }

  std::vector<HashAggState*> locals;
  locals.reserve(worker_sinks->size());
  bool any_spilled = state_->spilled || state_->resident_flushed_to_partial;
  size_t total_local_groups = state_->groups.size();
  uint64_t extra_input_rows = 0;

  for (auto& ws : *worker_sinks) {
    auto* hs = dynamic_cast<HashAggSink*>(ws.get());
    if (hs == nullptr || hs->state_ == nullptr) {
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

  if (state_->output_types.size() !=
      state_->num_group_cols + state_->agg_specs.size() +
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
        local->tracker.peak_bytes() > 0) {
      state_->telemetry->RecordMemoryStats(state_->plan_node,
                                           local->tracker.peak_bytes(), 0, 0);
    }
  }

  // Build unified list of input states (`state_` if non-empty + all `locals`).
  std::vector<HashAggState*> inputs;
  inputs.reserve(locals.size() + 1);
  if (!state_->groups.empty() || !state_->partial_agg_partitions.empty() ||
      !state_->sink_partitions.empty()) {
    inputs.push_back(state_.get());
  }
  for (HashAggState* local : locals) {
    inputs.push_back(local);
  }

  const uint32_t pool_workers = std::min<uint32_t>(
      effective_workers, exec_ctx_->services.parallel_executor->max_concurrency());

  // ---------------------------------------------------------------------------
  // Path A: Spilled Parallel Radix Combine & Finalize
  // ---------------------------------------------------------------------------
  if (any_spilled) {
    // Phase 1: Spill every input state's resident groups into its OWN
    // `partial_agg_partitions[0..15]` concurrently across workers.
    const uint32_t spill_w = static_cast<uint32_t>(
        std::min<size_t>(pool_workers, inputs.size()));
    std::atomic<size_t> next_in{0};

    Status p1_st = exec_ctx_->services.parallel_executor->RunParallel(
        spill_w, exec_ctx_, [&](uint32_t /*wid*/) -> Status {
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
            if (src->groups.empty()) {
              continue;
            }
            if (Status st = SpillResidentGroupsToPartialPartitions(
                    src, src, &jsonb_scratch, &key_buf, &agg_buf, &rec_buf);
                !st.ok()) {
              return st;
            }
            src->DestroyActiveGroups();
          }
          return Status::Ok();
        });

    if (!p1_st.ok()) {
      cleanup_all();
      return p1_st;
    }

    // Phase 2: Pre-allocate coordinator destination partition slots, then merge
    // worker partition files for `p in [0..15]` concurrently across workers.
    EnsurePartialAggPartitions(state_.get());
    EnsureSinkPartitions(state_.get());

    const uint32_t merge_w = static_cast<uint32_t>(
        std::min<size_t>(pool_workers, HashAggState::kNumPartitions));
    std::atomic<size_t> next_part{0};

    Status p2_st = exec_ctx_->services.parallel_executor->RunParallel(
        merge_w, exec_ctx_, [&](uint32_t /*wid*/) -> Status {
          while (true) {
            const size_t p = next_part.fetch_add(1, std::memory_order_relaxed);
            if (p >= HashAggState::kNumPartitions) {
              break;
            }
            for (HashAggState* local : locals) {
              if (p < local->partial_agg_partitions.size() &&
                  local->partial_agg_partitions[p].RecordCount() > 0) {
                if (Status st = CopySpillFileRecords(
                        &local->partial_agg_partitions[p],
                        &state_->partial_agg_partitions[p], state_->exec_ctx);
                    !st.ok()) {
                  return st;
                }
              }
              if (p < local->sink_partitions.size() &&
                  local->sink_partitions[p].RecordCount() > 0) {
                if (Status st = CopySpillFileRecords(
                        &local->sink_partitions[p], &state_->sink_partitions[p],
                        state_->exec_ctx);
                    !st.ok()) {
                  return st;
                }
              }
            }
          }
          return Status::Ok();
        });

    for (HashAggState* local : locals) {
      local->Cleanup();
    }

    if (!p2_st.ok()) {
      state_->Cleanup();
      return p2_st;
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

  const uint32_t hash_w = static_cast<uint32_t>(
      std::min<size_t>(pool_workers, num_inputs));
  std::atomic<size_t> next_hash_in{0};

  Status hash_st = exec_ctx_->services.parallel_executor->RunParallel(
      hash_w, exec_ctx_, [&](uint32_t /*wid*/) -> Status {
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

          auto& buckets = part_refs[idx];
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
        return Status::Ok();
      });

  if (!hash_st.ok()) {
    cleanup_all();
    return hash_st;
  }

  // Pre-classify batch vs immediate aggregate combine callbacks once.
  bool has_batch_combine = false;
  bool has_immediate_combine = false;
  for (const AggregateExecSpec& spec : state_->agg_specs) {
    if (spec.func != nullptr && spec.func->combine_batch != nullptr &&
        spec.func->dynamic_bytes == nullptr) {
      has_batch_combine = true;
    } else {
      has_immediate_combine = true;
    }
  }

  // Phase 2: Dynamically claim radix partitions `p in [0..15]` across workers,
  // merging into isolated partition-local `HashAggState`s with scaled
  // `work_mem / part_w` and finalizing each partition directly into its own
  // `TupleDataCollection` (or spilling overflow to depth-1 `PendingPartition`s).
  const uint32_t part_w = static_cast<uint32_t>(
      std::min<size_t>(pool_workers, HashAggState::kNumPartitions));
  const uint64_t parent_wm = (state_->exec_ctx != nullptr)
                                 ? state_->exec_ctx->config.work_mem_bytes
                                 : kDefaultWorkMemBytes;
  const bool has_global_arbitration =
      state_->exec_ctx != nullptr &&
      state_->exec_ctx->services.memory_manager != nullptr &&
      state_->exec_ctx->services.memory_manager->MaxQueryMemoryBytes() > 0;
  // When global `MemoryManager` arbitration is active, pass `parent_wm`
  // directly so `MemoryManager` divides `pool / N` once instead of double-
  // dividing `(parent_wm / part_w) / N`.
  const uint64_t part_work_mem =
      (parent_wm == 0)
          ? 0
          : (has_global_arbitration
                 ? parent_wm
                 : std::max<uint64_t>(kMinWorkMemBytes, parent_wm / part_w));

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

  Status part_st = exec_ctx_->services.parallel_executor->RunParallel(
      part_w, exec_ctx_, [&](uint32_t /*wid*/) -> Status {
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
          for (size_t i = 0; i < num_inputs; ++i) {
            total_refs += part_refs[i][p].size();
          }
          if (total_refs == 0) {
            continue;
          }

          // Construct partition-local `HashAggState` with `telemetry = nullptr`
          // so coordinator folds peak RAM & spill deltas once without races.
          // Attach to the parent stage group so 16 radix partitions count as 1
          // global arbitration slot rather than 16.
          auto ps = std::make_unique<HashAggState>(
              state_->exec_ctx, /*tel=*/nullptr, /*node=*/nullptr,
              part_work_mem);
          ps->tracker.AttachStageGroup(stage_group);
          ps->spill_dir = state_->spill_dir;
          ps->output_types = state_->output_types;
          ps->num_group_cols = state_->num_group_cols;
          ps->num_grouping_funcs = state_->num_grouping_funcs;
          ps->has_set_id_col = state_->has_set_id_col;
          ps->grouping_sets = state_->grouping_sets;
          ps->grouping_bitmasks = state_->grouping_bitmasks;
          ps->agg_specs = state_->agg_specs;
          ps->group_state_bytes = state_->group_state_bytes;
          ps->group_state_align = state_->group_state_align;
          ps->group_layout = state_->group_layout;
          ps->spill_layout = state_->spill_layout;
          ps->arg_col_offsets = state_->arg_col_offsets;
          ps->filter_col_offsets = state_->filter_col_offsets;
          ps->group_keys = std::make_unique<TupleDataCollection>(
              ps->group_layout, &ps->tracker);
          ps->active_results = std::make_unique<TupleDataCollection>(
              RowLayout(ps->output_types), &ps->tracker);

          auto merge_immediate = [&](const HashAggGroupState& src_grp,
                                     HashAggGroupState* dst_grp) -> Status {
            for (size_t j = 0; j < ps->agg_specs.size(); ++j) {
              const AggregateExecSpec& spec = ps->agg_specs[j];
              if (spec.func != nullptr && spec.func->combine_batch != nullptr &&
                  spec.func->dynamic_bytes == nullptr) {
                continue;
              }
              if (spec.func == nullptr || spec.func->combine == nullptr) {
                return Status::Error(
                    SqlState::INTERNAL_ERROR,
                    "HashAgg: aggregate function missing combine callback");
              }
              uint8_t* dst_slot = dst_grp->state_buf + spec.state_offset;
              const uint64_t before =
                  (spec.func->dynamic_bytes != nullptr)
                      ? spec.func->dynamic_bytes(spec, dst_slot)
                      : 0;
              Status st = spec.func->combine(
                  spec, src_grp.state_buf + spec.state_offset, dst_slot);
              if (spec.func->dynamic_bytes != nullptr) {
                const uint64_t after = spec.func->dynamic_bytes(spec, dst_slot);
                ps->AdjustTrackedAggDynamicBytes(before, after);
              }
              if (!st.ok()) {
                return st;
              }
            }
            return Status::Ok();
          };

          const uint64_t seed1 = HashSeedForDepth(1);
          batch_src_states.clear();
          batch_dst_states.clear();
          if (has_batch_combine) {
            batch_src_states.reserve(total_refs);
            batch_dst_states.reserve(total_refs);
          }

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
                if (has_immediate_combine) {
                  if (Status st = merge_immediate(src->groups[ref.gid],
                                                  &ps->groups[dst_idx]);
                      !st.ok()) {
                    ps->Cleanup();
                    return st;
                  }
                }
                if (has_batch_combine) {
                  batch_src_states.push_back(src->groups[ref.gid].state_buf);
                  batch_dst_states.push_back(ps->groups[dst_idx].state_buf);
                }
                continue;
              }

              const uint64_t group_vec_growth =
                  (ps->groups.size() == ps->groups.capacity())
                      ? std::max<uint64_t>(ps->groups.capacity(), 1) *
                            sizeof(HashAggGroupState)
                      : 0;
              const uint64_t arena_growth = ps->state_arena.NextBlockGrowthBytes(
                  ps->group_state_bytes, ps->group_state_align);
              if (!ps->spilled && !ps->spill_dir.empty() &&
                  ps->group_keys->RowCount() > 0 &&
                  ps->tracker.ShouldSpill(ps->group_ht.NextGrowthBytes() +
                                          arena_growth + group_vec_growth)) {
                EnsurePartialAggPartitions(ps.get());
                ps->spilled = true;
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
                if (Status st = ps->partial_agg_partitions[PartitionOfHash(h1)]
                                    .AppendRecord(rec_buf);
                    !st.ok()) {
                  ps->Cleanup();
                  return st;
                }
                continue;
              }

              const uint64_t new_gid = ps->group_keys->AppendCompactRow(key_ptr);
              const size_t dst_idx = static_cast<size_t>(new_gid);
              ps->groups.emplace_back();
              ps->SyncGroupVecTrackedBytes();
              if (Status st =
                      InitGroupAggBuffer(ps.get(), &ps->groups[dst_idx]);
                  !st.ok()) {
                ps->Cleanup();
                return st;
              }
              if (has_immediate_combine) {
                if (Status st = merge_immediate(src->groups[ref.gid],
                                                &ps->groups[dst_idx]);
                    !st.ok()) {
                  ps->Cleanup();
                  return st;
                }
              }
              if (has_batch_combine) {
                batch_src_states.push_back(src->groups[ref.gid].state_buf);
                batch_dst_states.push_back(ps->groups[dst_idx].state_buf);
              }
              (void)ps->group_ht.InsertUnique(ref.hash, new_gid);

              if (!ps->spill_dir.empty() && ps->tracker.ShouldSpill()) {
                EnsurePartialAggPartitions(ps.get());
                ps->spilled = true;
              }
            }
          }

          if (has_batch_combine && !batch_src_states.empty()) {
            for (size_t j = 0; j < ps->agg_specs.size(); ++j) {
              const AggregateExecSpec& spec = ps->agg_specs[j];
              if (spec.func == nullptr || spec.func->combine_batch == nullptr ||
                  spec.func->dynamic_bytes != nullptr) {
                continue;
              }
              if (Status st = spec.func->combine_batch(
                      spec, batch_src_states.data(), batch_dst_states.data(),
                      batch_src_states.size(), spec.state_offset);
                  !st.ok()) {
                ps->Cleanup();
                return st;
              }
            }
          }

          // Finalize partition `p`'s resident groups directly into
          // `ps->active_results` and release `group_ht`/`state_arena`/`groups`.
          if (Status st = FinalizeActiveGroupsToResults(ps.get()); !st.ok()) {
            ps->Cleanup();
            return st;
          }

          // Flush any depth-1 overflow partial partitions for `HashAggSource`.
          if (ps->spilled) {
            for (size_t sp = 0; sp < ps->partial_agg_partitions.size(); ++sp) {
              SequentialSpillFile& pf = ps->partial_agg_partitions[sp];
              if (pf.RecordCount() == 0) {
                pf.Reset();
                continue;
              }
              if (Status st = pf.Flush(); !st.ok()) {
                ps->Cleanup();
                return st;
              }
              part_spill_bytes[p] += pf.TotalDiskBytes();
              part_spill_uncomp[p] += pf.TotalUncompressedBytes();
              ++part_spill_runs[p];
              part_pending[p].push_back(HashAggState::PendingPartition{
                  SequentialSpillFile{}, std::move(pf), /*depth=*/1});
            }
            ps->partial_agg_partitions.clear();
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
        pp.file.Reset();
        pp.partial_agg_file.Reset();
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
          part_states[p]->tracker.peak_bytes() > 0) {
        state_->telemetry->RecordMemoryStats(
            state_->plan_node, part_states[p]->tracker.peak_bytes(), 0, 0);
      }
      if (part_states[p]->active_results != nullptr &&
          part_states[p]->active_results->RowCount() > 0) {
        part_states[p]->active_results->RebindTracker(&state_->tracker);
        state_->partitioned_results.push_back(
            std::move(part_states[p]->active_results));
      }
      part_states[p]->Cleanup();
    }
    if (!part_pending[p].empty()) {
      state_->spilled = true;
      state_->tracker.RecordSpill(part_spill_bytes[p], part_spill_runs[p],
                                  part_spill_uncomp[p]);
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

// =============================================================================
// HashAggSource
// =============================================================================

namespace {

// Aggregates one spilled `PendingPartition` (replaying both `partial_agg_file`
// and raw `file`) into `state->active_results`, pushing any recursive
// Partition-Freeze skew children onto `*out_children` and unlinking consumed
// parent files immediately.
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
  std::vector<const Vector*> agg_filter_ptrs(agg_count, nullptr);
  for (size_t j = 0; j < agg_count; ++j) {
    const size_t base_col = state->arg_col_offsets[j];
    const size_t arity = state->agg_specs[j].arg_types.size();
    agg_arg_ptrs[j].reserve(arity);
    for (size_t a = 0; a < arity; ++a) {
      agg_arg_ptrs[j].push_back(&batch.data(base_col + a));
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
  std::vector<SequentialSpillFile> child_partitions;
  std::vector<SequentialSpillFile> child_partial_partitions;

  auto freeze_partition = [&]() {
    child_partitions.clear();
    child_partitions.reserve(HashAggState::kNumPartitions);
    child_partial_partitions.clear();
    child_partial_partitions.reserve(HashAggState::kNumPartitions);
    const SpillCompressionCodec compress = SpillCompressionForExec(state->exec_ctx);
    for (size_t p = 0; p < HashAggState::kNumPartitions; ++p) {
      child_partitions.emplace_back(
          state->spill_dir, fmt::format("hashagg_d{}_p{}", part.depth + 1, p),
          compress);
      child_partial_partitions.emplace_back(
          state->spill_dir,
          fmt::format("hashagg_pagg_d{}_p{}", part.depth + 1, p), compress);
    }
    part_frozen = true;
  };

  // Phase A: Replay spilled partial aggregate states (`part.partial_agg_file`)
  // from parallel worker combines into `state->group_ht` / `state->groups`.
  if (part.partial_agg_file.RecordCount() > 0) {
    struct AlignedScratchBuf {
      uint8_t* ptr = nullptr;
      size_t align = alignof(std::max_align_t);
      ~AlignedScratchBuf() noexcept {
        if (ptr != nullptr) {
          ::operator delete(ptr, std::align_val_t{align});
        }
      }
    } tmp_agg_buf;

    if (state->group_state_bytes > 0) {
      tmp_agg_buf.align = state->group_state_align;
      tmp_agg_buf.ptr = static_cast<uint8_t*>(::operator new(
          state->group_state_bytes, std::align_val_t{state->group_state_align}));
    }

    RowLayout::RowBuffer key_buf;
    {
      SequentialSpillFile::Reader p_reader = part.partial_agg_file.NewReader();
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
          const uint64_t group_vec_growth =
              (state->groups.size() == state->groups.capacity())
                  ? std::max<uint64_t>(state->groups.capacity(), 1) *
                        sizeof(HashAggGroupState)
                  : 0;
          const uint64_t arena_growth = state->state_arena.NextBlockGrowthBytes(
              state->group_state_bytes, state->group_state_align);
          if (!part_frozen && state->group_keys->RowCount() > 0 &&
              part.depth < HashAggState::kMaxPartitionDepth &&
              state->tracker.ShouldSpill(state->group_ht.NextGrowthBytes() +
                                         arena_growth + group_vec_growth)) {
            freeze_partition();
          }

          if (part_frozen) {
            const size_t c_idx = PartitionOfHash(h);
            if (Status st = child_partial_partitions[c_idx].AppendRecord(rec);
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

        HashAggGroupState& dst_grp = state->groups[group_idx];
        for (size_t j = 0; j < agg_count; ++j) {
          const AggregateExecSpec& spec = state->agg_specs[j];
          std::string_view agg_bytes;
          if (Status st = ReadLenPrefixedBytes(rec, &off, &agg_bytes);
              !st.ok()) {
            return st;
          }
          if (spec.func == nullptr || spec.func->init == nullptr ||
              spec.func->deserialize == nullptr ||
              spec.func->combine == nullptr) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "HashAgg: aggregate missing init/deserialize/combine");
          }

          uint8_t* tmp_slot = tmp_agg_buf.ptr + spec.state_offset;
          spec.func->init(spec, tmp_slot);
          struct SlotDestroyGuard {
            const AggregateExecSpec* spec_ptr;
            uint8_t* slot;
            ~SlotDestroyGuard() noexcept {
              if (spec_ptr->func->destroy != nullptr) {
                spec_ptr->func->destroy(*spec_ptr, slot);
              }
            }
          } destroy_guard{&spec, tmp_slot};

          if (Status st = spec.func->deserialize(spec, agg_bytes, tmp_slot);
              !st.ok()) {
            return st;
          }
          uint8_t* dst_slot = dst_grp.state_buf + spec.state_offset;
          const uint64_t before = (spec.func->dynamic_bytes != nullptr)
                                      ? spec.func->dynamic_bytes(spec, dst_slot)
                                      : 0;
          Status cst = spec.func->combine(spec, tmp_slot, dst_slot);
          if (spec.func->dynamic_bytes != nullptr) {
            const uint64_t after = spec.func->dynamic_bytes(spec, dst_slot);
            state->AdjustTrackedAggDynamicBytes(before, after);
          }
          if (!cst.ok()) {
            return cst;
          }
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

    part.partial_agg_file.Reset();
  }

  // Phase B: Replay spilled raw tuples (`part.file`) into the SAME
  // `state->group_ht` / `state->groups`.
  if (part.file.RecordCount() > 0) {
    SequentialSpillFile::Reader reader = part.file.NewReader();
    if (!reader.status().ok()) {
      return reader.status();
    }

    const bool has_dynamic_agg = HasDynamicBytesAgg(state->agg_specs);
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
        if (!state->agg_specs[j].is_distinct) {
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

      if (has_dynamic_agg) {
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
            const uint64_t group_vec_growth =
                (state->groups.size() == state->groups.capacity())
                    ? std::max<uint64_t>(state->groups.capacity(), 1) *
                          sizeof(HashAggGroupState)
                    : 0;
            const uint64_t arena_growth =
                state->state_arena.NextBlockGrowthBytes(
                    state->group_state_bytes, state->group_state_align);
            if (!part_frozen && state->group_keys->RowCount() > 0 &&
                part.depth < HashAggState::kMaxPartitionDepth &&
                state->tracker.ShouldSpill(state->group_ht.NextGrowthBytes() +
                                           arena_growth + group_vec_growth)) {
              freeze_partition();
            }

            if (part_frozen) {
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
                    state, j, group_idx, agg_arg_ptrs[j], agg_filter_ptrs[j],
                    &agg_distinct_vecs[j], r, &jsonb_scratch, &spill_buf);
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
          const uint64_t group_vec_growth =
              (state->groups.size() == state->groups.capacity())
                  ? std::max<uint64_t>(state->groups.capacity(), 1) *
                        sizeof(HashAggGroupState)
                  : 0;
          const uint64_t arena_growth = state->state_arena.NextBlockGrowthBytes(
              state->group_state_bytes, state->group_state_align);
          if (!part_frozen && state->group_keys->RowCount() > 0 &&
              part.depth < HashAggState::kMaxPartitionDepth &&
              state->tracker.ShouldSpill(state->group_ht.NextGrowthBytes() +
                                         arena_growth + group_vec_growth)) {
            freeze_partition();
          }

          if (part_frozen) {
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
          if (!spec.is_distinct && spec.func->update_batch != nullptr) {
            if (agg_filter_ptrs[j] == nullptr) {
              if (Status st = spec.func->update_batch(
                      spec, agg_arg_ptrs[j], batch_rows,
                      batch_active_rows.data(), active_count,
                      batch_active_states.data(), /*single_state=*/nullptr,
                      spec.state_offset);
                  !st.ok()) {
                return st;
              }
            } else {
              batch_filtered_rows.clear();
              batch_filtered_states.clear();
              batch_filtered_rows.reserve(active_count);
              batch_filtered_states.reserve(active_count);
              for (size_t idx = 0; idx < active_count; ++idx) {
                const uint32_t r = batch_active_rows[idx];
                if (RowPassesAggFilter(agg_filter_ptrs[j], r)) {
                  batch_filtered_rows.push_back(r);
                  batch_filtered_states.push_back(batch_active_states[idx]);
                }
              }
              if (!batch_filtered_rows.empty()) {
                if (Status st = spec.func->update_batch(
                        spec, agg_arg_ptrs[j], batch_rows,
                        batch_filtered_rows.data(), batch_filtered_rows.size(),
                        batch_filtered_states.data(), /*single_state=*/nullptr,
                        spec.state_offset);
                    !st.ok()) {
                  return st;
                }
              }
            }
          } else {
            for (size_t idx = 0; idx < active_count; ++idx) {
              if (Status st = UpdateGroupAggregate(
                      state, j, batch_group_ids[idx], agg_arg_ptrs[j],
                      agg_filter_ptrs[j], &agg_distinct_vecs[j],
                      batch_active_rows[idx], &jsonb_scratch, &spill_buf);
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

  // Readers are closed; unlink consumed parent partition files immediately.
  part.file.Reset();
  part.partial_agg_file.Reset();

  if (part_frozen) {
    for (size_t c = 0; c < HashAggState::kNumPartitions; ++c) {
      const bool has_raw = (child_partitions[c].RecordCount() > 0);
      const bool has_partial = (child_partial_partitions[c].RecordCount() > 0);

      SequentialSpillFile raw_child;
      if (has_raw) {
        if (Status st = child_partitions[c].Flush(); !st.ok()) {
          return st;
        }
        state->tracker.RecordSpill(child_partitions[c].TotalDiskBytes(), 1,
                                   child_partitions[c].TotalUncompressedBytes());
        raw_child = std::move(child_partitions[c]);
      } else {
        child_partitions[c].Reset();
      }

      SequentialSpillFile partial_child;
      if (has_partial) {
        if (Status st = child_partial_partitions[c].Flush(); !st.ok()) {
          return st;
        }
        state->tracker.RecordSpill(
            child_partial_partitions[c].TotalDiskBytes(), 1,
            child_partial_partitions[c].TotalUncompressedBytes());
        partial_child = std::move(child_partial_partitions[c]);
      } else {
        child_partial_partitions[c].Reset();
      }

      if (has_raw || has_partial) {
        out_children->push_back(HashAggState::PendingPartition{
            std::move(raw_child), std::move(partial_child), part.depth + 1});
      }
    }
  }

  if (Status st = FinalizeActiveGroupsToResults(state); !st.ok()) {
    return st;
  }
  state->ReportTelemetry();
  return Status::Ok();
}

}  // namespace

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

    if (Status st = LoadSingleHashAggPartition(
            state_.get(), std::move(part), &state_->pending_partitions);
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

  // 1. Drain resident `active_results` (sequential or spilled-partition load),
  //    then zero-copy `partitioned_results` (Phase 5.4b parallel Radix finalize),
  //    and finally any spilled `pending_partitions`.
  while (true) {
    const uint64_t active_count =
        (state_->active_results != nullptr) ? state_->active_results->RowCount()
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

    // Advance across `partitioned_results` populated by Radix parallel finalize.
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

namespace {

struct HashAggGlobalState final : public GlobalSourceState {
  ~HashAggGlobalState() noexcept override { Close(); }

  void Close() noexcept override {
    std::lock_guard<std::mutex> lk(part_mu);
    for (auto& part : pending_partitions) {
      part.file.Reset();
      part.partial_agg_file.Reset();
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
      worker_state_->spill_dir = parent.spill_dir;
      worker_state_->output_types = parent.output_types;
      worker_state_->num_group_cols = parent.num_group_cols;
      worker_state_->num_grouping_funcs = parent.num_grouping_funcs;
      worker_state_->has_set_id_col = parent.has_set_id_col;
      worker_state_->grouping_sets = parent.grouping_sets;
      worker_state_->grouping_bitmasks = parent.grouping_bitmasks;
      worker_state_->agg_specs = parent.agg_specs;
      worker_state_->group_state_bytes = parent.group_state_bytes;
      worker_state_->group_state_align = parent.group_state_align;
      worker_state_->group_layout = parent.group_layout;
      worker_state_->spill_layout = parent.spill_layout;
      worker_state_->arg_col_offsets = parent.arg_col_offsets;
      worker_state_->filter_col_offsets = parent.filter_col_offsets;

      worker_state_->group_keys = std::make_unique<TupleDataCollection>(
          worker_state_->group_layout, &worker_state_->tracker);
      worker_state_->active_results = std::make_unique<TupleDataCollection>(
          RowLayout(worker_state_->output_types), &worker_state_->tracker);

      worker_state_->distinct_trackers.reserve(parent.agg_specs.size());
      for (const AggregateExecSpec& spec : parent.agg_specs) {
        if (spec.is_distinct) {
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
    // inside `worker_state_` (with `work_mem` scaled by `1 / effective_workers`).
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
          c.file.Reset();
          c.partial_agg_file.Reset();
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
      const uint64_t cnt =
          std::min<uint64_t>(total - off, kStandardVectorSize);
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
            : static_cast<uint32_t>(
                  std::min<size_t>(req.max_workers,
                                   gs->resident_slices.size()));
    return gs;
  }

  // Spilled `HashAggSource`: leave `state_->pending_partitions` untouched if
  // total work units <= 1 so `EffectiveWorkers <= 1` falls back cleanly.
  const size_t work_units = part_count + gs->resident_slices.size();
  if (work_units <= 1) {
    gs->effective_workers_cap = 1;
    return gs;
  }

  const uint32_t eff_w = static_cast<uint32_t>(
      std::min<size_t>(req.max_workers, work_units));
  gs->has_spilled_partitions = true;
  gs->effective_workers_cap = eff_w;

  const uint64_t parent_wm = (state_->exec_ctx != nullptr)
                                 ? state_->exec_ctx->config.work_mem_bytes
                                 : kDefaultWorkMemBytes;
  const bool has_global_arbitration =
      state_->exec_ctx != nullptr &&
      state_->exec_ctx->services.memory_manager != nullptr &&
      state_->exec_ctx->services.memory_manager->MaxQueryMemoryBytes() > 0;
  gs->worker_work_mem_bytes =
      (parent_wm == 0)
          ? 0
          : (has_global_arbitration
                 ? parent_wm
                 : std::max<uint64_t>(kMinWorkMemBytes, parent_wm / eff_w));
  gs->pending_partitions = std::move(state_->pending_partitions);
  state_->pending_partitions.clear();
  return gs;
}

std::unique_ptr<PhysicalSource> HashAggSource::CreateWorkerSource(
    std::shared_ptr<GlobalSourceState> global_state,
    uint32_t /*worker_id*/) const {
  auto typed = std::static_pointer_cast<HashAggGlobalState>(
      std::move(global_state));
  return std::make_unique<HashAggWorkerSource>(std::move(typed));
}

}  // namespace rocksql
