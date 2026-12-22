// =============================================================================
// execution/operators/hash_agg_state.cpp — Arena, State & Shared Spill Helpers
// =============================================================================
//
// Implements `AggStateArena`, `HashAggState` lifecycle & memory tracking, and
// the shared group-state / `DISTINCT` tracker / finalization / partial-agg
// spill codec helpers declared in `hash_agg_internal.hpp`.
//
// Hard Invariants:
//   - `HashAggState::DestroyActiveGroups()` invokes non-trivial aggregate
//     `destroy` hooks strictly BEFORE `state_arena.Reset()`.
//   - Every `PartitionedSpillWriter` / `SpillBackingFile` created for distinct
//     trackers, raw sink partitions, or partial-aggregate partitions is wired
//     to `SpillEngineForExec(state->exec_ctx)`.
// =============================================================================

#include "execution/operators/hash_agg_internal.hpp"
#include "execution/pipeline.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rocksql {

namespace hash_agg_detail {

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

// Invokes `spec.func->update` and reconciles any dynamic heap growth (e.g.
// `array_agg` / `string_agg`) with `state->tracker`.
Status UpdateAggSlotWithTracking(HashAggState* state,
                                 const AggregateExecSpec& spec,
                                 const std::vector<const Vector*>& arg_ptrs,
                                 size_t r, uint8_t* slot) {
  const bool track_dyn = SpecNeedsDynamicBytesTracking(spec);
  const uint64_t before = track_dyn ? spec.func->dynamic_bytes(spec, slot) : 0;
  Status st = spec.func->update(spec, arg_ptrs, r, slot);
  if (track_dyn) {
    const uint64_t after = spec.func->dynamic_bytes(spec, slot);
    state->AdjustTrackedAggDynamicBytes(before, after);
  }
  return st;
}

// Updates a single aggregate `agg_idx` on active group `group_idx` for row `r`,
// enforcing optional `FILTER (WHERE ...)`, spillable per-aggregate `ORDER BY`
// (`OrderedAggTracker`), and spillable `DISTINCT` deduplication
// (`DistinctAggTracker`).
//
// `distinct_vecs` (when `spec.is_distinct && !spec.has_order_by`) must be
// `[CONSTANT INT8(gid), arg_0, ..., arg_{m-1}]`; this helper updates slot 0's
// `int64_t` in place with zero per-row heap allocation.
Status UpdateGroupAggregate(HashAggState* state, size_t agg_idx,
                            size_t group_idx,
                            const std::vector<const Vector*>& arg_ptrs,
                            std::span<const Vector* const> order_ptrs,
                            const Vector* filter_vec,
                            std::vector<Vector>* distinct_vecs, size_t r,
                            std::string* jsonb_scratch,
                            std::string* spill_buf) {
  if (!RowPassesAggFilter(filter_vec, r)) {
    return Status::Ok();
  }

  const AggregateExecSpec& spec = state->agg_specs[agg_idx];
  HashAggGroupState& grp = state->groups[group_idx];

  // Per-aggregate `ORDER BY` path (handles both plain `ORDER BY` and combined
  // `DISTINCT` + `ORDER BY` during external sorted merge in `DrainOrderedTrackers`).
  if (spec.has_order_by) {
    OrderedAggTracker* ot = (agg_idx < state->ordered_trackers.size())
                                ? state->ordered_trackers[agg_idx].get()
                                : nullptr;
    if (ot == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "HashAgg: missing OrderedAggTracker for ORDER BY aggregate");
    }
    return ot->AppendRow(static_cast<int64_t>(group_idx), order_ptrs, arg_ptrs,
                         r);
  }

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
    return Status::Error(
        SqlState::INTERNAL_ERROR,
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

  // Each `DistinctAggTracker` owns its own dedicated `SpillBackingFile`
  // (never sharing `state->worker_spill_file`) so draining tracker `j` unlinks
  // its disk file immediately before tracker `j + 1` begins.
  auto init_distinct_spill_partitions = [&]() {
    dt->spill_partitions.Init(HashAggState::kNumPartitions, state->spill_dir,
                              fmt::format("hashagg_dist_a{}_d0", agg_idx),
                              SpillCompressionForExec(state->exec_ctx),
                              SpillEngineForExec(state->exec_ctx),
                              &state->spill_scratch_pool);
    dt->spilled = true;
  };

  // Trigger Partition-Freeze on this `DistinctAggTracker` if inserting another
  // unique key would exceed `work_mem`.
  if (!dt->spilled && !state->spill_dir.empty() && dt->keys->RowCount() > 0 &&
      state->tracker.ShouldSpill(dt->ht.NextGrowthBytes())) {
    init_distinct_spill_partitions();
  }

  if (dt->spilled) {
    if (Status st =
            dt->layout.SerializeVectorTuple(*distinct_vecs, r, spill_buf);
        !st.ok()) {
      return st;
    }
    const size_t part_idx = PartitionOfHash(h);
    return dt->spill_partitions.AppendRecord(part_idx, *spill_buf);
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
  if (!dt->spilled && !state->spill_dir.empty() &&
      state->tracker.ShouldSpill()) {
    init_distinct_spill_partitions();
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

    struct DistinctPendingPart {
      SpillPartitionHandle handle;
      uint32_t depth = 0;
    };

    // Flush and record all non-empty top-level distinct partitions onto a local
    // worklist, then drop the writer's backing-file reference so tracker `j`'s
    // file unlinks as soon as its worklist drains.
    if (Status st = dt->spill_partitions.FlushAllAndRecord(&state->tracker);
        !st.ok()) {
      return st;
    }
    dt->spill_partitions.ReleaseWriteBuffers();

    std::vector<DistinctPendingPart> worklist;
    for (size_t p = 0; p < dt->spill_partitions.NumPartitions(); ++p) {
      SpillPartitionHandle h = dt->spill_partitions.TakePartition(p);
      if (!h.Empty()) {
        worklist.push_back(DistinctPendingPart{std::move(h), /*depth=*/0});
      }
    }
    dt->spill_partitions.Reset();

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

      DistinctPendingPart part = std::move(worklist.back());
      worklist.pop_back();

      dt->ht.Reset();
      dt->keys->Reset();

      const uint64_t seed = HashSeedForDepth(part.depth + 1);
      bool part_frozen = false;
      PartitionedSpillWriter child_parts;

      auto freeze_distinct_part = [&]() {
        child_parts.Init(HashAggState::kNumPartitions, state->spill_dir,
                         fmt::format("hashagg_dist_a{}_d{}", j, part.depth + 1),
                         SpillCompressionForExec(state->exec_ctx),
                         SpillEngineForExec(state->exec_ctx),
                         &state->spill_scratch_pool);
        part_frozen = true;
      };

      {
        SpillPartitionHandle::Reader reader =
            part.handle.NewReader(&state->spill_scratch_pool);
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
            const uint64_t h = dt->layout.HashVectorTuple(d_batch.columns(), r,
                                                          seed, &jsonb_scratch);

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
              if (Status st = dt->layout.SerializeVectorTuple(d_batch.columns(),
                                                              r, &spill_buf);
                  !st.ok()) {
                return st;
              }
              const size_t c_idx = PartitionOfHash(h);
              if (Status st = child_parts.AppendRecord(c_idx, spill_buf);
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

      // Drop consumed partition handle immediately so the backing file unlinks
      // as soon as all partitions from this level finish.
      part.handle.Reset();

      if (part_frozen) {
        if (Status st = child_parts.FlushAllAndRecord(&state->tracker);
            !st.ok()) {
          return st;
        }
        child_parts.ReleaseWriteBuffers();
        for (size_t c = 0; c < child_parts.NumPartitions(); ++c) {
          SpillPartitionHandle ch = child_parts.TakePartition(c);
          if (!ch.Empty()) {
            worklist.push_back(
                DistinctPendingPart{std::move(ch), part.depth + 1});
          }
        }
        child_parts.Reset();
      }
    }

    dt->ht.Reset();
    dt->keys->Reset();
  }

  return Status::Ok();
}

// Drains all buffered/spilled per-aggregate `ORDER BY` trackers into active
// `state->groups` in deterministic `(group_id, order_by..., seq_no)` order
// strictly BEFORE `spec.func->finalize()`.
Status DrainOrderedTrackers(HashAggState* state) {
  for (size_t j = 0; j < state->ordered_trackers.size(); ++j) {
    OrderedAggTracker* ot = state->ordered_trackers[j].get();
    if (ot == nullptr || ot->Empty()) {
      continue;
    }

    const AggregateExecSpec& spec = state->agg_specs[j];
    if (Status st = ot->DrainInto([&](int64_t gid_i64,
                                      const std::vector<const Vector*>
                                          & arg_ptrs,
                                      size_t batch_row_idx) -> Status {
          if (gid_i64 < 0 ||
              static_cast<size_t>(gid_i64) >= state->groups.size()) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "HashAgg: ordered aggregate tuple references invalid group");
          }
          HashAggGroupState& grp = state->groups[static_cast<size_t>(gid_i64)];
          return UpdateAggSlotWithTracking(state, spec, arg_ptrs, batch_row_idx,
                                           grp.state_buf + spec.state_offset);
        });
        !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

// Finalizes all currently active groups (`state->group_keys` + `state->groups`)
// into `state->active_results` (`TupleDataCollection(output_types)`), then
// releases `group_ht` and destroys all active group aggregate buffers eagerly.
Status FinalizeActiveGroupsToResults(HashAggState* state) {
  // Drop hash-table buckets before draining spilled distinct/ordered trackers
  // and materializing output rows to cut peak RAM.
  state->group_ht.Reset();

  if (Status st = DrainSpilledDistinctTrackers(state); !st.ok()) {
    state->DestroyActiveGroups();
    return st;
  }

  // Release any remaining in-memory distinct hash tables before draining
  // ordered trackers and finalizing.
  for (auto& dt : state->distinct_trackers) {
    if (dt != nullptr) {
      dt->Reset();
    }
  }

  if (Status st = DrainOrderedTrackers(state); !st.ok()) {
    state->DestroyActiveGroups();
    return st;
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
    const size_t take =
        std::min<size_t>(kStandardVectorSize, group_count - idx);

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
          return Status::Error(SqlState::INTERNAL_ERROR,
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
        if (state->has_set_id_col && set_id < state->grouping_bitmasks.size() &&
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
                        const HashAggGroupState& src, HashAggGroupState* dst) {
  for (const auto& spec : specs) {
    if (spec.func == nullptr || spec.func->combine == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "HashAgg: aggregate function missing combine callback");
    }
    uint8_t* dst_slot = dst->state_buf + spec.state_offset;
    const bool track_dyn =
        dst_state != nullptr && SpecNeedsDynamicBytesTracking(spec);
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

// Deserializes each length-prefixed partial aggregate state from `rec` (at
// `*off`) into `tmp_agg_buf`, combines it into `dst_grp` with dynamic-bytes
// reconciliation, and deterministically destroys each temporary slot via RAII.
Status DeserializeAndCombinePartialAggs(HashAggState* state,
                                        std::string_view rec, size_t* off,
                                        uint8_t* tmp_agg_buf,
                                        HashAggGroupState* dst_grp) {
  for (size_t j = 0; j < state->agg_specs.size(); ++j) {
    const AggregateExecSpec& spec = state->agg_specs[j];
    std::string_view agg_bytes;
    if (Status st = ReadLenPrefixedBytes(rec, off, &agg_bytes); !st.ok()) {
      return st;
    }
    if (spec.func == nullptr || spec.func->init == nullptr ||
        spec.func->deserialize == nullptr || spec.func->combine == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "HashAgg: aggregate missing init/deserialize/combine");
    }

    uint8_t* tmp_slot = tmp_agg_buf + spec.state_offset;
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

    uint8_t* dst_slot = dst_grp->state_buf + spec.state_offset;
    const bool track_dyn = SpecNeedsDynamicBytesTracking(spec);
    const uint64_t before =
        track_dyn ? spec.func->dynamic_bytes(spec, dst_slot) : 0;
    Status cst = spec.func->combine(spec, tmp_slot, dst_slot);
    if (track_dyn) {
      const uint64_t after = spec.func->dynamic_bytes(spec, dst_slot);
      state->AdjustTrackedAggDynamicBytes(before, after);
    }
    if (!cst.ok()) {
      return cst;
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

  for (const auto& spec : state.agg_specs) {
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

namespace {

// Lazily creates the single OS backing file shared across one worker or
// coordinator's `sink_partitions` and `partial_agg_partitions`.
[[nodiscard]] std::shared_ptr<SpillBackingFile> EnsureWorkerSpillFile(
    HashAggState* state) {
  if (state->worker_spill_file == nullptr) {
    state->worker_spill_file = std::make_shared<SpillBackingFile>(
        state->spill_dir, "hashagg", SpillEngineForExec(state->exec_ctx));
  }
  return state->worker_spill_file;
}

}  // namespace

void EnsurePendingHandleSlots(HashAggState* state) {
  if (state->pending_raw_handles.size() != HashAggState::kNumPartitions) {
    state->pending_raw_handles.resize(HashAggState::kNumPartitions);
  }
  if (state->pending_partial_handles.size() != HashAggState::kNumPartitions) {
    state->pending_partial_handles.resize(HashAggState::kNumPartitions);
  }
}

void EnsurePartialAggPartitions(HashAggState* state) {
  if (state->partial_agg_partitions.NumPartitions() > 0) {
    return;
  }

  state->partial_agg_partitions.Init(
      HashAggState::kNumPartitions, state->spill_dir, "hashagg",
      SpillCompressionForExec(state->exec_ctx),
      SpillEngineForExec(state->exec_ctx), &state->spill_scratch_pool,
      EnsureWorkerSpillFile(state));
}

void EnsureGlobalPartialAggFile(HashAggState* state) {
  if (state->partial_agg_partitions.NumPartitions() > 0) {
    return;
  }

  state->partial_agg_partitions.Init(
      /*num_partitions=*/1, state->spill_dir, "hashagg",
      SpillCompressionForExec(state->exec_ctx),
      SpillEngineForExec(state->exec_ctx), &state->spill_scratch_pool,
      EnsureWorkerSpillFile(state));
}

// Serializes the single ungrouped global group (`src->groups[0]`) into
// `dst->partial_agg_partitions` slot 0 so unbounded accumulators (e.g.
// `array_agg`) stay within `work_mem` during `Consume`.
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
  return dst->partial_agg_partitions.AppendRecord(0, *rec_buf);
}

// Replays all already-flushed and already-recorded global partial aggregate
// records from `handle` into `state->groups[0]` via `deserialize` + `combine`,
// then drops `handle` immediately.
Status ReplayUngroupedPartialFile(HashAggState* state,
                                  SpillPartitionHandle* handle) {
  if (handle == nullptr || handle->Empty()) {
    if (handle != nullptr) {
      handle->Reset();
    }
    return Status::Ok();
  }

  if (state->groups.empty()) {
    state->groups.emplace_back();
    state->SyncGroupVecTrackedBytes();
    if (Status init_st = InitGroupAggBuffer(state, &state->groups[0]);
        !init_st.ok()) {
      return init_st;
    }
  }

  AlignedScratchBuf tmp_agg_buf;
  tmp_agg_buf.Allocate(state->group_state_bytes, state->group_state_align);

  {
    SpillPartitionHandle::Reader reader =
        handle->NewReader(&state->spill_scratch_pool);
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
      if (Status st = DeserializeAndCombinePartialAggs(
              state, rec, &off, tmp_agg_buf.ptr, &state->groups[0]);
          !st.ok()) {
        return st;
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

  handle->Reset();
  return Status::Ok();
}

void EnsureSinkPartitions(HashAggState* state) {
  if (state->sink_partitions.NumPartitions() > 0) {
    return;
  }

  state->sink_partitions.Init(
      HashAggState::kNumPartitions, state->spill_dir, "hashagg",
      SpillCompressionForExec(state->exec_ctx),
      SpillEngineForExec(state->exec_ctx), &state->spill_scratch_pool,
      EnsureWorkerSpillFile(state));
}

// Serializes every resident group in `src` into `dst->partial_agg_partitions`
// using depth-0 partition hashing (`HashSeedForDepth(0)`).
Status SpillResidentGroupsToPartialPartitions(
    HashAggState* src, HashAggState* dst, std::string* jsonb_scratch,
    std::string* key_buf, std::string* agg_buf, std::string* rec_buf) {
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

    const uint8_t* key_ptr =
        src->group_keys->RowPtr(static_cast<uint64_t>(gid));
    const uint64_t h =
        src->group_layout.HashCompactRow(key_ptr, seed0, jsonb_scratch);
    if (Status st = SerializePartialGroupRecord(*src, key_ptr, src->groups[gid],
                                                key_buf, agg_buf, rec_buf);
        !st.ok()) {
      return st;
    }
    const size_t p = PartitionOfHash(h);
    if (Status st = dst->partial_agg_partitions.AppendRecord(p, *rec_buf);
        !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

}  // namespace hash_agg_detail

// =============================================================================
// AggStateArena
// =============================================================================

AggStateArena::AggStateArena(OperatorMemoryPool* tracker) noexcept
    : tracker_(tracker) {}

AggStateArena::~AggStateArena() noexcept {
  Reset();
}

size_t AggStateArena::ComputeNextBlockSize(size_t slot_bytes,
                                           size_t block_align) const noexcept {
  size_t base = kInitialBlockBytes;
  if (!blocks_.empty()) {
    const size_t prev_cap = blocks_.back().capacity;
    base = (prev_cap >= kMaxBlockBytes)
               ? kMaxBlockBytes
               : std::min<size_t>(prev_cap * 2, kMaxBlockBytes);
  }
  const size_t min_needed = hash_agg_detail::AlignUp(slot_bytes, block_align);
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
    const size_t aligned_used = hash_agg_detail::AlignUp(tail.used, safe_align);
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
    const size_t aligned_used = hash_agg_detail::AlignUp(tail.used, safe_align);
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
      group_ht(&tracker),
      state_arena(&tracker) {}

HashAggState::~HashAggState() noexcept {
  Cleanup();
}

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

void HashAggState::ApplyTrackedAggDynamicBytesDelta(int64_t delta) noexcept {
  if (delta > 0) {
    const uint64_t udelta = static_cast<uint64_t>(delta);
    tracked_agg_dynamic_bytes += udelta;
    tracker.Reserve(udelta);
  } else if (delta < 0) {
    const uint64_t udelta = uint64_t{0} - static_cast<uint64_t>(delta);
    const uint64_t release = std::min(udelta, tracked_agg_dynamic_bytes);
    tracked_agg_dynamic_bytes -= release;
    tracker.Release(release);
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

  for (auto& ot : ordered_trackers) {
    if (ot != nullptr) {
      ot->Reset();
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

  sink_partitions.Reset();
  partial_agg_partitions.Reset();

  for (SpillPartitionHandle& handle : pending_raw_handles) {
    handle.Reset();
  }
  pending_raw_handles.clear();

  for (SpillPartitionHandle& handle : pending_partial_handles) {
    handle.Reset();
  }
  pending_partial_handles.clear();

  ungrouped_partial_handle.Reset();

  for (PendingPartition& part : pending_partitions) {
    part.raw_part.Reset();
    part.partial_part.Reset();
  }
  pending_partitions.clear();

  worker_spill_file.reset();

  ReportTelemetry();
  closed = true;
}

}  // namespace rocksql
