// =============================================================================
// execution/operators/distinct.cpp — Partitioned Grace-Hash Distinct Breaker
// =============================================================================
//
// Implements `DistinctState`, `DistinctSink`, and `DistinctSource`:
//   - Fast in-memory path: deduplicates rows using `TupleDataCollection` +
//     `LinearProbingHashTable` with canonical PG hashing & equality (`NULL ==
//     NULL`, `-0.0 == +0.0`, `NaN == NaN`, `INTERVAL '1 mon' == '30 days'`,
//     `JSONB '1' == '1.0'`), releasing hash-table RAM in `Finalize()`.
//   - Spill path (Partitioned Grace Hash): upon exceeding `work_mem` (or
//     `RootMemoryPool::max_query_memory_bytes`), lazily initializes a single-FD
//     16-partition `PartitionedSpillWriter` (1 OS fd per worker), migrates
//     existing unique rows, releases in-memory RAM, and streams all subsequent
//     rows directly to their target partition by upper hash bits. Parallel
//     `CombineTypedWorkers` zero-copy appends spilled workers' flushed
//     `SpillPartitionHandle`s into fixed 16-slot coordinator handles without
//     record copying or LZ4 re-compression; `Finalize()` compacts non-empty
//     slots into `pending_partitions`.
//   - Streaming `DistinctSource`: loads and deduplicates ONE partition at a
//     time using a fresh per-depth hash seed, immediately dropping each
//     consumed partition handle so backing files unlink promptly. If a skewed
//     partition still exceeds `work_mem` (and holds > 1 unique row with
//     `depth < kMaxPartitionDepth`), recursively re-partitions it into a
//     single-FD 16-way child `PartitionedSpillWriter`.
//   - Deterministic teardown: `DistinctSource::Close()` and `~DistinctState()`
//     unlink all active/pending partition files, release `OperatorMemoryPool`
//     bytes, and flush delta-only telemetry on completion, early `LIMIT`, or
//     cancel.
// =============================================================================

#include "execution/operators/hash_agg_distinct_operators.hpp"
#include "execution/spill_partition_set.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "execution/pipeline.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = kSpillCancelCheckStride;

[[nodiscard]] constexpr uint64_t HashSeedForDepth(uint32_t depth) noexcept {
  return SpillHashSeedForDepth(depth);
}

[[nodiscard]] constexpr size_t PartitionOfHash(uint64_t hash) noexcept {
  return SpillPartitionOfHash(hash, DistinctState::kNumPartitions);
}

}  // namespace

// =============================================================================
// DistinctState
// =============================================================================

DistinctState::DistinctState(const ExecContext* ctx,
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
      ht(&tracker) {}

DistinctState::~DistinctState() noexcept {
  Cleanup();
}

void DistinctState::ReportTelemetry() noexcept {
  ReportSpillTelemetry(telemetry, plan_node, tracker, &reported_spilled_bytes,
                       &reported_spill_runs,
                       &reported_spilled_uncompressed_bytes);
}

void DistinctState::Cleanup() noexcept {
  ht.Reset();
  if (tuples != nullptr) {
    tuples->Reset();
  }

  sink_partitions.Reset();

  for (SpillPartitionHandle& handle : combined_part_handles) {
    handle.Reset();
  }
  combined_part_handles.clear();

  for (PendingPartition& part : pending_partitions) {
    part.part.Reset();
  }
  pending_partitions.clear();

  ReportTelemetry();
  closed = true;
}

// =============================================================================
// DistinctSink
// =============================================================================

DistinctSink::DistinctSink(std::shared_ptr<DistinctState> state,
                           std::vector<LogicalType> schema_types,
                           const ExecContext* exec_ctx)
    : state_(std::move(state)),
      schema_types_(std::move(schema_types)),
      exec_ctx_(exec_ctx) {
  if (state_ == nullptr) {
    return;
  }

  state_->layout = RowLayout(schema_types_);
  state_->tuples =
      std::make_unique<TupleDataCollection>(state_->layout, &state_->tracker);
}

Status DistinctSink::TransitionToSpill(std::string* jsonb_scratch,
                                       std::string* spill_buf) {
  state_->sink_partitions.Init(
      DistinctState::kNumPartitions, state_->spill_dir, "distinct_d0",
      SpillCompressionForExec(exec_ctx_), SpillEngineForExec(exec_ctx_),
      &state_->spill_scratch_pool);

  const RowLayout& layout = state_->layout;
  const TupleDataCollection& tuples = *state_->tuples;
  const uint64_t seed0 = HashSeedForDepth(0);

  // Migrate every already-deduplicated in-memory row into its partition slot.
  for (uint64_t row_id = 0; row_id < tuples.RowCount(); ++row_id) {
    if ((row_id % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const uint8_t* row_ptr = tuples.RowPtr(row_id);
    const uint64_t h = layout.HashCompactRow(row_ptr, seed0, jsonb_scratch);
    const size_t part_idx = PartitionOfHash(h);

    if (Status st = layout.SerializeRow(row_ptr, spill_buf); !st.ok()) {
      return st;
    }
    if (Status st = state_->sink_partitions.AppendRecord(part_idx, *spill_buf);
        !st.ok()) {
      return st;
    }
  }

  // Free all in-memory rows and hash table buckets immediately.
  state_->ht.Reset();
  state_->tuples->Reset();
  state_->spilled = true;
  return Status::Ok();
}

Result<SinkResult> DistinctSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DistinctSink::Consume called with null state");
  }

  const size_t col_count = chunk.column_count();
  if (col_count != schema_types_.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DistinctSink::Consume: chunk column count mismatch");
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

  const RowLayout& layout = state_->layout;
  const uint64_t seed0 = HashSeedForDepth(0);
  std::string jsonb_scratch;
  std::string spill_buf;

  for (size_t r = 0; r < row_count; ++r) {
    const uint64_t h = layout.HashChunkRow(chunk, r, seed0, &jsonb_scratch);

    if (state_->spilled) {
      const size_t part_idx = PartitionOfHash(h);
      if (Status st = layout.SerializeChunkRow(chunk, r, &spill_buf);
          !st.ok()) {
        return st;
      }
      if (Status st = state_->sink_partitions.AppendRecord(part_idx, spill_buf);
          !st.ok()) {
        return st;
      }
      continue;
    }

    // Probe in-memory open-addressing hash table for an existing equal row.
    const uint64_t* found = state_->ht.Find(h, [&](uint64_t existing_id) {
      return layout.EqualCompactRowToChunk(state_->tuples->RowPtr(existing_id),
                                           chunk, r);
    });
    if (found != nullptr) {
      continue;
    }

    // Check `ShouldSpill` BEFORE triggering hash-table 2x growth so we spill
    // cleanly rather than doubling bucket arrays past `work_mem`.
    const uint64_t growth_bytes = state_->ht.NextGrowthBytes();
    if (!state_->spill_dir.empty() && state_->tuples->RowCount() > 0 &&
        state_->tracker.ShouldSpill(growth_bytes)) {
      if (Status st = TransitionToSpill(&jsonb_scratch, &spill_buf); !st.ok()) {
        return st;
      }

      const size_t part_idx = PartitionOfHash(h);
      if (Status st = layout.SerializeChunkRow(chunk, r, &spill_buf);
          !st.ok()) {
        return st;
      }
      if (Status st = state_->sink_partitions.AppendRecord(part_idx, spill_buf);
          !st.ok()) {
        return st;
      }
      continue;
    }

    const uint64_t row_id = state_->tuples->AppendRow(chunk, r);
    (void)state_->ht.InsertUnique(h, row_id);

    // Also check post-append memory usage in case a wide variable-length value
    // pushed resident bytes over `work_mem`.
    if (!state_->spill_dir.empty() && state_->tuples->RowCount() > 0 &&
        state_->tracker.ShouldSpill()) {
      if (Status st = TransitionToSpill(&jsonb_scratch, &spill_buf); !st.ok()) {
        return st;
      }
    }
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status DistinctSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DistinctSink::Finalize called with null state");
  }

  if (state_->finalized) {
    return Status::Ok();
  }

  if (!state_->spilled) {
    // Release hash-table memory immediately; `DistinctSource` scans `tuples`.
    state_->ht.Reset();
    state_->ReportTelemetry();
    state_->finalized = true;
    return Status::Ok();
  }

  // Ensure the fixed 16-slot merge array exists, flush coordinator's own
  // `sink_partitions` (if any rows were spilled locally or merged from
  // unspilled workers), zero-copy append each slot into
  // `combined_part_handles[p]`, and compact all non-empty slots into
  // `pending_partitions` (guaranteeing at most ONE `PendingPartition` per
  // slot `p`, zero duplicates, and zero disk-to-disk record copies).
  if (state_->combined_part_handles.size() < DistinctState::kNumPartitions) {
    state_->combined_part_handles.resize(DistinctState::kNumPartitions);
  }
  if (state_->sink_partitions.NumPartitions() > 0) {
    if (Status st = state_->sink_partitions.FlushAllAndRecord(&state_->tracker);
        !st.ok()) {
      return st;
    }
    state_->sink_partitions.ReleaseWriteBuffers();
    for (size_t p = 0; p < state_->sink_partitions.NumPartitions() &&
                       p < state_->combined_part_handles.size();
         ++p) {
      state_->combined_part_handles[p].Append(
          state_->sink_partitions.TakePartition(p));
    }
    state_->sink_partitions.Reset();
  }

  for (SpillPartitionHandle& handle : state_->combined_part_handles) {
    if (!handle.Empty()) {
      state_->pending_partitions.push_back(
          DistinctState::PendingPartition{std::move(handle), /*depth=*/0});
    } else {
      handle.Reset();
    }
  }
  state_->combined_part_handles.clear();

  state_->ReportTelemetry();
  state_->finalized = true;
  return Status::Ok();
}

std::unique_ptr<PhysicalSink> DistinctSink::CreateWorkerSink() const {
  auto local_state = std::make_shared<DistinctState>(exec_ctx_, /*tel=*/nullptr,
                                                     /*node=*/nullptr);
  if (state_ != nullptr) {
    local_state->tracker.AttachStageGroup(state_->tracker.EnsureStageGroup());
  }
  return std::make_unique<DistinctSink>(std::move(local_state), schema_types_,
                                        exec_ctx_);
}

Status DistinctSink::CombineTypedWorkers(
    std::span<DistinctSink*> worker_sinks) {
  if (state_ == nullptr) {
    return Status::Ok();
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      for (DistinctSink* w : worker_sinks) {
        if (w->state_) {
          w->state_->Cleanup();
        }
      }
      state_->Cleanup();
      return st;
    }
  }

  bool any_spilled = state_->spilled;
  for (DistinctSink* w : worker_sinks) {
    if (w->state_ != nullptr) {
      if (w->state_->spilled) {
        any_spilled = true;
      }
      if (state_->telemetry != nullptr && state_->plan_node != nullptr &&
          w->state_->tracker.PeakBytes() > 0) {
        state_->telemetry->RecordMemoryStats(
            state_->plan_node, w->state_->tracker.PeakBytes(), 0, 0);
      }
    }
  }

  const RowLayout& layout = state_->layout;
  const uint64_t seed0 = HashSeedForDepth(0);
  std::string jsonb_scratch;
  std::string spill_buf;

  auto cleanup_all = [&]() noexcept {
    for (DistinctSink* rw : worker_sinks) {
      if (rw->state_ != nullptr) {
        rw->state_->Cleanup();
      }
    }
    state_->Cleanup();
  };

  auto ensure_combined_slots = [&]() {
    if (state_->combined_part_handles.size() < DistinctState::kNumPartitions) {
      state_->combined_part_handles.resize(DistinctState::kNumPartitions);
    }
  };

  auto ensure_coordinator_writer = [&]() -> Status {
    if (!state_->spilled) {
      return TransitionToSpill(&jsonb_scratch, &spill_buf);
    }
    if (state_->sink_partitions.NumPartitions() == 0) {
      state_->sink_partitions.Init(
          DistinctState::kNumPartitions, state_->spill_dir, "distinct_d0",
          SpillCompressionForExec(exec_ctx_), SpillEngineForExec(exec_ctx_),
          &state_->spill_scratch_pool);
    }
    return Status::Ok();
  };

  auto merge_local_into_spilled_global = [&](DistinctState* local) -> Status {
    ensure_combined_slots();
    if (local->spilled) {
      // Zero-copy combine: flush worker's single-FD `sink_partitions`, record
      // exact spill deltas once onto coordinator `&state_->tracker`, release
      // worker write buffers, and O(1)-append each flushed
      // `SpillPartitionHandle` into `state_->combined_part_handles[p]`.
      if (local->sink_partitions.NumPartitions() > 0) {
        if (Status st =
                local->sink_partitions.FlushAllAndRecord(&state_->tracker);
            !st.ok()) {
          return st;
        }
        local->sink_partitions.ReleaseWriteBuffers();
        for (size_t p = 0; p < local->sink_partitions.NumPartitions() &&
                           p < state_->combined_part_handles.size();
             ++p) {
          state_->combined_part_handles[p].Append(
              local->sink_partitions.TakePartition(p));
        }
        local->sink_partitions.Reset();
      }
      return Status::Ok();
    }

    if (local->tuples != nullptr && local->tuples->RowCount() > 0) {
      if (Status st = ensure_coordinator_writer(); !st.ok()) {
        return st;
      }
      const uint64_t lcount = local->tuples->RowCount();
      for (uint64_t row_id = 0; row_id < lcount; ++row_id) {
        if ((row_id % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            return st;
          }
        }
        const uint8_t* ptr = local->tuples->RowPtr(row_id);
        const uint64_t h = layout.HashCompactRow(ptr, seed0, &jsonb_scratch);
        if (Status st = layout.SerializeRow(ptr, &spill_buf); !st.ok()) {
          return st;
        }
        if (Status st = state_->sink_partitions.AppendRecord(PartitionOfHash(h),
                                                             spill_buf);
            !st.ok()) {
          return st;
        }
      }
    }
    return Status::Ok();
  };

  if (any_spilled) {
    ensure_combined_slots();
    if (!state_->spilled) {
      if (state_->tuples != nullptr && state_->tuples->RowCount() > 0) {
        if (Status st = TransitionToSpill(&jsonb_scratch, &spill_buf);
            !st.ok()) {
          cleanup_all();
          return st;
        }
      } else {
        state_->ht.Reset();
        if (state_->tuples != nullptr) {
          state_->tuples->Reset();
        }
        state_->spilled = true;
      }
    }

    for (DistinctSink* w : worker_sinks) {
      if (w->state_ == nullptr) {
        continue;
      }
      Status st = merge_local_into_spilled_global(w->state_.get());
      w->state_->Cleanup();
      if (!st.ok()) {
        cleanup_all();
        return st;
      }
    }
    return Status::Ok();
  }

  // In-memory HT merge (transitioning seamlessly to 16-way single-FD spill if
  // combined unique rows cross `work_mem`).
  for (DistinctSink* w : worker_sinks) {
    if (w->state_ == nullptr) {
      continue;
    }
    if (state_->spilled) {
      Status st = merge_local_into_spilled_global(w->state_.get());
      w->state_->Cleanup();
      if (!st.ok()) {
        cleanup_all();
        return st;
      }
      continue;
    }

    if (w->state_->tuples != nullptr) {
      const uint64_t lcount = w->state_->tuples->RowCount();
      for (uint64_t row_id = 0; row_id < lcount; ++row_id) {
        if ((row_id % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            cleanup_all();
            return st;
          }
        }
        const uint8_t* ptr = w->state_->tuples->RowPtr(row_id);
        const uint64_t h = layout.HashCompactRow(ptr, seed0, &jsonb_scratch);

        if (state_->spilled) {
          if (Status st = layout.SerializeRow(ptr, &spill_buf); !st.ok()) {
            cleanup_all();
            return st;
          }
          if (Status st = state_->sink_partitions.AppendRecord(
                  PartitionOfHash(h), spill_buf);
              !st.ok()) {
            cleanup_all();
            return st;
          }
          continue;
        }

        const uint64_t* found = state_->ht.Find(h, [&](uint64_t existing_id) {
          return layout.EqualCompactRows(state_->tuples->RowPtr(existing_id),
                                         ptr);
        });
        if (found != nullptr) {
          continue;
        }

        const uint64_t growth_bytes = state_->ht.NextGrowthBytes();
        if (!state_->spill_dir.empty() && state_->tuples->RowCount() > 0 &&
            state_->tracker.ShouldSpill(growth_bytes)) {
          if (Status st = TransitionToSpill(&jsonb_scratch, &spill_buf);
              !st.ok()) {
            cleanup_all();
            return st;
          }
          if (Status st = layout.SerializeRow(ptr, &spill_buf); !st.ok()) {
            cleanup_all();
            return st;
          }
          if (Status st = state_->sink_partitions.AppendRecord(
                  PartitionOfHash(h), spill_buf);
              !st.ok()) {
            cleanup_all();
            return st;
          }
          continue;
        }

        const uint64_t new_id = state_->tuples->AppendCompactRow(ptr);
        (void)state_->ht.InsertUnique(h, new_id);

        if (!state_->spill_dir.empty() && state_->tuples->RowCount() > 0 &&
            state_->tracker.ShouldSpill()) {
          if (Status st = TransitionToSpill(&jsonb_scratch, &spill_buf);
              !st.ok()) {
            cleanup_all();
            return st;
          }
        }
      }
    }
    w->state_->Cleanup();
  }

  return Status::Ok();
}

// =============================================================================
// DistinctSource
// =============================================================================

namespace {

// Processes one spilled `PendingPartition` into `state->tuples` (releasing the
// consumed parent handle immediately so its backing file unlinks promptly). If
// skew exceeds `state->tracker`'s `work_mem`, recursively splits into a
// single-FD `kNumPartitions`-way child `PartitionedSpillWriter`, appends
// non-empty child handles to `*out_children`, and leaves `state->tuples` empty.
Status LoadSingleDistinctPartition(
    DistinctState* state, DistinctState::PendingPartition&& part,
    std::vector<DistinctState::PendingPartition>* out_children) {
  const RowLayout& layout = state->layout;
  std::string jsonb_scratch;
  std::string spill_buf;

  state->ht.Reset();
  state->tuples->Reset();

  const uint64_t seed = HashSeedForDepth(part.depth + 1);
  bool split_triggered = false;

  {
    SpillPartitionHandle::Reader reader =
        part.part.NewReader(&state->spill_scratch_pool);
    if (!reader.status().ok()) {
      return reader.status();
    }

    RowLayout::RowBuffer probe_buf;
    size_t records_read = 0;

    while (reader.Valid()) {
      if ((records_read % kCancelCheckStride) == 0 &&
          state->exec_ctx != nullptr) {
        if (Status st = state->exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }
      ++records_read;

      const std::string_view raw_rec = reader.Payload();
      if (Status st = layout.DeserializeRowToBuffer(raw_rec, &probe_buf);
          !st.ok()) {
        return st;
      }

      const uint64_t h =
          layout.HashCompactRow(probe_buf.Data(), seed, &jsonb_scratch);
      const uint64_t* found = state->ht.Find(h, [&](uint64_t existing_id) {
        return layout.EqualCompactRows(state->tuples->RowPtr(existing_id),
                                       probe_buf.Data());
      });

      if (found != nullptr) {
        reader.Next();
        continue;
      }

      // Recursive skew guard: if this partition still exceeds `work_mem`
      // (and holds > 1 unique row so a single oversized row does not cascade
      // needlessly through all depths), split buffered unique rows plus the
      // remaining unread stream into a single-FD 16-way child writer.
      const uint64_t growth_bytes = state->ht.NextGrowthBytes();
      if (state->tuples->RowCount() > 1 &&
          part.depth < DistinctState::kMaxPartitionDepth &&
          state->tracker.ShouldSpill(growth_bytes)) {
        PartitionedSpillWriter children;
        children.Init(DistinctState::kNumPartitions, state->spill_dir,
                      fmt::format("distinct_d{}", part.depth + 1),
                      SpillCompressionForExec(state->exec_ctx),
                      SpillEngineForExec(state->exec_ctx),
                      &state->spill_scratch_pool);

        // 1. Spill all already-buffered unique rows from `state->tuples`.
        for (uint64_t row_id = 0; row_id < state->tuples->RowCount();
             ++row_id) {
          if ((row_id % kCancelCheckStride) == 0 &&
              state->exec_ctx != nullptr) {
            if (Status st = state->exec_ctx->CheckCancelled(); !st.ok()) {
              return st;
            }
          }
          const uint8_t* row_ptr = state->tuples->RowPtr(row_id);
          const uint64_t rh =
              layout.HashCompactRow(row_ptr, seed, &jsonb_scratch);
          if (Status st = layout.SerializeRow(row_ptr, &spill_buf); !st.ok()) {
            return st;
          }
          if (Status st = children.AppendRecord(PartitionOfHash(rh), spill_buf);
              !st.ok()) {
            return st;
          }
        }

        // 2. Spill the current triggering record (`raw_rec`, hash `h`).
        if (Status st = children.AppendRecord(PartitionOfHash(h), raw_rec);
            !st.ok()) {
          return st;
        }
        reader.Next();

        // 3. Stream all remaining unread records from `reader` straight into
        // child partitions without re-serializing.
        size_t stream_count = 0;
        while (reader.Valid()) {
          if ((stream_count % kCancelCheckStride) == 0 &&
              state->exec_ctx != nullptr) {
            if (Status st = state->exec_ctx->CheckCancelled(); !st.ok()) {
              return st;
            }
          }
          ++stream_count;

          const std::string_view next_rec = reader.Payload();
          if (Status st = layout.DeserializeRowToBuffer(next_rec, &probe_buf);
              !st.ok()) {
            return st;
          }
          const uint64_t nh =
              layout.HashCompactRow(probe_buf.Data(), seed, &jsonb_scratch);
          if (Status st = children.AppendRecord(PartitionOfHash(nh), next_rec);
              !st.ok()) {
            return st;
          }
          reader.Next();
        }
        if (!reader.status().ok()) {
          return reader.status();
        }

        state->ht.Reset();
        state->tuples->Reset();

        if (Status st = children.FlushAllAndRecord(&state->tracker); !st.ok()) {
          return st;
        }
        children.ReleaseWriteBuffers();
        for (size_t c = 0; c < children.NumPartitions(); ++c) {
          SpillPartitionHandle ch = children.TakePartition(c);
          if (!ch.Empty()) {
            out_children->push_back(
                DistinctState::PendingPartition{std::move(ch), part.depth + 1});
          }
        }
        children.Reset();

        split_triggered = true;
        break;
      }

      auto id_res = state->tuples->AppendSerializedRow(raw_rec);
      if (!id_res.ok()) {
        return id_res.status();
      }
      (void)state->ht.InsertUnique(h, id_res.value());

      reader.Next();
    }

    if (!split_triggered && !reader.status().ok()) {
      return reader.status();
    }
  }

  // Reader is closed; drop the consumed parent handle immediately so its
  // backing file unlinks as soon as all sibling handles finish.
  part.part.Reset();

  if (!split_triggered) {
    // Partition fit in memory; release its hash table before streaming rows.
    state->ht.Reset();
  }
  state->ReportTelemetry();
  return Status::Ok();
}

}  // namespace

DistinctSource::DistinctSource(std::shared_ptr<DistinctState> state,
                               std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

Status DistinctSource::LoadNextPartition() {
  while (!state_->pending_partitions.empty()) {
    if (state_->exec_ctx != nullptr) {
      if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    DistinctState::PendingPartition part =
        std::move(state_->pending_partitions.back());
    state_->pending_partitions.pop_back();
    cursor_ = 0;

    if (Status st = LoadSingleDistinctPartition(state_.get(), std::move(part),
                                                &state_->pending_partitions);
        !st.ok()) {
      return st;
    }

    if (state_->tuples->RowCount() > 0) {
      return Status::Ok();
    }
  }
  return Status::Ok();
}

Result<SourceResult> DistinctSource::GetData(DataChunk* chunk) {
  if (state_ == nullptr || !state_->finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "DistinctSource::GetData called with unfinalized state");
  }

  if (chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "DistinctSource::GetData called with null chunk");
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

  // In-memory fast path: stream batches directly out of `state_->tuples`.
  if (!state_->spilled) {
    if (cursor_ >= state_->tuples->RowCount()) {
      state_->Cleanup();
      return SourceResult::FINISHED;
    }

    const uint64_t remaining = state_->tuples->RowCount() - cursor_;
    const size_t batch =
        static_cast<size_t>(std::min<uint64_t>(remaining, kStandardVectorSize));
    state_->tuples->GatherRangeToChunk(cursor_, batch, 0, output_types_.size(),
                                       chunk);
    cursor_ += batch;

    if (cursor_ >= state_->tuples->RowCount()) {
      state_->Cleanup();
    }
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  // Spilled Grace-Hash path: emit active partition batches, or load the next
  // pending partition on demand.
  if (cursor_ >= state_->tuples->RowCount()) {
    state_->tuples->Reset();
    cursor_ = 0;

    if (Status st = LoadNextPartition(); !st.ok()) {
      state_->Cleanup();
      return st;
    }

    if (state_->tuples->RowCount() == 0) {
      state_->Cleanup();
      return SourceResult::FINISHED;
    }
  }

  const uint64_t remaining = state_->tuples->RowCount() - cursor_;
  const size_t batch =
      static_cast<size_t>(std::min<uint64_t>(remaining, kStandardVectorSize));
  state_->tuples->GatherRangeToChunk(cursor_, batch, 0, output_types_.size(),
                                     chunk);
  cursor_ += batch;

  if (cursor_ >= state_->tuples->RowCount()) {
    state_->tuples->Reset();
    cursor_ = 0;
    if (state_->pending_partitions.empty()) {
      state_->Cleanup();
    }
  }

  return SourceResult::HAVE_MORE_OUTPUT;
}

void DistinctSource::Close() noexcept {
  if (state_ != nullptr) {
    state_->Cleanup();
  }
}

namespace {

struct DistinctGlobalState final : public GlobalSourceState {
  ~DistinctGlobalState() noexcept override { Close(); }

  void Close() noexcept override {
    std::lock_guard<std::mutex> lk(part_mu);
    for (auto& part : pending_partitions) {
      part.part.Reset();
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

  std::shared_ptr<DistinctState> state;
  std::vector<LogicalType> output_types;
  bool spilled = false;
  bool short_circuited = false;
  uint32_t effective_workers_cap = 1;
  uint64_t worker_work_mem_bytes = kDefaultWorkMemBytes;

  std::atomic<uint64_t> next_row{0};
  std::mutex part_mu;
  std::vector<DistinctState::PendingPartition> pending_partitions;
};

class DistinctWorkerSource final : public PhysicalSource {
 public:
  explicit DistinctWorkerSource(std::shared_ptr<DistinctGlobalState> global)
      : global_(std::move(global)) {
    if (global_ != nullptr && global_->spilled && global_->state != nullptr) {
      worker_state_ = std::make_shared<DistinctState>(
          global_->state->exec_ctx, global_->state->telemetry,
          global_->state->plan_node, global_->worker_work_mem_bytes);
      worker_state_->tracker.AttachStageGroup(
          global_->state->tracker.EnsureStageGroup());
      worker_state_->spill_dir = global_->state->spill_dir;
      worker_state_->layout = global_->state->layout;
      worker_state_->tuples = std::make_unique<TupleDataCollection>(
          worker_state_->layout, &worker_state_->tracker);
      worker_state_->spilled = true;
      worker_state_->finalized = true;
    }
  }

  ~DistinctWorkerSource() override { Close(); }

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
                           "DistinctWorkerSource::GetData null argument");
    }

    chunk->Reset();
    if (global_->state->exec_ctx != nullptr) {
      if (Status st = global_->state->exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    // In-memory lock-free gather path.
    if (!global_->spilled) {
      const uint64_t total = (global_->state->tuples != nullptr)
                                 ? global_->state->tuples->RowCount()
                                 : 0;
      const uint64_t start = global_->next_row.fetch_add(
          kStandardVectorSize, std::memory_order_relaxed);
      if (start >= total) {
        return SourceResult::FINISHED;
      }
      const size_t batch = static_cast<size_t>(
          std::min<uint64_t>(total - start, kStandardVectorSize));
      global_->state->tuples->GatherRangeToChunk(
          start, batch, 0, global_->output_types.size(), chunk);
      return SourceResult::HAVE_MORE_OUTPUT;
    }

    // Spilled concurrent `PendingPartition` drain path.
    while (worker_cursor_ >= worker_state_->tuples->RowCount()) {
      worker_state_->tuples->Reset();
      worker_cursor_ = 0;

      DistinctState::PendingPartition part;
      {
        std::lock_guard<std::mutex> lk(global_->part_mu);
        if (global_->pending_partitions.empty()) {
          return SourceResult::FINISHED;
        }
        part = std::move(global_->pending_partitions.back());
        global_->pending_partitions.pop_back();
      }
      std::vector<DistinctState::PendingPartition> local_children;
      if (Status st = LoadSingleDistinctPartition(
              worker_state_.get(), std::move(part), &local_children);
          !st.ok()) {
        for (auto& c : local_children) {
          c.part.Reset();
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
        worker_state_->tuples->RowCount() - worker_cursor_;
    const size_t batch =
        static_cast<size_t>(std::min<uint64_t>(remaining, kStandardVectorSize));
    worker_state_->tuples->GatherRangeToChunk(
        worker_cursor_, batch, 0, global_->output_types.size(), chunk);
    worker_cursor_ += batch;

    if (worker_cursor_ >= worker_state_->tuples->RowCount()) {
      worker_state_->tuples->Reset();
      worker_cursor_ = 0;
    }
    return SourceResult::HAVE_MORE_OUTPUT;
  }

 private:
  std::shared_ptr<DistinctGlobalState> global_;
  std::shared_ptr<DistinctState> worker_state_;
  uint64_t worker_cursor_ = 0;
};

}  // namespace

Result<std::shared_ptr<GlobalSourceState>>
DistinctSource::CreateGlobalSourceState(const ParallelSourceRequest& req) {
  if (state_ == nullptr || !state_->finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "DistinctSource::CreateGlobalSourceState called with unfinalized "
        "state");
  }

  auto gs = std::make_shared<DistinctGlobalState>();
  gs->state = state_;
  gs->output_types = output_types_;
  gs->spilled = state_->spilled;

  if (!state_->spilled) {
    const uint64_t total =
        (state_->tuples != nullptr) ? state_->tuples->RowCount() : 0;
    if (total == 0) {
      gs->short_circuited = true;
      return gs;
    }
    gs->effective_workers_cap =
        (total <= 1)
            ? 1u
            : static_cast<uint32_t>(std::min<uint64_t>(req.max_workers, total));
    return gs;
  }

  // Spilled path: keep `state_->pending_partitions` untouched if <= 1 partition
  // so `EffectiveWorkers <= 1` falls back zero-cost to sequential `GetData()`.
  const size_t part_count = state_->pending_partitions.size();
  if (part_count == 0) {
    gs->short_circuited = true;
    return gs;
  }
  if (part_count == 1) {
    gs->effective_workers_cap = 1;
    return gs;
  }

  const uint32_t eff_w =
      static_cast<uint32_t>(std::min<size_t>(req.max_workers, part_count));
  gs->effective_workers_cap = eff_w;

  const uint64_t parent_wm = (state_->exec_ctx != nullptr)
                                 ? state_->exec_ctx->config.work_mem_bytes
                                 : kDefaultWorkMemBytes;
  const bool has_global_arbitration =
      state_->exec_ctx != nullptr &&
      state_->exec_ctx->services.memory_pool != nullptr &&
      state_->exec_ctx->services.memory_pool->MaxQueryMemoryBytes() > 0;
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

std::unique_ptr<PhysicalSource> DistinctSource::CreateWorkerSource(
    std::shared_ptr<GlobalSourceState> global_state,
    uint32_t /*worker_id*/) const {
  auto typed =
      std::static_pointer_cast<DistinctGlobalState>(std::move(global_state));
  return std::make_unique<DistinctWorkerSource>(std::move(typed));
}

}  // namespace rocksql
