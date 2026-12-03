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
//     `MemoryManager::max_query_memory_bytes`), lazily opens up to 16 partition
//     files, migrates existing unique rows, releases in-memory RAM, and streams
//     all subsequent rows directly to their target partition by upper hash bits.
//   - Streaming `DistinctSource`: loads and deduplicates ONE partition at a
//     time using a fresh per-depth hash seed, immediately unlinking each
//     partition file once loaded. If a skewed partition still exceeds
//     `work_mem` (and holds > 1 unique row with `depth < kMaxPartitionDepth`),
//     recursively re-partitions it into 16 deeper child partitions.
//   - Deterministic teardown: `DistinctSource::Close()` and `~DistinctState()`
//     unlink all active/pending partition files, release `MemoryTracker` bytes,
//     and flush delta-only telemetry on completion, early `LIMIT`, or cancel.
// =============================================================================

#include "execution/analytics_operators.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "execution/pipeline.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = 1024;

// Produces an independent 64-bit hash seed for each Grace-Hash recursion level.
[[nodiscard]] constexpr uint64_t HashSeedForDepth(uint32_t depth) noexcept {
  return static_cast<uint64_t>(depth) * 0x9e3779b97f4a7c15ULL;
}

// Routes a 64-bit SplitMix64-avalanched hash to one of `kNumPartitions` using
// upper bits orthogonal to `LinearProbingHashTable`'s lower-bit bucket mask.
[[nodiscard]] constexpr size_t PartitionOfHash(uint64_t hash) noexcept {
  return static_cast<size_t>((hash >> 32) % DistinctState::kNumPartitions);
}

}  // namespace

// =============================================================================
// DistinctState
// =============================================================================

DistinctState::DistinctState(const ExecContext* ctx,
                             detail::PipelineTelemetryTable* tel,
                             const PhysicalPlanNode* node)
    : tracker((ctx != nullptr) ? ctx->memory_manager : nullptr,
              (ctx != nullptr) ? ctx->work_mem_bytes : kDefaultWorkMemBytes),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      spill_dir((ctx != nullptr) ? ctx->spill_dir : std::string{}),
      ht(&tracker) {}

DistinctState::~DistinctState() noexcept { Cleanup(); }

void DistinctState::ReportTelemetry() noexcept {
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

void DistinctState::Cleanup() noexcept {
  ht.Reset();
  if (tuples != nullptr) {
    tuples->Reset();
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
  state_->sink_partitions.clear();
  state_->sink_partitions.reserve(DistinctState::kNumPartitions);
  for (size_t p = 0; p < DistinctState::kNumPartitions; ++p) {
    state_->sink_partitions.emplace_back(
        state_->spill_dir, fmt::format("distinct_d0_p{}", p));
  }

  const RowLayout& layout = state_->layout;
  const TupleDataCollection& tuples = *state_->tuples;
  const uint64_t seed0 = HashSeedForDepth(0);

  // Migrate every already-deduplicated in-memory row into its partition file.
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
    if (Status st = state_->sink_partitions[part_idx].AppendRecord(*spill_buf);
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
      if (Status st = state_->sink_partitions[part_idx].AppendRecord(spill_buf);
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
      if (Status st = state_->sink_partitions[part_idx].AppendRecord(spill_buf);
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

  // Flush all non-empty spilled partitions onto `pending_partitions` so
  // `DistinctSource` deduplicates them one partition at a time.
  for (size_t p = 0; p < state_->sink_partitions.size(); ++p) {
    SequentialSpillFile& part = state_->sink_partitions[p];
    if (part.RecordCount() == 0) {
      part.Reset();
      continue;
    }

    if (Status st = part.Flush(); !st.ok()) {
      return st;
    }

    state_->tracker.RecordSpill(part.TotalDiskBytes(), 1);
    state_->pending_partitions.push_back(
        DistinctState::PendingPartition{std::move(part), /*depth=*/0});
  }
  state_->sink_partitions.clear();

  state_->ReportTelemetry();
  state_->finalized = true;
  return Status::Ok();
}

std::unique_ptr<DistinctSink> DistinctSink::CreateWorkerSink() const {
  auto local_state = std::make_shared<DistinctState>(exec_ctx_, /*tel=*/nullptr,
                                                     /*node=*/nullptr);
  return std::make_unique<DistinctSink>(std::move(local_state), schema_types_,
                                        exec_ctx_);
}

Status DistinctSink::CombineWorkerSinks(
    std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks) {
  if (state_ == nullptr || worker_sinks == nullptr) {
    return Status::Ok();
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      for (auto& s : *worker_sinks) {
        if (auto* w = dynamic_cast<DistinctSink*>(s.get())) {
          if (w->state_) {
            w->state_->Cleanup();
          }
        }
      }
      state_->Cleanup();
      return st;
    }
  }

  bool any_spilled = state_->spilled;
  for (auto& s : *worker_sinks) {
    if (auto* w = dynamic_cast<DistinctSink*>(s.get())) {
      if (w->state_ != nullptr) {
        if (w->state_->spilled) {
          any_spilled = true;
        }
        if (state_->telemetry != nullptr && state_->plan_node != nullptr &&
            w->state_->tracker.peak_bytes() > 0) {
          state_->telemetry->RecordMemoryStats(
              state_->plan_node, w->state_->tracker.peak_bytes(), 0, 0);
        }
      }
    }
  }

  const RowLayout& layout = state_->layout;
  const uint64_t seed0 = HashSeedForDepth(0);
  std::string jsonb_scratch;
  std::string spill_buf;

  auto ensure_spilled = [&]() -> Status {
    if (state_->spilled) {
      return Status::Ok();
    }
    return TransitionToSpill(&jsonb_scratch, &spill_buf);
  };

  auto spill_local_into_global = [&](DistinctState* local) -> Status {
    if (Status st = ensure_spilled(); !st.ok()) {
      return st;
    }
    if (local->spilled) {
      // Concatenate matching partition `[0..15]` files into ONE single global
      // `sink_partitions[p]` per partition (C3) and immediately unlink locals.
      for (size_t p = 0; p < local->sink_partitions.size() &&
                         p < state_->sink_partitions.size();
           ++p) {
        SequentialSpillFile& src_part = local->sink_partitions[p];
        if (src_part.RecordCount() == 0) {
          src_part.Reset();
          continue;
        }
        if (Status st = src_part.Flush(); !st.ok()) {
          return st;
        }
        SequentialSpillFile::Reader reader = src_part.NewReader();
        while (reader.Valid()) {
          if (Status st =
                  state_->sink_partitions[p].AppendRecord(reader.Payload());
              !st.ok()) {
            return st;
          }
          reader.Next();
        }
        if (!reader.status().ok()) {
          return reader.status();
        }
        reader = SequentialSpillFile::Reader{};
        src_part.Reset();
      }
      return Status::Ok();
    }

    if (local->tuples != nullptr) {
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
        if (Status st =
                state_->sink_partitions[PartitionOfHash(h)].AppendRecord(
                    spill_buf);
            !st.ok()) {
          return st;
        }
      }
    }
    return Status::Ok();
  };

  if (any_spilled) {
    for (auto& s : *worker_sinks) {
      auto* w = dynamic_cast<DistinctSink*>(s.get());
      if (w == nullptr || w->state_ == nullptr) {
        continue;
      }
      Status st = spill_local_into_global(w->state_.get());
      w->state_->Cleanup();
      if (!st.ok()) {
        for (auto& rem : *worker_sinks) {
          if (auto* rw = dynamic_cast<DistinctSink*>(rem.get())) {
            if (rw->state_) {
              rw->state_->Cleanup();
            }
          }
        }
        state_->Cleanup();
        return st;
      }
    }
    return Status::Ok();
  }

  // In-memory HT merge (transitioning seamlessly to 16-way spill if combined
  // unique rows cross `work_mem`).
  for (auto& s : *worker_sinks) {
    auto* w = dynamic_cast<DistinctSink*>(s.get());
    if (w == nullptr || w->state_ == nullptr) {
      continue;
    }
    if (state_->spilled) {
      Status st = spill_local_into_global(w->state_.get());
      w->state_->Cleanup();
      if (!st.ok()) {
        state_->Cleanup();
        return st;
      }
      continue;
    }

    if (w->state_->tuples != nullptr) {
      const uint64_t lcount = w->state_->tuples->RowCount();
      for (uint64_t row_id = 0; row_id < lcount; ++row_id) {
        if ((row_id % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            w->state_->Cleanup();
            state_->Cleanup();
            return st;
          }
        }
        const uint8_t* ptr = w->state_->tuples->RowPtr(row_id);
        const uint64_t h = layout.HashCompactRow(ptr, seed0, &jsonb_scratch);

        if (state_->spilled) {
          if (Status st = layout.SerializeRow(ptr, &spill_buf); !st.ok()) {
            w->state_->Cleanup();
            state_->Cleanup();
            return st;
          }
          if (Status st =
                  state_->sink_partitions[PartitionOfHash(h)].AppendRecord(
                      spill_buf);
              !st.ok()) {
            w->state_->Cleanup();
            state_->Cleanup();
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
            w->state_->Cleanup();
            state_->Cleanup();
            return st;
          }
          if (Status st = layout.SerializeRow(ptr, &spill_buf); !st.ok()) {
            w->state_->Cleanup();
            state_->Cleanup();
            return st;
          }
          if (Status st =
                  state_->sink_partitions[PartitionOfHash(h)].AppendRecord(
                      spill_buf);
              !st.ok()) {
            w->state_->Cleanup();
            state_->Cleanup();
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
            w->state_->Cleanup();
            state_->Cleanup();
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

DistinctSource::DistinctSource(std::shared_ptr<DistinctState> state,
                               std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

Status DistinctSource::LoadNextPartition() {
  const RowLayout& layout = state_->layout;
  std::string jsonb_scratch;
  std::string spill_buf;

  while (!state_->pending_partitions.empty()) {
    if (state_->exec_ctx != nullptr) {
      if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    DistinctState::PendingPartition part =
        std::move(state_->pending_partitions.back());
    state_->pending_partitions.pop_back();

    state_->ht.Reset();
    state_->tuples->Reset();
    cursor_ = 0;

    // Hash every record inside this partition with an independent per-depth
    // seed (`depth + 1`) so hash collisions at the outer level spread evenly
    // across buckets and across child partitions if recursive splitting fires.
    const uint64_t seed = HashSeedForDepth(part.depth + 1);
    bool split_triggered = false;

    {
      SequentialSpillFile::Reader reader = part.file.NewReader();
      if (!reader.status().ok()) {
        return reader.status();
      }

      RowLayout::RowBuffer probe_buf;
      size_t records_read = 0;

      while (reader.Valid()) {
        if ((records_read % kCancelCheckStride) == 0 &&
            state_->exec_ctx != nullptr) {
          if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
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
        const uint64_t* found = state_->ht.Find(h, [&](uint64_t existing_id) {
          return layout.EqualCompactRows(state_->tuples->RowPtr(existing_id),
                                         probe_buf.Data());
        });

        if (found != nullptr) {
          reader.Next();
          continue;
        }

        // Recursive skew guard: if this partition still exceeds `work_mem`
        // (and holds > 1 unique row so a single oversized row does not cascade
        // needlessly through all depths), split buffered unique rows plus the
        // remaining unread stream into 16 deeper child partitions.
        const uint64_t growth_bytes = state_->ht.NextGrowthBytes();
        if (state_->tuples->RowCount() > 1 &&
            part.depth < DistinctState::kMaxPartitionDepth &&
            state_->tracker.ShouldSpill(growth_bytes)) {
          std::vector<SequentialSpillFile> children;
          children.reserve(DistinctState::kNumPartitions);
          for (size_t c = 0; c < DistinctState::kNumPartitions; ++c) {
            children.emplace_back(
                state_->spill_dir,
                fmt::format("distinct_d{}_p{}", part.depth + 1, c));
          }

          // 1. Spill all already-buffered unique rows from `state_->tuples`.
          for (uint64_t row_id = 0; row_id < state_->tuples->RowCount();
               ++row_id) {
            if ((row_id % kCancelCheckStride) == 0 &&
                state_->exec_ctx != nullptr) {
              if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
                return st;
              }
            }
            const uint8_t* row_ptr = state_->tuples->RowPtr(row_id);
            const uint64_t rh =
                layout.HashCompactRow(row_ptr, seed, &jsonb_scratch);
            if (Status st = layout.SerializeRow(row_ptr, &spill_buf);
                !st.ok()) {
              return st;
            }
            if (Status st =
                    children[PartitionOfHash(rh)].AppendRecord(spill_buf);
                !st.ok()) {
              return st;
            }
          }

          // 2. Spill the current triggering record (`raw_rec`, hash `h`).
          if (Status st = children[PartitionOfHash(h)].AppendRecord(raw_rec);
              !st.ok()) {
            return st;
          }
          reader.Next();

          // 3. Stream all remaining unread records from `reader` straight into
          // child partitions without re-serializing.
          size_t stream_count = 0;
          while (reader.Valid()) {
            if ((stream_count % kCancelCheckStride) == 0 &&
                state_->exec_ctx != nullptr) {
              if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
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
            if (Status st =
                    children[PartitionOfHash(nh)].AppendRecord(next_rec);
                !st.ok()) {
              return st;
            }
            reader.Next();
          }
          if (!reader.status().ok()) {
            return reader.status();
          }

          state_->ht.Reset();
          state_->tuples->Reset();

          for (SequentialSpillFile& child : children) {
            if (child.RecordCount() == 0) {
              child.Reset();
              continue;
            }
            if (Status st = child.Flush(); !st.ok()) {
              return st;
            }
            state_->tracker.RecordSpill(child.TotalDiskBytes(), 1);
            state_->pending_partitions.push_back(
                DistinctState::PendingPartition{std::move(child),
                                                part.depth + 1});
          }

          split_triggered = true;
          break;
        }

        auto id_res = state_->tuples->AppendSerializedRow(raw_rec);
        if (!id_res.ok()) {
          return id_res.status();
        }
        (void)state_->ht.InsertUnique(h, id_res.value());

        reader.Next();
      }

      if (!split_triggered && !reader.status().ok()) {
        return reader.status();
      }
    }

    // Reader is closed; unlink the consumed parent partition immediately.
    part.file.Reset();

    if (split_triggered) {
      continue;
    }

    // Partition fit in memory; release its hash table before streaming rows.
    state_->ht.Reset();
    state_->ReportTelemetry();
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

}  // namespace rocksql
