// =============================================================================
// execution/operators/set_op.cpp — Partitioned Grace-Hash INTERSECT & EXCEPT
// =============================================================================
//
// Implements `SetOpState`, `SetOpSink`, and `SetOpSource` for `INTERSECT`,
// `INTERSECT ALL`, `EXCEPT`, and `EXCEPT ALL`:
//   - Fast in-memory path: left sink deduplicates/counts rows in compact
//     `TupleDataCollection` + `LinearProbingHashTable` using PostgreSQL
//     `IS NOT DISTINCT FROM` hashing and equality (`NULL == NULL`, `-0.0 ==
//     +0.0`, `NaN == NaN`, canonical `INTERVAL`/`JSONB`); right sink probes
//     `ht` (ignoring absent keys immediately) and increments `right_counts`.
//   - Spill path (16-way Partitioned Grace Hash): when left side exceeds
//     `work_mem`, flushes compacted `[INT8 multiplicity, row_cols...]` records
//     into a single-FD `PartitionedSpillWriter` shared across depth-0 left and
//     right partitions (1 OS fd total) and drops RAM; right sink streams only
//     into partitions where `left_partitions.RecordCount(p) > 0`.
//   - Streaming `SetOpSource`: processes one partition at a time (recursively
//     re-partitioning skewed partitions into a single shared child
//     `SpillBackingFile` up to `kMaxPartitionDepth` with fresh per-depth
//     seeds), drops consumed partition handles eagerly, and emits surviving
//     rows across `kStandardVectorSize` chunks (handling `emit_count > 1024`).
// =============================================================================

#include "execution/operators/window_setop_operators.hpp"
#include "execution/spill_partition_set.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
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
  return SpillPartitionOfHash(hash, SetOpState::kNumPartitions);
}

[[nodiscard]] constexpr bool IsSetOpAll(SetOpKind op) noexcept {
  return op == SetOpKind::INTERSECT_ALL || op == SetOpKind::EXCEPT_ALL;
}

[[nodiscard]] constexpr bool IsSetOpIntersect(SetOpKind op) noexcept {
  return op == SetOpKind::INTERSECT || op == SetOpKind::INTERSECT_ALL;
}

// Computes how many copies of entry `id` survive for the configured `SetOpKind`.
[[nodiscard]] inline int64_t ComputeEmitCopies(SetOpKind op, int64_t left_cnt,
                                               int64_t right_cnt) noexcept {
  switch (op) {
    case SetOpKind::INTERSECT:
      return (left_cnt > 0 && right_cnt > 0) ? 1 : 0;
    case SetOpKind::INTERSECT_ALL:
      return std::min(left_cnt, right_cnt);
    case SetOpKind::EXCEPT:
      return (left_cnt > 0 && right_cnt == 0) ? 1 : 0;
    case SetOpKind::EXCEPT_ALL:
      return std::max<int64_t>(0, left_cnt - right_cnt);
    default:
      return 0;
  }
}

// Builds `[INT8, output_types...]` spill layout storing compacted multiplicity
// alongside the full row payload.
std::vector<LogicalType> MakeSpillTypes(
    const std::vector<LogicalType>& output_types) {
  std::vector<LogicalType> types;
  types.reserve(1 + output_types.size());
  types.push_back(LogicalType{TypeId::INT8});
  for (const LogicalType& t : output_types) {
    types.push_back(t);
  }
  return types;
}

// Flushes all currently resident `(left_counts[id], left_tuples[id])` rows into
// a 16-partition `PartitionedSpillWriter` using `seed`, freeing in-memory
// state.
Status SpillResidentLeftToPartitions(SetOpState* state,
                                     PartitionedSpillWriter* dst_partitions,
                                     uint64_t seed, std::string* jsonb_scratch,
                                     std::string* spill_buf) {
  const uint64_t row_count =
      (state->left_tuples != nullptr) ? state->left_tuples->RowCount() : 0;
  if (row_count == 0) {
    state->ResetActiveInMemory();
    return Status::Ok();
  }

  DataChunk batch;
  batch.Initialize(state->row_layout.types(), kStandardVectorSize);

  std::vector<Vector> spill_vecs;
  spill_vecs.reserve(1 + state->row_layout.column_count());

  uint64_t cursor = 0;
  while (cursor < row_count) {
    if (state->exec_ctx != nullptr) {
      if (Status st = state->exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    batch.Reset();
    const size_t take = static_cast<size_t>(
        std::min<uint64_t>(kStandardVectorSize, row_count - cursor));
    state->left_tuples->GatherRangeToChunk(
        cursor, take, 0, state->row_layout.column_count(), &batch);

    spill_vecs.clear();
    spill_vecs.emplace_back(Value::MakeInt8(1));
    for (size_t c = 0; c < state->row_layout.column_count(); ++c) {
      spill_vecs.push_back(batch.data(c));
    }

    for (size_t r = 0; r < take; ++r) {
      const uint64_t id = cursor + r;
      spill_vecs[0].GetData<int64_t>()[0] = state->left_counts[id];

      const uint64_t h = state->row_layout.HashVectorTuple(batch.columns(), r,
                                                           seed, jsonb_scratch);
      if (Status st = state->spill_layout.SerializeVectorTuple(spill_vecs, r,
                                                               spill_buf);
          !st.ok()) {
        return st;
      }
      const size_t p = PartitionOfHash(h);
      if (Status st = dst_partitions->AppendRecord(p, *spill_buf); !st.ok()) {
        return st;
      }
    }

    // Drop shared buffer handles so `batch.Reset()` reuses buffers in place.
    spill_vecs.clear();
    cursor += take;
  }

  state->ResetActiveInMemory();
  return Status::Ok();
}

}  // namespace

// =============================================================================
// SetOpState
// =============================================================================

SetOpState::SetOpState(SetOpKind set_op, std::vector<LogicalType> out_types,
                       const ExecContext* ctx,
                       detail::PipelineTelemetryTable* tel,
                       const PhysicalPlanNode* node)
    : tracker(MakeOperatorPool(
          ctx,
          (ctx != nullptr) ? ctx->config.work_mem_bytes : kDefaultWorkMemBytes,
          ((ctx != nullptr) ? ctx->config.work_mem_bytes
                            : kDefaultWorkMemBytes) > 0)),
      spill_scratch_pool(MakeOperatorPool(ctx, /*work_mem_bytes=*/0,
                                          /*is_spillable=*/false)),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      spill_dir((ctx != nullptr)
                    ? std::string(ctx->config.effective_spill_dir())
                    : std::string{}),
      op(set_op),
      output_types(std::move(out_types)),
      row_layout(output_types),
      spill_layout(MakeSpillTypes(output_types)),
      left_tuples(std::make_unique<TupleDataCollection>(row_layout, &tracker)),
      ht(&tracker) {}

SetOpState::~SetOpState() noexcept {
  Cleanup();
}

void SetOpState::SyncCountVecTrackedBytes() noexcept {
  const uint64_t desired = (static_cast<uint64_t>(left_counts.capacity()) +
                            static_cast<uint64_t>(right_counts.capacity())) *
                           sizeof(int64_t);
  if (desired > tracked_count_vec_bytes) {
    tracker.Reserve(desired - tracked_count_vec_bytes);
    tracked_count_vec_bytes = desired;
  } else if (desired < tracked_count_vec_bytes) {
    tracker.Release(tracked_count_vec_bytes - desired);
    tracked_count_vec_bytes = desired;
  }
}

void SetOpState::ResetActiveInMemory() noexcept {
  ht.Reset();
  if (left_tuples != nullptr) {
    left_tuples->Reset();
  }
  std::vector<int64_t>{}.swap(left_counts);
  std::vector<int64_t>{}.swap(right_counts);
  SyncCountVecTrackedBytes();
}

void SetOpState::ReportTelemetry() noexcept {
  ReportSpillTelemetry(telemetry, plan_node, tracker, &reported_spilled_bytes,
                       &reported_spill_runs,
                       &reported_spilled_uncompressed_bytes);
}

void SetOpState::Cleanup() noexcept {
  ResetActiveInMemory();

  left_partitions.Reset();
  right_partitions.Reset();
  depth0_spill_file.reset();

  for (PendingPartition& p : pending_partitions) {
    p.left_part.Reset();
    p.right_part.Reset();
  }
  pending_partitions.clear();

  ReportTelemetry();
  closed = true;
}

// =============================================================================
// SetOpSink
// =============================================================================

SetOpSink::SetOpSink(std::shared_ptr<SetOpState> state, bool is_right,
                     const ExecContext* exec_ctx)
    : state_(std::move(state)), is_right_(is_right), exec_ctx_(exec_ctx) {
  if (state_ != nullptr && state_->exec_ctx == nullptr &&
      exec_ctx_ != nullptr) {
    state_->exec_ctx = exec_ctx_;
  }
}

Result<SinkResult> SetOpSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SetOpSink::Consume called with null state");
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

  const uint64_t seed0 = HashSeedForDepth(0);
  const bool is_all = IsSetOpAll(state_->op);
  std::string jsonb_scratch;
  std::string spill_buf;

  // --- Right Branch ----------------------------------------------------------
  if (is_right_) {
    if (!state_->spilled) {
      if (state_->left_tuples->RowCount() == 0) {
        // Left side is completely empty: neither INTERSECT nor EXCEPT can emit.
        return SinkResult::FINISHED;
      }

      for (size_t r = 0; r < row_count; ++r) {
        const uint64_t h = state_->row_layout.HashVectorTuple(
            chunk.columns(), r, seed0, &jsonb_scratch);
        const uint64_t* found = state_->ht.Find(h, [&](uint64_t existing_id) {
          return state_->row_layout.EqualCompactRowRangeToVectors(
              state_->left_tuples->RowPtr(existing_id), 0, chunk.columns(), r);
        });
        if (found == nullptr) {
          continue;
        }
        const size_t id = static_cast<size_t>(*found);
        if (is_all) {
          state_->right_counts[id] += 1;
        } else {
          state_->right_counts[id] = 1;
        }
      }
      return SinkResult::NEED_MORE_INPUT;
    }

    // Spilled right branch: stream rows into `right_partitions` ONLY when
    // `left_partitions.RecordCount(p) > 0` (empty left partition never emits),
    // sharing depth-0's single `SpillBackingFile` with `left_partitions`.
    if (state_->right_partitions.NumPartitions() == 0) {
      if (state_->depth0_spill_file == nullptr) {
        state_->depth0_spill_file = std::make_shared<SpillBackingFile>(
            state_->spill_dir, "setop_d0",
            SpillEngineForExec(state_->exec_ctx));
      }
      state_->right_partitions.Init(
          SetOpState::kNumPartitions, state_->spill_dir, "setop_r_d0",
          SpillCompressionForExec(state_->exec_ctx),
          SpillEngineForExec(state_->exec_ctx), &state_->spill_scratch_pool,
          state_->depth0_spill_file);
    }

    std::vector<Vector> spill_vecs;
    spill_vecs.reserve(1 + chunk.column_count());
    spill_vecs.emplace_back(Value::MakeInt8(1));
    for (size_t c = 0; c < chunk.column_count(); ++c) {
      spill_vecs.push_back(chunk.data(c));
    }

    for (size_t r = 0; r < row_count; ++r) {
      const uint64_t h = state_->row_layout.HashVectorTuple(
          chunk.columns(), r, seed0, &jsonb_scratch);
      const size_t p = PartitionOfHash(h);
      if (state_->left_partitions.RecordCount(p) == 0) {
        continue;
      }
      if (Status st = state_->spill_layout.SerializeVectorTuple(spill_vecs, r,
                                                                &spill_buf);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      if (Status st = state_->right_partitions.AppendRecord(p, spill_buf);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
    }
    return SinkResult::NEED_MORE_INPUT;
  }

  // --- Left Branch -----------------------------------------------------------
  std::vector<Vector> spill_vecs;
  auto ensure_spill_vecs = [&]() {
    if (!spill_vecs.empty()) {
      return;
    }
    spill_vecs.reserve(1 + chunk.column_count());
    spill_vecs.emplace_back(Value::MakeInt8(1));
    for (size_t c = 0; c < chunk.column_count(); ++c) {
      spill_vecs.push_back(chunk.data(c));
    }
  };

  auto trigger_left_spill = [&]() -> Status {
    if (state_->depth0_spill_file == nullptr) {
      state_->depth0_spill_file = std::make_shared<SpillBackingFile>(
          state_->spill_dir, "setop_d0", SpillEngineForExec(state_->exec_ctx));
    }
    state_->left_partitions.Init(
        SetOpState::kNumPartitions, state_->spill_dir, "setop_l_d0",
        SpillCompressionForExec(state_->exec_ctx),
        SpillEngineForExec(state_->exec_ctx), &state_->spill_scratch_pool,
        state_->depth0_spill_file);
    state_->spilled = true;
    return SpillResidentLeftToPartitions(state_.get(), &state_->left_partitions,
                                         seed0, &jsonb_scratch, &spill_buf);
  };

  for (size_t r = 0; r < row_count; ++r) {
    const uint64_t h = state_->row_layout.HashVectorTuple(
        chunk.columns(), r, seed0, &jsonb_scratch);

    if (state_->spilled) {
      ensure_spill_vecs();
      if (Status st = state_->spill_layout.SerializeVectorTuple(spill_vecs, r,
                                                                &spill_buf);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      const size_t p = PartitionOfHash(h);
      if (Status st = state_->left_partitions.AppendRecord(p, spill_buf);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      continue;
    }

    const uint64_t* found = state_->ht.Find(h, [&](uint64_t existing_id) {
      return state_->row_layout.EqualCompactRowRangeToVectors(
          state_->left_tuples->RowPtr(existing_id), 0, chunk.columns(), r);
    });
    if (found != nullptr) {
      if (is_all) {
        state_->left_counts[static_cast<size_t>(*found)] += 1;
      }
      continue;
    }

    const uint64_t count_growth =
        (state_->left_counts.size() == state_->left_counts.capacity())
            ? std::max<uint64_t>(state_->left_counts.capacity(), 1) *
                  sizeof(int64_t) * 2
            : 0;
    if (!state_->spill_dir.empty() && state_->left_tuples->RowCount() > 0 &&
        state_->tracker.ShouldSpill(state_->ht.NextGrowthBytes() +
                                    count_growth)) {
      if (Status st = trigger_left_spill(); !st.ok()) {
        state_->Cleanup();
        return st;
      }
      ensure_spill_vecs();
      if (Status st = state_->spill_layout.SerializeVectorTuple(spill_vecs, r,
                                                                &spill_buf);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      const size_t p = PartitionOfHash(h);
      if (Status st = state_->left_partitions.AppendRecord(p, spill_buf);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      continue;
    }

    const uint64_t new_id =
        state_->left_tuples->AppendRowFromVectors(chunk.columns(), r);
    state_->left_counts.push_back(1);
    state_->right_counts.push_back(0);
    state_->SyncCountVecTrackedBytes();
    (void)state_->ht.InsertUnique(h, new_id);

    if (!state_->spill_dir.empty() && state_->tracker.ShouldSpill()) {
      if (Status st = trigger_left_spill(); !st.ok()) {
        state_->Cleanup();
        return st;
      }
    }
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status SetOpSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SetOpSink::Finalize called with null state");
  }

  if (!is_right_) {
    // Left sink finished: idempotently flush and record left spill partitions
    // and reclaim write buffers immediately, keeping `left_partitions` intact
    // so right sink can inspect `RecordCount(p)` and right `Finalize()` can
    // take handles without double-recording left spill bytes.
    if (state_->spilled && state_->left_partitions.NumPartitions() > 0) {
      if (Status st =
              state_->left_partitions.FlushAllAndRecord(&state_->tracker);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      state_->left_partitions.ReleaseWriteBuffers();
    }
    return Status::Ok();
  }

  if (state_->finalized) {
    return Status::Ok();
  }

  // Right sink finished: drop hash table in memory (no more probes) or enqueue
  // spilled partition pairs for streaming evaluation in `SetOpSource`.
  if (!state_->spilled) {
    state_->ht.Reset();
    uint64_t exact_rows = 0;
    const uint64_t resident =
        (state_->left_tuples != nullptr) ? state_->left_tuples->RowCount() : 0;
    for (uint64_t i = 0; i < resident; ++i) {
      const int64_t copies = ComputeEmitCopies(
          state_->op, state_->left_counts[i], state_->right_counts[i]);
      if (copies > 0) {
        exact_rows += static_cast<uint64_t>(copies);
      }
    }
    state_->in_mem_actual_rows = exact_rows;
  } else {
    // Idempotent flush+record ensures left bytes are never double-counted
    // while right bytes are flushed and recorded once before dropping write
    // buffers and handing off `SpillPartitionHandle` pairs.
    if (state_->left_partitions.NumPartitions() > 0) {
      if (Status st =
              state_->left_partitions.FlushAllAndRecord(&state_->tracker);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      state_->left_partitions.ReleaseWriteBuffers();
    }
    if (state_->right_partitions.NumPartitions() > 0) {
      if (Status st =
              state_->right_partitions.FlushAllAndRecord(&state_->tracker);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      state_->right_partitions.ReleaseWriteBuffers();
    }

    const bool is_intersect = IsSetOpIntersect(state_->op);
    for (size_t p = 0; p < state_->left_partitions.NumPartitions(); ++p) {
      SpillPartitionHandle lh = state_->left_partitions.TakePartition(p);
      SpillPartitionHandle rh = (p < state_->right_partitions.NumPartitions())
                                    ? state_->right_partitions.TakePartition(p)
                                    : SpillPartitionHandle{};
      if (lh.Empty()) {
        lh.Reset();
        rh.Reset();
        continue;
      }
      if (rh.Empty() && is_intersect) {
        // Empty right partition yields 0 INTERSECT matches: drop left early.
        lh.Reset();
        continue;
      }

      state_->pending_partitions.push_back(SetOpState::PendingPartition{
          std::move(lh),
          std::move(rh),
          /*depth=*/0,
      });
    }
    state_->left_partitions.Reset();
    state_->right_partitions.Reset();
    state_->depth0_spill_file.reset();
  }

  state_->ReportTelemetry();
  state_->finalized = true;
  return Status::Ok();
}

// =============================================================================
// SetOpSource
// =============================================================================

SetOpSource::SetOpSource(std::shared_ptr<SetOpState> state,
                         std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

Status SetOpSource::LoadNextPartition() {
  const bool is_all = IsSetOpAll(state_->op);
  const bool is_intersect = IsSetOpIntersect(state_->op);
  const size_t ncols = state_->row_layout.column_count();

  DataChunk batch;
  batch.Initialize(state_->spill_layout.types(), kStandardVectorSize);

  std::string jsonb_scratch;
  std::string spill_buf;

  while (!state_->pending_partitions.empty()) {
    if (state_->exec_ctx != nullptr) {
      if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    SetOpState::PendingPartition part =
        std::move(state_->pending_partitions.back());
    state_->pending_partitions.pop_back();

    state_->ResetActiveInMemory();
    emit_row_idx_ = 0;
    emit_copies_remaining_ = 0;

    const uint64_t seed = HashSeedForDepth(part.depth + 1);
    bool re_partitioned = false;
    PartitionedSpillWriter child_left;
    PartitionedSpillWriter child_right;

    auto start_repartition = [&]() -> Status {
      const SpillCompressionCodec compress =
          SpillCompressionForExec(state_->exec_ctx);
      SpillEngine* engine = SpillEngineForExec(state_->exec_ctx);
      // Share ONE `SpillBackingFile` across `child_left` and `child_right`
      // (1 OS fd per recursive split instead of 32 fds).
      auto child_backing = std::make_shared<SpillBackingFile>(
          state_->spill_dir, fmt::format("setop_d{}", part.depth + 1), engine);
      child_left.Init(SetOpState::kNumPartitions, state_->spill_dir,
                      fmt::format("setop_l_d{}", part.depth + 1), compress,
                      engine, &state_->spill_scratch_pool, child_backing);
      child_right.Init(SetOpState::kNumPartitions, state_->spill_dir,
                       fmt::format("setop_r_d{}", part.depth + 1), compress,
                       engine, &state_->spill_scratch_pool, child_backing);
      re_partitioned = true;
      return SpillResidentLeftToPartitions(state_.get(), &child_left, seed,
                                           &jsonb_scratch, &spill_buf);
    };

    // 1. Load left partition handle into `left_tuples + ht + left_counts`
    //    (recursively re-partitioning if `work_mem` is exceeded with >1 key).
    {
      SpillPartitionHandle::Reader lreader =
          part.left_part.NewReader(&state_->spill_scratch_pool);
      if (!lreader.status().ok()) {
        return lreader.status();
      }

      size_t records_seen = 0;
      while (lreader.Valid()) {
        if ((records_seen % kCancelCheckStride) == 0 &&
            state_->exec_ctx != nullptr) {
          if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
            return st;
          }
        }

        batch.Reset();
        size_t batch_rows = 0;
        while (lreader.Valid() && batch_rows < kStandardVectorSize) {
          if (Status st = state_->spill_layout.DeserializeRowToChunkAt(
                  lreader.Payload(), 0, state_->spill_layout.column_count(),
                  &batch, batch_rows, 0);
              !st.ok()) {
            return st;
          }
          ++batch_rows;
          ++records_seen;
          lreader.Next();
        }
        if (!lreader.status().ok()) {
          return lreader.status();
        }
        batch.SetCardinality(batch_rows);

        const std::span<const Vector> row_span =
            batch.columns().subspan(1, ncols);

        for (size_t r = 0; r < batch_rows; ++r) {
          const int64_t mult = batch.data(0).GetInt8(r);
          const uint64_t h = state_->row_layout.HashVectorTuple(
              row_span, r, seed, &jsonb_scratch);

          if (re_partitioned) {
            if (Status st = state_->spill_layout.SerializeVectorTuple(
                    batch.columns(), r, &spill_buf);
                !st.ok()) {
              return st;
            }
            if (Status st =
                    child_left.AppendRecord(PartitionOfHash(h), spill_buf);
                !st.ok()) {
              return st;
            }
            continue;
          }

          const uint64_t* found = state_->ht.Find(h, [&](uint64_t existing_id) {
            return state_->row_layout.EqualCompactRowRangeToVectors(
                state_->left_tuples->RowPtr(existing_id), 0, row_span, r);
          });
          if (found != nullptr) {
            if (is_all) {
              state_->left_counts[static_cast<size_t>(*found)] += mult;
            }
            continue;
          }

          if (state_->left_tuples->RowCount() > 1 &&
              part.depth < SetOpState::kMaxPartitionDepth &&
              state_->tracker.ShouldSpill(state_->ht.NextGrowthBytes())) {
            if (Status st = start_repartition(); !st.ok()) {
              return st;
            }
            if (Status st = state_->spill_layout.SerializeVectorTuple(
                    batch.columns(), r, &spill_buf);
                !st.ok()) {
              return st;
            }
            if (Status st =
                    child_left.AppendRecord(PartitionOfHash(h), spill_buf);
                !st.ok()) {
              return st;
            }
            continue;
          }

          const uint64_t new_id =
              state_->left_tuples->AppendRowFromVectors(row_span, r);
          state_->left_counts.push_back(is_all ? mult : 1);
          state_->right_counts.push_back(0);
          state_->SyncCountVecTrackedBytes();
          (void)state_->ht.InsertUnique(h, new_id);
        }
      }
    }

    // Release consumed left partition handle eagerly.
    part.left_part.Reset();

    // 2. If re-partitioned, split `part.right_part` with the exact same `seed`,
    //    flush+record surviving child pairs at `depth + 1`, drop writers, and
    //    continue.
    if (re_partitioned) {
      if (!part.right_part.Empty()) {
        SpillPartitionHandle::Reader rreader =
            part.right_part.NewReader(&state_->spill_scratch_pool);
        if (!rreader.status().ok()) {
          return rreader.status();
        }
        size_t r_seen = 0;
        while (rreader.Valid()) {
          if ((r_seen % kCancelCheckStride) == 0 &&
              state_->exec_ctx != nullptr) {
            if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
              return st;
            }
          }
          batch.Reset();
          size_t batch_rows = 0;
          while (rreader.Valid() && batch_rows < kStandardVectorSize) {
            if (Status st = state_->spill_layout.DeserializeRowToChunkAt(
                    rreader.Payload(), 0, state_->spill_layout.column_count(),
                    &batch, batch_rows, 0);
                !st.ok()) {
              return st;
            }
            ++batch_rows;
            ++r_seen;
            rreader.Next();
          }
          if (!rreader.status().ok()) {
            return rreader.status();
          }
          batch.SetCardinality(batch_rows);
          const std::span<const Vector> row_span =
              batch.columns().subspan(1, ncols);
          for (size_t r = 0; r < batch_rows; ++r) {
            const uint64_t h = state_->row_layout.HashVectorTuple(
                row_span, r, seed, &jsonb_scratch);
            const size_t p = PartitionOfHash(h);
            if (child_left.RecordCount(p) == 0) {
              continue;
            }
            if (Status st = state_->spill_layout.SerializeVectorTuple(
                    batch.columns(), r, &spill_buf);
                !st.ok()) {
              return st;
            }
            if (Status st = child_right.AppendRecord(p, spill_buf); !st.ok()) {
              return st;
            }
          }
        }
      }
      part.right_part.Reset();

      for (size_t p = 0; p < SetOpState::kNumPartitions; ++p) {
        if (child_left.RecordCount(p) == 0) {
          continue;
        }
        const bool has_right = (child_right.RecordCount(p) > 0);
        if (!has_right && is_intersect) {
          // Pruned empty-right INTERSECT partition: skip flushing & recording.
          continue;
        }
        if (Status st = child_left.FlushPartitionAndRecord(p, &state_->tracker);
            !st.ok()) {
          return st;
        }
        if (has_right) {
          if (Status st =
                  child_right.FlushPartitionAndRecord(p, &state_->tracker);
              !st.ok()) {
            return st;
          }
        }
        SpillPartitionHandle lh = child_left.TakePartition(p);
        SpillPartitionHandle rh =
            has_right ? child_right.TakePartition(p) : SpillPartitionHandle{};
        state_->pending_partitions.push_back(SetOpState::PendingPartition{
            std::move(lh),
            std::move(rh),
            part.depth + 1,
        });
      }
      child_left.Reset();
      child_right.Reset();
      state_->ReportTelemetry();
      continue;
    }

    // 3. Probe resident left hash table with `part.right_part`, then release
    //    `right_part` and `ht` RAM immediately.
    if (!part.right_part.Empty()) {
      SpillPartitionHandle::Reader rreader =
          part.right_part.NewReader(&state_->spill_scratch_pool);
      if (!rreader.status().ok()) {
        return rreader.status();
      }
      size_t r_seen = 0;
      while (rreader.Valid()) {
        if ((r_seen % kCancelCheckStride) == 0 && state_->exec_ctx != nullptr) {
          if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
            return st;
          }
        }
        batch.Reset();
        size_t batch_rows = 0;
        while (rreader.Valid() && batch_rows < kStandardVectorSize) {
          if (Status st = state_->spill_layout.DeserializeRowToChunkAt(
                  rreader.Payload(), 0, state_->spill_layout.column_count(),
                  &batch, batch_rows, 0);
              !st.ok()) {
            return st;
          }
          ++batch_rows;
          ++r_seen;
          rreader.Next();
        }
        if (!rreader.status().ok()) {
          return rreader.status();
        }
        batch.SetCardinality(batch_rows);
        const std::span<const Vector> row_span =
            batch.columns().subspan(1, ncols);
        for (size_t r = 0; r < batch_rows; ++r) {
          const int64_t mult = batch.data(0).GetInt8(r);
          const uint64_t h = state_->row_layout.HashVectorTuple(
              row_span, r, seed, &jsonb_scratch);
          const uint64_t* found = state_->ht.Find(h, [&](uint64_t existing_id) {
            return state_->row_layout.EqualCompactRowRangeToVectors(
                state_->left_tuples->RowPtr(existing_id), 0, row_span, r);
          });
          if (found == nullptr) {
            continue;
          }
          const size_t id = static_cast<size_t>(*found);
          if (is_all) {
            state_->right_counts[id] += mult;
          } else {
            state_->right_counts[id] = 1;
          }
        }
      }
    }
    part.right_part.Reset();
    state_->ht.Reset();
    state_->ReportTelemetry();

    if (state_->left_tuples->RowCount() > 0) {
      return Status::Ok();
    }
  }

  return Status::Ok();
}

Result<SourceResult> SetOpSource::GetData(DataChunk* chunk) {
  if (state_ == nullptr || !state_->finalized) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SetOpSource::GetData called with unfinalized state");
  }
  if (chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "SetOpSource::GetData called with null chunk");
  }

  chunk->Reset();
  if (state_->closed) {
    return SourceResult::FINISHED;
  }

  const size_t ncols = state_->row_layout.column_count();
  size_t out_rows = 0;

  while (out_rows < kStandardVectorSize) {
    if (state_->exec_ctx != nullptr) {
      if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
        state_->Cleanup();
        return st;
      }
    }

    // Drain any remaining duplicate copies of the current row first.
    if (emit_copies_remaining_ > 0) {
      const uint8_t* row_ptr = state_->left_tuples->RowPtr(emit_row_idx_);
      while (emit_copies_remaining_ > 0 && out_rows < kStandardVectorSize) {
        state_->row_layout.WriteCompactRowToChunkAt(row_ptr, 0, ncols, chunk,
                                                    out_rows, 0);
        ++out_rows;
        --emit_copies_remaining_;
      }
      if (emit_copies_remaining_ == 0) {
        ++emit_row_idx_;
      }
      continue;
    }

    const uint64_t resident =
        (state_->left_tuples != nullptr) ? state_->left_tuples->RowCount() : 0;

    // Advance `emit_row_idx_` to the next surviving row in the current batch.
    while (emit_row_idx_ < resident) {
      const int64_t copies =
          ComputeEmitCopies(state_->op, state_->left_counts[emit_row_idx_],
                            state_->right_counts[emit_row_idx_]);
      if (copies > 0) {
        emit_copies_remaining_ = copies;
        break;
      }
      ++emit_row_idx_;
    }

    if (emit_copies_remaining_ > 0) {
      continue;
    }

    // Current in-memory batch is exhausted: load next spilled partition if any.
    state_->ResetActiveInMemory();
    emit_row_idx_ = 0;

    if (state_->pending_partitions.empty()) {
      break;
    }

    if (Status st = LoadNextPartition(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  if (out_rows == 0) {
    state_->Cleanup();
    return SourceResult::FINISHED;
  }

  chunk->SetCardinality(out_rows);
  return SourceResult::HAVE_MORE_OUTPUT;
}

void SetOpSource::Close() noexcept {
  if (state_ != nullptr) {
    state_->Cleanup();
  }
}

}  // namespace rocksql
