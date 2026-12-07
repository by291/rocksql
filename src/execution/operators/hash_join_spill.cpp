// =============================================================================
// execution/operators/hash_join_spill.cpp — Grace-Hash Spill State Machine
// =============================================================================
//
// Implements the spilled Grace-Hash Join partition-pair state machine and
// concurrent spilled partition-pair drain workers:
//   - `HashJoinState::EnsureProbePartitionsInitialized`: lazy initialization
//     of 16 depth-0 probe `TempBlockStream` partitions backed by
//     `TempBlockManagerForExec`.
//   - `HashJoinState::PrepareSpilledPairs`: flushes probe partitions, pairs
//     non-empty build/probe partitions while pruning provably empty pairs, and
//     initializes `spilled_probe_chunk`.
//   - `HashJoinState::NextSpilledOutputChunk`: drives one partition pair at a
//     time with O(1)-RAM empty-build / empty-probe fast paths, recursive skew
//     splitting (`depth < kMaxPartitionDepth`, `build_ht.Size() > 1`),
//     unmatched build row emission, and `null_key_build_file` streaming.
//   - `SpilledHashJoinDrainWorkerOp` (via `MakeSpilledHashJoinDrainWorker`):
//     work-stealing parallel drain workers over `parent_->pending_pairs`.
// =============================================================================

#include "execution/operators/hash_join_internal.hpp"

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

using hash_join_detail::CloneJoinWorkerMetadata;
using hash_join_detail::HashSeedForDepth;
using hash_join_detail::kCancelCheckStride;
using hash_join_detail::LinkBuildRowInHt;
using hash_join_detail::PartitionOfHash;
using hash_join_detail::StreamUnmatchedSpillBuildBatch;

// =============================================================================
// HashJoinState Grace-Hash Spill Methods
// =============================================================================

void HashJoinState::EnsureProbePartitionsInitialized() {
  if (!probe_partitions.empty()) {
    return;
  }

  InitSpillPartitionFiles(&probe_partitions, spill_dir, "hj_p", /*depth=*/0,
                          kNumPartitions, SpillCompressionForExec(exec_ctx),
                          TempBlockManagerForExec(exec_ctx));
}

Status HashJoinState::PrepareSpilledPairs() {
  if (pairs_prepared) {
    return Status::Ok();
  }

  if (Status st = FlushAndRecordSpillPartitions(&probe_partitions, &tracker);
      !st.ok()) {
    return st;
  }

  const size_t part_count = build_partitions.size();
  for (size_t p = 0; p < part_count; ++p) {
    TempBlockStream& bf = build_partitions[p];
    TempBlockStream pf;
    if (p < probe_partitions.size()) {
      pf = std::move(probe_partitions[p]);
    }

    const bool has_build = (bf.RecordCount() > 0);
    const bool has_probe = (pf.RecordCount() > 0);

    if (!has_build && !(has_probe && PreservesUnmatchedProbe())) {
      bf.Reset();
      pf.Reset();
      continue;
    }

    if (!has_probe && !build_outer) {
      bf.Reset();
      pf.Reset();
      continue;
    }

    pending_pairs.push_back(PendingPair{std::move(bf), std::move(pf),
                                        /*depth=*/0});
  }

  build_partitions.clear();
  probe_partitions.clear();

  if (spilled_probe_chunk.capacity() == 0 && layouts_initialized) {
    spilled_probe_chunk.Initialize(probe_layout.types(), kStandardVectorSize);
  }
  InitResidualChunk();

  pairs_prepared = true;
  spill_phase = SpillPhase::LOAD_NEXT_PAIR;

  ReportTelemetry();
  return Status::Ok();
}

Result<SourceResult> HashJoinState::NextSpilledOutputChunk(DataChunk* output) {
  output->Reset();
  if (closed || spill_phase == SpillPhase::DONE) {
    return SourceResult::FINISHED;
  }

  if (!pairs_prepared) {
    if (Status st = PrepareSpilledPairs(); !st.ok()) {
      Cleanup();
      return st;
    }
  }

  const size_t k = key_types.size();
  const size_t build_cols = build_types.size();
  const size_t probe_cols = probe_types.size();
  const size_t build_offset = output_build_first ? 0 : probe_cols;
  const size_t probe_offset = output_build_first ? build_cols : 0;
  std::string jsonb_scratch;
  std::string spill_buf;

  while (true) {
    if (exec_ctx != nullptr) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        Cleanup();
        return st;
      }
    }

    switch (spill_phase) {
      case SpillPhase::UNINITIALIZED:
        spill_phase = SpillPhase::LOAD_NEXT_PAIR;
        break;

      case SpillPhase::LOAD_NEXT_PAIR: {
        active_build_reader = TempBlockStream::Reader{};
        active_probe_reader = TempBlockStream::Reader{};
        active_build_file.Reset();
        active_probe_file.Reset();
        ReleaseInMemoryBuild();
        ResetActiveProbeCursor();
        spilled_probe_batch_active = false;

        if (pending_pairs.empty()) {
          if (keep_open_on_empty_pairs) {
            return SourceResult::FINISHED;
          }
          if (build_outer && null_key_build_file.RecordCount() > 0) {
            null_key_build_reader = null_key_build_file.NewReader();
            if (!null_key_build_reader.status().ok()) {
              Status err = null_key_build_reader.status();
              Cleanup();
              return err;
            }
            spill_phase = SpillPhase::STREAM_NULL_KEY_BUILD;
            break;
          }
          Cleanup();
          return SourceResult::FINISHED;
        }

        PendingPair pair = std::move(pending_pairs.back());
        pending_pairs.pop_back();
        active_build_file = std::move(pair.build_file);
        active_probe_file = std::move(pair.probe_file);
        active_pair_depth = pair.depth;
        active_pair_seed = HashSeedForDepth(active_pair_depth + 1);

        // O(1)-RAM fast paths for empty-probe (`build_outer`) or empty-build
        // (`probe_outer` / `ANTI` / `MARK` / `SINGLE`) child partitions.
        if (active_probe_file.RecordCount() == 0) {
          active_probe_file.Reset();
          if (!build_outer) {
            active_build_file.Reset();
            break;
          }
          active_build_reader = active_build_file.NewReader();
          if (!active_build_reader.status().ok()) {
            Status err = active_build_reader.status();
            Cleanup();
            return err;
          }
          spill_phase = SpillPhase::STREAM_EMPTY_PROBE_BUILD;
          break;
        }

        if (active_build_file.RecordCount() == 0) {
          active_build_file.Reset();
          if (!PreservesUnmatchedProbe()) {
            active_probe_file.Reset();
            break;
          }
          active_probe_reader = active_probe_file.NewReader();
          if (!active_probe_reader.status().ok()) {
            Status err = active_probe_reader.status();
            Cleanup();
            return err;
          }
          spill_phase = SpillPhase::STREAM_EMPTY_BUILD_PROBE;
          break;
        }

        // Load `active_build_file` into `build_tuples` + `build_ht`, triggering
        // recursive Grace-Hash re-partitioning if `build_ht.Size() > 1` and
        // `work_mem` is exceeded (`depth < kMaxPartitionDepth`).
        bool split_triggered = false;
        {
          TempBlockStream::Reader b_reader = active_build_file.NewReader();
          if (!b_reader.status().ok()) {
            Status err = b_reader.status();
            Cleanup();
            return err;
          }

          size_t loaded_rows = 0;
          while (b_reader.Valid()) {
            if ((loaded_rows % kCancelCheckStride) == 0 &&
                exec_ctx != nullptr) {
              if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
                Cleanup();
                return st;
              }
            }
            ++loaded_rows;

            if (build_ht.Size() > 1 &&
                active_pair_depth < kMaxPartitionDepth &&
                tracker.ShouldSpill(build_ht.NextGrowthBytes() + 32)) {
              std::vector<TempBlockStream> child_builds;
              std::vector<TempBlockStream> child_probes;
              const SpillCompressionCodec compress =
                  SpillCompressionForExec(exec_ctx);
              TempBlockManager* tbm = TempBlockManagerForExec(exec_ctx);
              InitSpillPartitionFiles(&child_builds, spill_dir, "hj_b",
                                      active_pair_depth + 1, kNumPartitions,
                                      compress, tbm);
              InitSpillPartitionFiles(&child_probes, spill_dir, "hj_p",
                                      active_pair_depth + 1, kNumPartitions,
                                      compress, tbm);

              // 1. Re-partition already-loaded build rows.
              for (uint64_t r_id = 0; r_id < build_tuples->RowCount(); ++r_id) {
                if ((r_id % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
                  if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
                    Cleanup();
                    return st;
                  }
                }
                const uint8_t* ptr = build_tuples->RowPtr(r_id);
                const uint64_t h = build_layout.HashCompactRowRange(
                    ptr, 0, k, active_pair_seed, &jsonb_scratch);
                if (Status st = build_layout.SerializeRow(ptr, &spill_buf);
                    !st.ok()) {
                  Cleanup();
                  return st;
                }
                if (Status st = child_builds[PartitionOfHash(h)].AppendRecord(
                        spill_buf);
                    !st.ok()) {
                  Cleanup();
                  return st;
                }
              }

              // 2. Re-partition remaining unread build records directly.
              RowLayout::RowBuffer tmp_buf;
              size_t b_rem = 0;
              while (b_reader.Valid()) {
                if ((b_rem % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
                  if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
                    Cleanup();
                    return st;
                  }
                }
                ++b_rem;
                const std::string_view raw = b_reader.Payload();
                if (Status st =
                        build_layout.DeserializeRowToBuffer(raw, &tmp_buf);
                    !st.ok()) {
                  Cleanup();
                  return st;
                }
                const uint64_t h = build_layout.HashCompactRowRange(
                    tmp_buf.Data(), 0, k, active_pair_seed, &jsonb_scratch);
                if (Status st =
                        child_builds[PartitionOfHash(h)].AppendRecord(raw);
                    !st.ok()) {
                  Cleanup();
                  return st;
                }
                b_reader.Next();
              }
              if (!b_reader.status().ok()) {
                Status err = b_reader.status();
                Cleanup();
                return err;
              }

              // 3. Re-partition the entire matching `active_probe_file` with
              //    the exact same `active_pair_seed`.
              {
                TempBlockStream::Reader p_reader =
                    active_probe_file.NewReader();
                if (!p_reader.status().ok()) {
                  Status err = p_reader.status();
                  Cleanup();
                  return err;
                }
                RowLayout::RowBuffer p_buf;
                size_t p_rem = 0;
                while (p_reader.Valid()) {
                  if ((p_rem % kCancelCheckStride) == 0 &&
                      exec_ctx != nullptr) {
                    if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
                      Cleanup();
                      return st;
                    }
                  }
                  ++p_rem;
                  const std::string_view raw = p_reader.Payload();
                  if (Status st =
                          probe_layout.DeserializeRowToBuffer(raw, &p_buf);
                      !st.ok()) {
                    Cleanup();
                    return st;
                  }
                  const uint64_t h = probe_layout.HashCompactRowRange(
                      p_buf.Data(), 0, k, active_pair_seed, &jsonb_scratch);
                  if (Status st =
                          child_probes[PartitionOfHash(h)].AppendRecord(raw);
                      !st.ok()) {
                    Cleanup();
                    return st;
                  }
                  p_reader.Next();
                }
                if (!p_reader.status().ok()) {
                  Status err = p_reader.status();
                  Cleanup();
                  return err;
                }
              }

              ReleaseInMemoryBuild();

              // Flush and record ONLY surviving partition pairs (never record
              // pruned empty-match child pairs).
              for (size_t c = 0; c < kNumPartitions; ++c) {
                const bool has_cb = (child_builds[c].RecordCount() > 0);
                const bool has_cp = (child_probes[c].RecordCount() > 0);
                const bool keep =
                    (has_cb && (has_cp || build_outer)) ||
                    (has_cp && PreservesUnmatchedProbe());
                if (!keep) {
                  child_builds[c].Reset();
                  child_probes[c].Reset();
                  continue;
                }

                if (has_cb) {
                  if (Status st = child_builds[c].Flush(); !st.ok()) {
                    Cleanup();
                    return st;
                  }
                  tracker.RecordSpill(child_builds[c].TotalDiskBytes(), 1,
                                      child_builds[c].TotalUncompressedBytes());
                }
                if (has_cp) {
                  if (Status st = child_probes[c].Flush(); !st.ok()) {
                    Cleanup();
                    return st;
                  }
                  tracker.RecordSpill(child_probes[c].TotalDiskBytes(), 1,
                                      child_probes[c].TotalUncompressedBytes());
                }

                pending_pairs.push_back(PendingPair{std::move(child_builds[c]),
                                                    std::move(child_probes[c]),
                                                    active_pair_depth + 1});
              }

              split_triggered = true;
              break;
            }

            auto id_res = build_tuples->AppendSerializedRow(b_reader.Payload());
            if (!id_res.ok()) {
              Cleanup();
              return id_res.status();
            }
            const uint64_t row_id = id_res.value();
            next_in_chain.push_back(kNoNext);

            const uint8_t* row_ptr = build_tuples->RowPtr(row_id);
            const uint64_t h = build_layout.HashCompactRowRange(
                row_ptr, 0, k, active_pair_seed, &jsonb_scratch);
            LinkBuildRowInHt(this, row_id, h, row_ptr);
            SyncAuxTrackedBytes();

            b_reader.Next();
          }

          if (!split_triggered && !b_reader.status().ok()) {
            Status err = b_reader.status();
            Cleanup();
            return err;
          }
        }

        // Both build & probe local readers have exited scope cleanly.
        active_build_file.Reset();
        if (split_triggered) {
          active_probe_file.Reset();
          ReportTelemetry();
          break;
        }

        // Allocate the fixed-size atomic match bitmap once the spilled build
        // partition fits completely in memory.
        if (build_outer && build_tuples != nullptr) {
          AllocateBuildMatched(static_cast<size_t>(build_tuples->RowCount()));
        }

        active_probe_reader = active_probe_file.NewReader();
        if (!active_probe_reader.status().ok()) {
          Status err = active_probe_reader.status();
          Cleanup();
          return err;
        }
        spilled_probe_batch_active = false;
        ReportTelemetry();
        spill_phase = SpillPhase::PROBE_ACTIVE_PAIR;
        break;
      }

      case SpillPhase::STREAM_EMPTY_PROBE_BUILD: {
        output->Reset();
        auto rows_res =
            StreamUnmatchedSpillBuildBatch(*this, active_build_reader, output);
        if (!rows_res.ok()) {
          Cleanup();
          return rows_res.status();
        }
        if (rows_res.value() > 0) {
          output->SetCardinality(rows_res.value());
          return SourceResult::HAVE_MORE_OUTPUT;
        }

        active_build_reader = TempBlockStream::Reader{};
        active_build_file.Reset();
        spill_phase = SpillPhase::LOAD_NEXT_PAIR;
        break;
      }

      case SpillPhase::STREAM_EMPTY_BUILD_PROBE: {
        output->Reset();
        size_t out_row = 0;
        const bool is_anti = (join_type == JoinType::ANTI);
        const bool is_mark = (join_type == JoinType::MARK);
        const bool is_single = (join_type == JoinType::SINGLE);

        while (active_probe_reader.Valid() && out_row < kStandardVectorSize) {
          if (is_mark) {
            if (Status st = probe_layout.DeserializeRowToChunkAt(
                    active_probe_reader.Payload(), k, probe_cols, output,
                    out_row, 0);
                !st.ok()) {
              Cleanup();
              return st;
            }
            Vector& mark_out = output->data(probe_cols);
            if (mark_uncorrelated_equi && total_build_rows > 0 &&
                build_has_null_key) {
              mark_out.SetNull(out_row);
            } else {
              mark_out.SetBool(out_row, false);
            }
          } else if (is_single) {
            if (Status st = probe_layout.DeserializeRowToChunkAt(
                    active_probe_reader.Payload(), k, probe_cols, output,
                    out_row, 0);
                !st.ok()) {
              Cleanup();
              return st;
            }
            if (build_cols > 0) {
              NullPadChunkCols(output, out_row, probe_cols, build_cols);
            }
          } else {
            if (!is_anti && build_cols > 0) {
              NullPadChunkCols(output, out_row, build_offset, build_cols);
            }
            if (Status st = probe_layout.DeserializeRowToChunkAt(
                    active_probe_reader.Payload(), k, probe_cols, output,
                    out_row, is_anti ? 0 : probe_offset);
                !st.ok()) {
              Cleanup();
              return st;
            }
          }
          ++out_row;
          active_probe_reader.Next();
        }

        if (!active_probe_reader.status().ok()) {
          Status err = active_probe_reader.status();
          Cleanup();
          return err;
        }
        if (out_row > 0) {
          output->SetCardinality(out_row);
          return SourceResult::HAVE_MORE_OUTPUT;
        }

        active_probe_reader = TempBlockStream::Reader{};
        active_probe_file.Reset();
        spill_phase = SpillPhase::LOAD_NEXT_PAIR;
        break;
      }

      case SpillPhase::PROBE_ACTIVE_PAIR: {
        if (!spilled_probe_batch_active) {
          spilled_probe_chunk.Reset();
          size_t p_rows = 0;
          while (active_probe_reader.Valid() && p_rows < kStandardVectorSize) {
            if (Status st = probe_layout.DeserializeRowToChunkAt(
                    active_probe_reader.Payload(), 0,
                    probe_layout.column_count(), &spilled_probe_chunk, p_rows,
                    0);
                !st.ok()) {
              Cleanup();
              return st;
            }
            ++p_rows;
            active_probe_reader.Next();
          }
          if (!active_probe_reader.status().ok()) {
            Status err = active_probe_reader.status();
            Cleanup();
            return err;
          }

          if (p_rows == 0) {
            active_probe_reader = TempBlockStream::Reader{};
            active_probe_file.Reset();

            // Release hash index immediately; retain `build_tuples` +
            // `build_matched` only when `build_outer` needs unmatched emission.
            build_ht.Reset();
            std::vector<KeyBucket>().swap(key_buckets);
            std::vector<uint64_t>().swap(next_in_chain);
            SyncAuxTrackedBytes();

            if (build_outer) {
              active_unmatched_build_cursor = 0;
              spill_phase = SpillPhase::EMIT_UNMATCHED_BUILD;
            } else {
              ReleaseInMemoryBuild();
              spill_phase = SpillPhase::LOAD_NEXT_PAIR;
            }
            break;
          }

          spilled_probe_chunk.SetCardinality(p_rows);
          spilled_probe_batch_active = true;
        }

        const std::span<const Vector> key_span =
            spilled_probe_chunk.columns().subspan(0, k);
        const std::span<const Vector> payload_span =
            spilled_probe_chunk.columns().subspan(k, probe_cols);

        auto probe_res = ProbeBatch(
            key_span, payload_span, spilled_probe_chunk.size(), output,
            active_pair_seed, &spilled_probe_local);
        if (!probe_res.ok()) {
          Cleanup();
          return probe_res.status();
        }
        if (probe_res.value() != OperatorResult::HAVE_MORE_OUTPUT) {
          spilled_probe_batch_active = false;
        }
        if (output->size() > 0) {
          return SourceResult::HAVE_MORE_OUTPUT;
        }
        break;
      }

      case SpillPhase::EMIT_UNMATCHED_BUILD: {
        output->Reset();
        spilled_probe_local.build_gather_ids.clear();
        const uint64_t b_count =
            (build_tuples != nullptr) ? build_tuples->RowCount() : 0;

        while (active_unmatched_build_cursor < b_count &&
               spilled_probe_local.build_gather_ids.size() <
                   kStandardVectorSize) {
          if ((active_unmatched_build_cursor % kCancelCheckStride) == 0 &&
              exec_ctx != nullptr) {
            if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
              Cleanup();
              return st;
            }
          }

          const uint64_t b_idx = active_unmatched_build_cursor++;
          if (IsBuildMatched(b_idx)) {
            continue;
          }
          spilled_probe_local.build_gather_ids.push_back(b_idx);
        }

        const size_t out_row = spilled_probe_local.build_gather_ids.size();
        if (out_row > 0) {
          if (build_cols > 0) {
            build_tuples->GatherColumns(
                spilled_probe_local.build_gather_ids, k, build_cols, output, 0,
                build_offset, &spilled_probe_local.gather_row_ptrs);
          }
          if (probe_cols > 0) {
            for (size_t c = 0; c < probe_cols; ++c) {
              Vector& dst = output->data(probe_offset + c);
              dst.SetConstant(Value::Null(dst.type()));
            }
          }
          output->SetCardinality(out_row);
          return SourceResult::HAVE_MORE_OUTPUT;
        }

        ReleaseInMemoryBuild();
        spill_phase = SpillPhase::LOAD_NEXT_PAIR;
        break;
      }

      case SpillPhase::STREAM_NULL_KEY_BUILD: {
        output->Reset();
        auto rows_res = StreamUnmatchedSpillBuildBatch(
            *this, null_key_build_reader, output);
        if (!rows_res.ok()) {
          Cleanup();
          return rows_res.status();
        }
        if (rows_res.value() > 0) {
          output->SetCardinality(rows_res.value());
          return SourceResult::HAVE_MORE_OUTPUT;
        }

        null_key_build_reader = TempBlockStream::Reader{};
        null_key_build_file.Reset();
        Cleanup();
        return SourceResult::FINISHED;
      }

      case SpillPhase::DONE:
        Cleanup();
        return SourceResult::FINISHED;
    }
  }
}

// =============================================================================
// Concurrent Grace-Hash Spilled Partition-Pair Drain Worker
// =============================================================================

namespace {

// Concurrent Grace-Hash partition-pair drain worker spawned by
// `HashJoinProbeOp::CreateParallelDrainWorker(drain_workers)`.
//
// Each worker owns an isolated `HashJoinState` (`local_state_`) whose
// `work_mem` budget is scaled to
// `max(kMinWorkMemBytes, parent_work_mem / drain_workers)` (or retains
// `parent_work_mem` under cooperative global arbitration, sharing
// `MemoryManager` and thread-safe telemetry). Workers claim `PendingPair`s
// from `parent_->pending_pairs` under `parent_->parallel_drain_mu`, push any
// recursive skew child pairs beyond the first back onto the shared queue so
// idle siblings can help drain them, and race atomically via
// `parent_->parallel_null_key_claimed` to stream `null_key_build_file` at most
// once.
class SpilledHashJoinDrainWorkerOp final : public PhysicalOperator {
 public:
  SpilledHashJoinDrainWorkerOp(std::shared_ptr<HashJoinState> parent,
                               uint32_t drain_workers)
      : parent_(std::move(parent)) {
    if (parent_ == nullptr) {
      return;
    }

    const uint32_t eff_w = std::max<uint32_t>(1, drain_workers);
    const uint64_t parent_wm = (parent_->exec_ctx != nullptr)
                                   ? parent_->exec_ctx->config.work_mem_bytes
                                   : kDefaultWorkMemBytes;
    const bool has_global_arbitration =
        parent_->exec_ctx != nullptr &&
        parent_->exec_ctx->services.memory_manager != nullptr &&
        parent_->exec_ctx->services.memory_manager->MaxQueryMemoryBytes() > 0;
    const uint64_t worker_wm =
        (parent_wm == 0)
            ? 0
            : (has_global_arbitration
                   ? parent_wm
                   : std::max<uint64_t>(kMinWorkMemBytes, parent_wm / eff_w));

    local_state_ = std::make_shared<HashJoinState>(
        parent_->exec_ctx, parent_->telemetry, parent_->plan_node, worker_wm);
    local_state_->tracker.AttachStageGroup(
        parent_->tracker.EnsureStageGroup());

    CloneJoinWorkerMetadata(*parent_, local_state_.get());
    local_state_->key_types = parent_->key_types;
    local_state_->key_layout = parent_->key_layout;
    local_state_->build_layout = parent_->build_layout;
    local_state_->probe_layout = parent_->probe_layout;
    local_state_->layouts_initialized = parent_->layouts_initialized;
    local_state_->total_build_rows = parent_->total_build_rows;
    local_state_->build_has_null_key = parent_->build_has_null_key;
    if (parent_->residual_condition != nullptr) {
      local_state_->residual_condition = parent_->residual_condition->Clone();
    }
    if (parent_->mark_test_expr != nullptr) {
      local_state_->mark_test_expr = parent_->mark_test_expr->Clone();
    }

    if (local_state_->layouts_initialized) {
      local_state_->build_tuples = std::make_unique<TupleDataCollection>(
          local_state_->build_layout, &local_state_->tracker);
      local_state_->spilled_probe_chunk.Initialize(
          local_state_->probe_layout.types(), kStandardVectorSize);
    }
    local_state_->InitResidualChunk();

    local_state_->spilled = true;
    local_state_->pairs_prepared = true;
    local_state_->build_finalized = true;
    local_state_->keep_open_on_empty_pairs = true;
    local_state_->spill_phase = HashJoinState::SpillPhase::LOAD_NEXT_PAIR;
  }

  ~SpilledHashJoinDrainWorkerOp() override { Close(); }

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return parent_->output_types;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& /*input*/,
                                               DataChunk* /*output*/) override {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SpilledHashJoinDrainWorkerOp::Execute should never be called");
  }

  [[nodiscard]] Result<OperatorResult> Drain(DataChunk* output) override {
    if (output == nullptr || parent_ == nullptr || local_state_ == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "SpilledHashJoinDrainWorkerOp::Drain called with null argument");
    }

    output->Reset();

    while (true) {
      if (parent_->exec_ctx != nullptr) {
        if (Status st = parent_->exec_ctx->CheckCancelled(); !st.ok()) {
          Close();
          return st;
        }
      }

      // If this worker won the atomic claim on `parent_->null_key_build_file`,
      // stream NULL-padded unmatched build rows straight out of it.
      if (streaming_null_keys_) {
        auto rows_res = StreamUnmatchedSpillBuildBatch(
            *parent_, null_key_reader_, output);
        if (!rows_res.ok()) {
          Close();
          return rows_res.status();
        }
        if (rows_res.value() > 0) {
          output->SetCardinality(rows_res.value());
          return OperatorResult::HAVE_MORE_OUTPUT;
        }

        null_key_reader_ = TempBlockStream::Reader{};
        streaming_null_keys_ = false;
        Close();
        return OperatorResult::FINISHED;
      }

      // Whenever `local_state_` is ready for a new partition pair, claim one
      // from `parent_->pending_pairs` under `parallel_drain_mu`.
      if (local_state_->spill_phase ==
              HashJoinState::SpillPhase::LOAD_NEXT_PAIR &&
          local_state_->pending_pairs.empty()) {
        bool claimed_pair = false;
        {
          std::lock_guard<std::mutex> lk(parent_->parallel_drain_mu);
          if (!parent_->pending_pairs.empty()) {
            local_state_->pending_pairs.push_back(
                std::move(parent_->pending_pairs.back()));
            parent_->pending_pairs.pop_back();
            claimed_pair = true;
          }
        }

        if (!claimed_pair) {
          if (parent_->build_outer &&
              parent_->null_key_build_file.RecordCount() > 0 &&
              !parent_->parallel_null_key_claimed.exchange(
                  true, std::memory_order_acq_rel)) {
            null_key_reader_ = parent_->null_key_build_file.NewReader();
            if (!null_key_reader_.status().ok()) {
              Status err = null_key_reader_.status();
              Close();
              return err;
            }
            streaming_null_keys_ = true;
            continue;
          }

          Close();
          return OperatorResult::FINISHED;
        }
      }

      auto res = local_state_->NextSpilledOutputChunk(output);
      if (!res.ok()) {
        Close();
        return res.status();
      }

      // If recursive skew splitting produced multiple child pairs inside
      // `local_state_->pending_pairs`, publish the surplus back onto
      // `parent_->pending_pairs` so idle drain workers can share the load.
      if (local_state_->pending_pairs.size() > 1) {
        std::lock_guard<std::mutex> lk(parent_->parallel_drain_mu);
        while (local_state_->pending_pairs.size() > 1) {
          parent_->pending_pairs.push_back(
              std::move(local_state_->pending_pairs.back()));
          local_state_->pending_pairs.pop_back();
        }
      }

      if (res.value() == SourceResult::HAVE_MORE_OUTPUT) {
        return OperatorResult::HAVE_MORE_OUTPUT;
      }
      // `SourceResult::FINISHED` with `keep_open_on_empty_pairs == true` means
      // the claimed partition pair finished (possibly with 0 matching rows);
      // loop immediately to claim the next pair from `parent_->pending_pairs`.
    }
  }

  void Close() noexcept override {
    // Always destroy `null_key_reader_` strictly before parent `Cleanup()`
    // unlinks `parent_->null_key_build_file`.
    null_key_reader_ = TempBlockStream::Reader{};
    streaming_null_keys_ = false;
    if (local_state_ != nullptr) {
      local_state_->Cleanup();
    }
  }

 private:
  std::shared_ptr<HashJoinState> parent_;
  std::shared_ptr<HashJoinState> local_state_;
  TempBlockStream::Reader null_key_reader_;
  bool streaming_null_keys_ = false;
};

}  // namespace

namespace hash_join_detail {

std::unique_ptr<PhysicalOperator> MakeSpilledHashJoinDrainWorker(
    std::shared_ptr<HashJoinState> shared_state, uint32_t drain_workers) {
  return std::make_unique<SpilledHashJoinDrainWorkerOp>(
      std::move(shared_state), drain_workers);
}

}  // namespace hash_join_detail

}  // namespace rocksql
