// =============================================================================
// execution/operators/hash_join_spill.cpp — Grace-Hash Spill State Machine
// =============================================================================
//
// Implements the spilled Grace-Hash Join partition-pair state machine and
// concurrent spilled partition-pair drain workers:
//   - `HashJoinState::EnsureProbePartitionsInitialized`: lazy initialization
//     of a single-fd 16-partition `PartitionedSpillWriter` backed by
//     `SpillEngineForExec`.
//   - `HashJoinState::PrepareSpilledPairs`: flushes surviving probe partitions,
//     pairs non-empty build/probe `SpillPartitionHandle`s while pruning
//     provably empty pairs, and initializes `spilled_probe_chunk`.
//   - `HashJoinState::NextSpilledOutputChunk`: drives one partition pair at a
//     time with O(1)-RAM empty-build / empty-probe fast paths, single-fd
//     recursive skew splitting (`depth < kMaxPartitionDepth`,
//     `build_ht.Size() > 1`), unmatched build row emission, and
//     `null_key_build_handle` streaming.
//   - `SpilledHashJoinDrainWorkerOp` (via `MakeSpilledHashJoinDrainWorker`):
//     work-stealing parallel drain workers over `parent_->pending_pairs`.
// =============================================================================

#include "execution/operators/hash_join_internal.hpp"

#include "common/obs/flight_recorder.hpp"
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

using hash_join_detail::CloneJoinWorkerMetadata;
using hash_join_detail::ContainsBuildKeyCompact;
using hash_join_detail::HashSeedForDepth;
using hash_join_detail::InsertUniqueBuildKeyBucket;
using hash_join_detail::kCancelCheckStride;
using hash_join_detail::LinkBuildRowInHt;
using hash_join_detail::PartitionOfHash;
using hash_join_detail::StreamUnmatchedSpillBuildBatch;

// =============================================================================
// HashJoinState Grace-Hash Spill Methods
// =============================================================================

void HashJoinState::EnsureProbePartitionsInitialized() {
  if (probe_partitions.NumPartitions() > 0) {
    return;
  }

  probe_partitions.Init(kNumPartitions, spill_dir, "hj_p_d0",
                        SpillCompressionForExec(exec_ctx),
                        SpillEngineForExec(exec_ctx), &spill_scratch_pool);
}

Status HashJoinState::PrepareSpilledPairs() {
  if (pairs_prepared) {
    return Status::Ok();
  }

  const size_t part_count =
      std::max(build_part_handles.size(), probe_partitions.NumPartitions());
  for (size_t p = 0; p < part_count; ++p) {
    SpillPartitionHandle bf;
    if (p < build_part_handles.size()) {
      bf = std::move(build_part_handles[p]);
    }
    const bool has_build = !bf.Empty();
    const bool has_probe = (p < probe_partitions.NumPartitions() &&
                            probe_partitions.RecordCount(p) > 0);

    if (!has_build && !(has_probe && PreservesUnmatchedProbe())) {
      bf.Reset();
      continue;
    }

    if (!has_probe && !PreservesUnmatchedBuild()) {
      bf.Reset();
      continue;
    }

    SpillPartitionHandle pf;
    if (has_probe) {
      if (Status st = probe_partitions.FlushPartitionAndRecord(p, &tracker);
          !st.ok()) {
        return st;
      }
      pf = probe_partitions.TakePartition(p);
    }

    pending_pairs.push_back(PendingPair{std::move(bf), std::move(pf),
                                        /*depth=*/0});
  }

  probe_partitions.ReleaseWriteBuffers();
  probe_partitions.Reset();
  build_part_handles.clear();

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

  const auto needs_final_skew_probe_pass = [&]() noexcept -> bool {
    return skew_slice_mode && PreservesUnmatchedProbe();
  };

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
        active_build_reader.Reset();
        active_probe_reader.Reset();
        active_build_part.Reset();
        active_probe_part.Reset();
        ReleaseInMemoryBuild();
        ReleaseSkewSliceState();
        ResetActiveProbeCursor();
        spilled_probe_batch_active = false;

        if (pending_pairs.empty()) {
          if (keep_open_on_empty_pairs) {
            return SourceResult::FINISHED;
          }
          if (PreservesUnmatchedBuild() && !null_key_build_handle.Empty()) {
            null_key_build_reader =
                null_key_build_handle.NewReader(&spill_scratch_pool);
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
        active_build_part = std::move(pair.build_part);
        active_probe_part = std::move(pair.probe_part);
        active_pair_depth = pair.depth;
        active_pair_seed = HashSeedForDepth(active_pair_depth + 1);

        // O(1)-RAM fast paths for empty-probe (`PreservesUnmatchedBuild`) or
        // empty-build (`PreservesUnmatchedProbe`) child partitions.
        if (active_probe_part.Empty()) {
          active_probe_part.Reset();
          if (!PreservesUnmatchedBuild()) {
            active_build_part.Reset();
            break;
          }
          active_build_reader =
              active_build_part.NewReader(&spill_scratch_pool);
          if (!active_build_reader.status().ok()) {
            Status err = active_build_reader.status();
            Cleanup();
            return err;
          }
          spill_phase = SpillPhase::STREAM_EMPTY_PROBE_BUILD;
          break;
        }

        if (active_build_part.Empty()) {
          active_build_part.Reset();
          if (!PreservesUnmatchedProbe()) {
            active_probe_part.Reset();
            break;
          }
          active_probe_reader =
              active_probe_part.NewReader(&spill_scratch_pool);
          if (!active_probe_reader.status().ok()) {
            Status err = active_probe_reader.status();
            Cleanup();
            return err;
          }
          spill_phase = SpillPhase::STREAM_EMPTY_BUILD_PROBE;
          break;
        }

        active_build_reader = active_build_part.NewReader(&spill_scratch_pool);
        if (!active_build_reader.status().ok()) {
          Status err = active_build_reader.status();
          Cleanup();
          return err;
        }
        skew_slice_mode = false;
        skew_slice_has_more = true;
        spill_phase = SpillPhase::LOAD_NEXT_BUILD_SLICE;
        break;
      }

      case SpillPhase::LOAD_NEXT_BUILD_SLICE: {
        // Load the next bounded slice from `active_build_reader` into
        // `build_tuples` + `build_ht`. When `ShouldSpill` / `global_limit_` is
        // reached:
        //   - Recursive 16-way split if multi-key & `depth < kMaxPartitionDepth`
        //     and we have not yet entered BNL slice mode;
        //   - Otherwise freeze this bounded build slice in RAM and stream
        //     `active_probe_part` against it (BNL build-slice mode) so even
        //     100% single-key skew stays strictly within `work_mem` & cap.
        const bool dedup_build_keys = CanDeduplicateBuildKeys();
        RowLayout::RowBuffer dedup_row_buf;
        bool split_triggered = false;
        size_t loaded_rows = 0;

        while (active_build_reader.Valid()) {
          if ((loaded_rows % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
            if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
              Cleanup();
              return st;
            }
          }
          ++loaded_rows;

          const std::string_view payload = active_build_reader.Payload();
          uint64_t row_hash = 0;
          bool have_row_hash = false;
          if (dedup_build_keys) {
            if (Status st = build_layout.DeserializeRowToBuffer(payload,
                                                                &dedup_row_buf);
                !st.ok()) {
              Cleanup();
              return st;
            }
            row_hash = build_layout.HashCompactRowRange(
                dedup_row_buf.Data(), 0, k, active_pair_seed, &jsonb_scratch);
            have_row_hash = true;
            if (ContainsBuildKeyCompact(build_ht, *build_tuples, build_layout,
                                        key_buckets, k, row_hash,
                                        dedup_row_buf.Data())) {
              active_build_reader.Next();
              continue;
            }
          }
          const uint64_t tdc_add =
              build_tuples->EstimateSerializedRowAdditionalBytes(payload);
          const uint64_t ht_add = build_ht.NextGrowthBytes();
          const uint64_t next_buckets_bytes =
              (key_buckets.size() == key_buckets.capacity())
                  ? std::max<uint64_t>(
                        sizeof(KeyBucket) * 16u,
                        static_cast<uint64_t>(key_buckets.capacity()) *
                            sizeof(KeyBucket))
                  : 0u;
          const uint64_t next_chain_bytes =
              (next_in_chain.size() == next_in_chain.capacity())
                  ? std::max<uint64_t>(
                        sizeof(uint64_t) * 16u,
                        static_cast<uint64_t>(next_in_chain.capacity()) *
                            sizeof(uint64_t))
                  : 0u;
          const bool need_build_bitmap = NeedsBuildMatchedBitmap();
          const uint64_t est_alloc =
              tdc_add + ht_add + next_buckets_bytes + next_chain_bytes;
          const uint64_t pending_matched =
              need_build_bitmap ? (build_tuples->RowCount() + 1u) : 0u;
          const uint64_t est_next = est_alloc + pending_matched;

          // Evaluate per-slice `work_mem` strictly against resident slice
          // working set (excluding constant `SpillPartitionHandle::Reader`
          // scratch buffers) so tight `work_mem <= 128 KiB` fills already-
          // allocated blocks instead of breaking on Row 1, while gating
          // impending block allocations against both `work_mem` and
          // `RootMemoryPool`.
          bool work_mem_hit = false;
          if (tracker.WorkMemBytes() > 0u && tracker.IsSpillable() &&
              est_alloc > 0u) {
            const uint64_t slice_used =
                build_tuples->ResidentBytes() + tracked_aux_bytes +
                build_ht.MemoryBytes() +
                (need_build_bitmap ? build_tuples->RowCount() : 0u);
            const uint64_t eff_budget = tracker.EffectiveWorkMemBytes();
            if (slice_used > eff_budget ||
                est_alloc > (eff_budget - slice_used)) {
              work_mem_hit = true;
            }
          }
          const bool root_hit =
              (est_alloc > 0u || need_build_bitmap) &&
              tracker.Root() != nullptr &&
              tracker.Root()->WouldExceedLimit(est_next, tracker.MemClass());
          const bool budget_hit = work_mem_hit || root_hit;

          if (build_tuples->RowCount() > 0 && budget_hit) {
            if (!skew_slice_mode && build_ht.Size() > 1 &&
                active_pair_depth < kMaxPartitionDepth) {
              // Share ONE `SpillBackingFile` across `child_builds` and
              // `child_probes` (1 OS fd per recursive split instead of 32).
              const SpillCompressionCodec compress =
                  SpillCompressionForExec(exec_ctx);
              SpillEngine* engine = SpillEngineForExec(exec_ctx);
              const uint32_t next_depth = active_pair_depth + 1;
              auto child_spill_file = std::make_shared<SpillBackingFile>(
                  spill_dir, fmt::format("hj_d{}", next_depth), engine);
              PartitionedSpillWriter child_builds;
              PartitionedSpillWriter child_probes;
              child_builds.Init(kNumPartitions, spill_dir,
                                fmt::format("hj_b_d{}", next_depth), compress,
                                engine, &spill_scratch_pool, child_spill_file);
              child_probes.Init(kNumPartitions, spill_dir,
                                fmt::format("hj_p_d{}", next_depth), compress,
                                engine, &spill_scratch_pool, child_spill_file);

              auto abort_split = [&]() noexcept {
                child_builds.Reset();
                child_probes.Reset();
                child_spill_file.reset();
                Cleanup();
              };

              // 1. Re-partition already-loaded build rows.
              for (uint64_t r_id = 0; r_id < build_tuples->RowCount(); ++r_id) {
                if ((r_id % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
                  if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
                    abort_split();
                    return st;
                  }
                }
                const uint8_t* ptr = build_tuples->RowPtr(r_id);
                const uint64_t h = build_layout.HashCompactRowRange(
                    ptr, 0, k, active_pair_seed, &jsonb_scratch);
                if (Status st = build_layout.SerializeRow(ptr, &spill_buf);
                    !st.ok()) {
                  abort_split();
                  return st;
                }
                if (Status st = child_builds.AppendRecord(PartitionOfHash(h),
                                                          spill_buf);
                    !st.ok()) {
                  abort_split();
                  return st;
                }
              }

              // 2. Re-partition remaining unread build records directly.
              RowLayout::RowBuffer tmp_buf;
              size_t b_rem = 0;
              while (active_build_reader.Valid()) {
                if ((b_rem % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
                  if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
                    abort_split();
                    return st;
                  }
                }
                ++b_rem;
                const std::string_view raw = active_build_reader.Payload();
                if (Status st =
                        build_layout.DeserializeRowToBuffer(raw, &tmp_buf);
                    !st.ok()) {
                  abort_split();
                  return st;
                }
                const uint64_t h = build_layout.HashCompactRowRange(
                    tmp_buf.Data(), 0, k, active_pair_seed, &jsonb_scratch);
                if (Status st =
                        child_builds.AppendRecord(PartitionOfHash(h), raw);
                    !st.ok()) {
                  abort_split();
                  return st;
                }
                active_build_reader.Next();
              }
              if (!active_build_reader.status().ok()) {
                Status err = active_build_reader.status();
                abort_split();
                return err;
              }

              // 3. Re-partition the entire matching `active_probe_part` with
              //    the exact same `active_pair_seed`.
              {
                SpillPartitionHandle::Reader p_reader =
                    active_probe_part.NewReader(&spill_scratch_pool);
                if (!p_reader.status().ok()) {
                  Status err = p_reader.status();
                  abort_split();
                  return err;
                }
                RowLayout::RowBuffer p_buf;
                size_t p_rem = 0;
                while (p_reader.Valid()) {
                  if ((p_rem % kCancelCheckStride) == 0 &&
                      exec_ctx != nullptr) {
                    if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
                      p_reader.Reset();
                      abort_split();
                      return st;
                    }
                  }
                  ++p_rem;
                  const std::string_view raw = p_reader.Payload();
                  if (Status st =
                          probe_layout.DeserializeRowToBuffer(raw, &p_buf);
                      !st.ok()) {
                    p_reader.Reset();
                    abort_split();
                    return st;
                  }
                  const uint64_t h = probe_layout.HashCompactRowRange(
                      p_buf.Data(), 0, k, active_pair_seed, &jsonb_scratch);
                  if (Status st =
                          child_probes.AppendRecord(PartitionOfHash(h), raw);
                      !st.ok()) {
                    p_reader.Reset();
                    abort_split();
                    return st;
                  }
                  p_reader.Next();
                }
                if (!p_reader.status().ok()) {
                  Status err = p_reader.status();
                  p_reader.Reset();
                  abort_split();
                  return err;
                }
              }

              active_build_reader.Reset();
              ReleaseInMemoryBuild();

              // Flush and record ONLY surviving partition pairs (never record
              // pruned empty-match child pairs).
              for (size_t c = 0; c < kNumPartitions; ++c) {
                const bool has_cb = (child_builds.RecordCount(c) > 0);
                const bool has_cp = (child_probes.RecordCount(c) > 0);
                const bool keep =
                    (has_cb && (has_cp || PreservesUnmatchedBuild())) ||
                    (has_cp && PreservesUnmatchedProbe());
                if (!keep) {
                  continue;
                }

                SpillPartitionHandle cb_handle;
                if (has_cb) {
                  if (Status st =
                          child_builds.FlushPartitionAndRecord(c, &tracker);
                      !st.ok()) {
                    abort_split();
                    return st;
                  }
                  cb_handle = child_builds.TakePartition(c);
                }

                SpillPartitionHandle cp_handle;
                if (has_cp) {
                  if (Status st =
                          child_probes.FlushPartitionAndRecord(c, &tracker);
                      !st.ok()) {
                    abort_split();
                    return st;
                  }
                  cp_handle = child_probes.TakePartition(c);
                }

                pending_pairs.push_back(PendingPair{
                    std::move(cb_handle), std::move(cp_handle), next_depth});
              }

              child_builds.ReleaseWriteBuffers();
              child_probes.ReleaseWriteBuffers();
              child_builds.Reset();
              child_probes.Reset();
              child_spill_file.reset();

              split_triggered = true;
              break;
            }

            // Single-key skew or max depth reached: pause build reading here
            // and stream `active_probe_part` against this bounded build slice.
            if (!skew_slice_mode) {
              const char* reason = (active_pair_depth >= kMaxPartitionDepth)
                                       ? "max_partition_depth"
                                       : "single_key_skew";
              RecordFlightEvent(LogComp::EXEC, FlightEvent::HJ_SKEW_SLICE,
                                static_cast<int64_t>(active_pair_depth),
                                static_cast<int64_t>(build_ht.Size()),
                                static_cast<int64_t>(build_tuples->RowCount()));
              RSQL_LOG_EVERY_N_MS(
                  EXEC, WARN, 5000, "hash_join_skew_slice_activated",
                  KV("reason", reason), KV("depth", active_pair_depth),
                  KV("max_depth", kMaxPartitionDepth),
                  KV("distinct_keys", build_ht.Size()),
                  KV("build_rows", build_tuples->RowCount()),
                  KV("probe_rows", active_probe_part.RecordCount()));
            }
            skew_slice_mode = true;
            skew_slice_has_more = true;
            break;
          }

          uint64_t row_id = 0;
          if (dedup_build_keys) {
            // Reuse the already-validated/unpacked `dedup_row_buf` instead of
            // parsing and decoding `payload` a second time.
            row_id = build_tuples->AppendCompactRow(dedup_row_buf.Data());
          } else {
            auto id_res = build_tuples->AppendSerializedRow(payload);
            if (!id_res.ok()) {
              Cleanup();
              return id_res.status();
            }
            row_id = id_res.value();
          }
          next_in_chain.push_back(kNoNext);

          const uint8_t* row_ptr = build_tuples->RowPtr(row_id);
          const uint64_t h =
              have_row_hash
                  ? row_hash
                  : build_layout.HashCompactRowRange(
                        row_ptr, 0, k, active_pair_seed, &jsonb_scratch);
          if (dedup_build_keys) {
            InsertUniqueBuildKeyBucket(build_ht, key_buckets, row_id, h);
          } else {
            LinkBuildRowInHt(this, row_id, h, row_ptr);
          }
          SyncAuxTrackedBytes();

          active_build_reader.Next();
        }

        if (split_triggered) {
          active_build_reader.Reset();
          active_build_part.Reset();
          active_probe_part.Reset();
          skew_slice_has_more = false;
          ReportTelemetry();
          spill_phase = SpillPhase::LOAD_NEXT_PAIR;
          break;
        }

        if (!active_build_reader.Valid()) {
          if (!active_build_reader.status().ok()) {
            Status err = active_build_reader.status();
            Cleanup();
            return err;
          }
          skew_slice_has_more = false;
          active_build_reader.Reset();
          active_build_part.Reset();
        }

        if (skew_slice_mode) {
          ++skew_slice_count;
          skew_max_build_rows =
              std::max<uint64_t>(skew_max_build_rows, build_tuples->RowCount());
        }

        if (skew_slice_mode && skew_slice_has_more &&
            NeedsCrossSliceProbeTracking() && skew_probe_state.empty()) {
          Status skew_st;
          AllocateSkewProbeState(active_probe_part.RecordCount(), &skew_st);
          if (!skew_st.ok()) {
            Cleanup();
            return skew_st;
          }
        }

        if (NeedsBuildMatchedBitmap() && build_tuples != nullptr) {
          AllocateBuildMatched(static_cast<size_t>(build_tuples->RowCount()));
        }

        active_probe_reader = active_probe_part.NewReader(&spill_scratch_pool);
        if (!active_probe_reader.status().ok()) {
          Status err = active_probe_reader.status();
          Cleanup();
          return err;
        }
        spilled_probe_batch_active = false;
        skew_probe_row_cursor = 0;
        spilled_probe_batch_start_row = 0;
        ResetActiveProbeCursor();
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

        active_build_reader.Reset();
        active_build_part.Reset();
        spill_phase = SpillPhase::LOAD_NEXT_PAIR;
        break;
      }

      case SpillPhase::STREAM_EMPTY_BUILD_PROBE: {
        output->Reset();
        size_t out_row = 0;
        const bool is_anti =
            (join_type == JoinType::ANTI && !output_build_first);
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

        active_probe_reader.Reset();
        active_probe_part.Reset();
        spill_phase = SpillPhase::LOAD_NEXT_PAIR;
        break;
      }

      case SpillPhase::PROBE_ACTIVE_PAIR: {
        if (!spilled_probe_batch_active) {
          spilled_probe_chunk.Reset();
          spilled_probe_batch_start_row = skew_probe_row_cursor;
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
            ++skew_probe_row_cursor;
            active_probe_reader.Next();
          }
          if (!active_probe_reader.status().ok()) {
            Status err = active_probe_reader.status();
            Cleanup();
            return err;
          }

          if (p_rows == 0) {
            active_probe_reader.Reset();
            suppress_unmatched_probe = false;

            // Release hash index immediately; retain `build_tuples` +
            // `build_matched` only when `NeedsFinalBuildEmit()` needs build
            // emission (`LEFT`/`FULL`/`RIGHT_SEMI`/`RIGHT_ANTI`).
            build_ht.Reset();
            std::vector<KeyBucket>().swap(key_buckets);
            std::vector<uint64_t>().swap(next_in_chain);
            SyncAuxTrackedBytes();

            if (NeedsFinalBuildEmit()) {
              active_unmatched_build_cursor = 0;
              spill_phase = SpillPhase::EMIT_UNMATCHED_BUILD;
            } else {
              ReleaseInMemoryBuild();
              if (skew_slice_has_more) {
                spill_phase = SpillPhase::LOAD_NEXT_BUILD_SLICE;
              } else if (needs_final_skew_probe_pass()) {
                active_probe_reader =
                    active_probe_part.NewReader(&spill_scratch_pool);
                if (!active_probe_reader.status().ok()) {
                  Status err = active_probe_reader.status();
                  Cleanup();
                  return err;
                }
                skew_probe_row_cursor = 0;
                spill_phase = SpillPhase::EMIT_SKEW_UNMATCHED_PROBE;
              } else {
                active_probe_part.Reset();
                ReleaseSkewSliceState();
                spill_phase = SpillPhase::LOAD_NEXT_PAIR;
              }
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

        const bool use_skew_special =
            skew_slice_mode && !IsFlippedSemiOrAnti() &&
            (join_type == JoinType::SEMI || join_type == JoinType::ANTI ||
             join_type == JoinType::MARK || join_type == JoinType::SINGLE);
        Result<OperatorResult> probe_res = OperatorResult::NEED_MORE_INPUT;
        if (use_skew_special) {
          probe_res = ProbeSkewSliceSpecialBatch(
              key_span, payload_span, spilled_probe_chunk.size(), output,
              active_pair_seed, spilled_probe_batch_start_row,
              &spilled_probe_local);
        } else {
          suppress_unmatched_probe = (skew_slice_mode && probe_outer);
          probe_res =
              ProbeBatch(key_span, payload_span, spilled_probe_chunk.size(),
                         output, active_pair_seed, &spilled_probe_local);
          if (probe_res.ok() && suppress_unmatched_probe &&
              probe_res.value() != OperatorResult::HAVE_MORE_OUTPUT) {
            const size_t n = spilled_probe_local.probe_matched.size();
            for (size_t r = 0; r < n; ++r) {
              if (spilled_probe_local.probe_matched[r] != 0) {
                const uint64_t g_row = spilled_probe_batch_start_row + r;
                const size_t idx = static_cast<size_t>(g_row >> 3);
                if (idx < skew_probe_state.size()) {
                  skew_probe_state[idx] |=
                      static_cast<uint8_t>(1u << (g_row & 7u));
                }
              }
            }
            spilled_probe_local.probe_matched.clear();
          }
          suppress_unmatched_probe = false;
        }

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

        const bool emit_matched = IsRightSemi();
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
          if (IsBuildMatched(b_idx) != emit_matched) {
            continue;
          }
          spilled_probe_local.build_gather_ids.push_back(b_idx);
        }

        const size_t out_row = spilled_probe_local.build_gather_ids.size();
        if (out_row > 0) {
          if (build_cols > 0) {
            build_tuples->GatherColumns(spilled_probe_local.build_gather_ids, k,
                                        build_cols, output, 0, build_offset,
                                        &spilled_probe_local.gather_row_ptrs);
          }
          if (build_outer && probe_cols > 0) {
            for (size_t c = 0; c < probe_cols; ++c) {
              Vector& dst = output->data(probe_offset + c);
              dst.SetConstant(Value::Null(dst.type()));
            }
          }
          output->SetCardinality(out_row);
          return SourceResult::HAVE_MORE_OUTPUT;
        }

        ReleaseInMemoryBuild();
        if (skew_slice_has_more) {
          spill_phase = SpillPhase::LOAD_NEXT_BUILD_SLICE;
        } else if (needs_final_skew_probe_pass()) {
          active_probe_reader =
              active_probe_part.NewReader(&spill_scratch_pool);
          if (!active_probe_reader.status().ok()) {
            Status err = active_probe_reader.status();
            Cleanup();
            return err;
          }
          skew_probe_row_cursor = 0;
          spill_phase = SpillPhase::EMIT_SKEW_UNMATCHED_PROBE;
        } else {
          active_probe_part.Reset();
          ReleaseSkewSliceState();
          spill_phase = SpillPhase::LOAD_NEXT_PAIR;
        }
        break;
      }

      case SpillPhase::EMIT_SKEW_UNMATCHED_PROBE: {
        output->Reset();
        size_t out_row = 0;
        const bool is_anti =
            (join_type == JoinType::ANTI && !output_build_first);
        const bool is_mark = (join_type == JoinType::MARK);
        const bool is_single = (join_type == JoinType::SINGLE);

        while (active_probe_reader.Valid() && out_row < kStandardVectorSize) {
          const uint64_t g_row = skew_probe_row_cursor++;
          if (is_mark) {
            if (Status st = probe_layout.DeserializeRowToChunkAt(
                    active_probe_reader.Payload(), k, probe_cols, output,
                    out_row, 0);
                !st.ok()) {
              Cleanup();
              return st;
            }
            const size_t byte_idx = static_cast<size_t>(g_row >> 2);
            const uint32_t shift = static_cast<uint32_t>((g_row & 3u) * 2u);
            const uint8_t m_st =
                (byte_idx < skew_probe_state.size())
                    ? static_cast<uint8_t>(
                          (skew_probe_state[byte_idx] >> shift) & 0x3u)
                    : uint8_t{0};
            Vector& mark_out = output->data(probe_cols);
            if (m_st == 2u) {
              mark_out.SetBool(out_row, true);
            } else if (m_st == 1u) {
              mark_out.SetNull(out_row);
            } else {
              mark_out.SetBool(out_row, false);
            }
            ++out_row;
          } else {
            const size_t b_idx = static_cast<size_t>(g_row >> 3);
            const bool matched =
                (b_idx < skew_probe_state.size()) &&
                ((skew_probe_state[b_idx] &
                  static_cast<uint8_t>(1u << (g_row & 7u))) != 0u);
            if (!matched) {
              if (is_single) {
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
            }
          }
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

        active_probe_reader.Reset();
        active_probe_part.Reset();
        ReleaseSkewSliceState();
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

        null_key_build_reader.Reset();
        null_key_build_handle.Reset();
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
// `RootMemoryPool` and thread-safe telemetry). Workers claim `PendingPair`s
// from `parent_->pending_pairs` under `parent_->parallel_drain_mu`, push any
// recursive skew child pairs beyond the first back onto the shared queue so
// idle siblings can help drain them, and race atomically via
// `parent_->parallel_null_key_claimed` to stream `null_key_build_handle` at
// most once.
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
        parent_->exec_ctx->services.memory_pool != nullptr &&
        parent_->exec_ctx->services.memory_pool->MaxQueryMemoryBytes() > 0;
    const uint64_t worker_wm =
        (parent_wm == 0)
            ? 0
            : (has_global_arbitration
                   ? parent_wm
                   : std::max<uint64_t>(kMinWorkMemBytes, parent_wm / eff_w));

    local_state_ = std::make_shared<HashJoinState>(
        parent_->exec_ctx, parent_->telemetry, parent_->plan_node, worker_wm);
    local_state_->tracker.AttachStageGroup(parent_->tracker.EnsureStageGroup());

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

      // If this worker won the atomic claim on
      // `parent_->null_key_build_handle`, stream NULL-padded unmatched build
      // rows straight out of it.
      if (streaming_null_keys_) {
        auto rows_res =
            StreamUnmatchedSpillBuildBatch(*parent_, null_key_reader_, output);
        if (!rows_res.ok()) {
          Close();
          return rows_res.status();
        }
        if (rows_res.value() > 0) {
          output->SetCardinality(rows_res.value());
          return OperatorResult::HAVE_MORE_OUTPUT;
        }

        null_key_reader_.Reset();
        streaming_null_keys_ = false;
        Close();
        return OperatorResult::FINISHED;
      }

      // Whenever `local_state_` is ready for a new partition pair, claim one
      // from `parent_->pending_pairs` under `parallel_drain_mu`.
      // `SpillPartitionHandle` owns zero scratch buffers, so moving handles
      // across worker states requires no `RebindMemPool`; each worker's
      // `NewReader(&local_state_->spill_scratch_pool)` tracks read scratch
      // directly in its own pool.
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
          if (parent_->PreservesUnmatchedBuild() &&
              !parent_->null_key_build_handle.Empty() &&
              !parent_->parallel_null_key_claimed.exchange(
                  true, std::memory_order_acq_rel)) {
            null_key_reader_ = parent_->null_key_build_handle.NewReader(
                &local_state_->spill_scratch_pool);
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
    // Always destroy `null_key_reader_` strictly before `local_state_` and
    // parent `Cleanup()` release backing files and `spill_scratch_pool`.
    null_key_reader_.Reset();
    streaming_null_keys_ = false;
    if (local_state_ != nullptr) {
      local_state_->Cleanup();
    }
  }

 private:
  std::shared_ptr<HashJoinState> parent_;
  std::shared_ptr<HashJoinState> local_state_;
  SpillPartitionHandle::Reader null_key_reader_;
  bool streaming_null_keys_ = false;
};

}  // namespace

namespace hash_join_detail {

std::unique_ptr<PhysicalOperator> MakeSpilledHashJoinDrainWorker(
    std::shared_ptr<HashJoinState> shared_state, uint32_t drain_workers) {
  return std::make_unique<SpilledHashJoinDrainWorkerOp>(std::move(shared_state),
                                                        drain_workers);
}

}  // namespace hash_join_detail

}  // namespace rocksql
