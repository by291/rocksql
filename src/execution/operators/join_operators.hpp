#pragma once

// =============================================================================
// execution/operators/join_operators.hpp — Hash, Nested-Loop, INLJ & Merge Join Operators
// =============================================================================
//
// Declares join physical operators and shared state:
//   - Hash Join:        `HashJoinProbeLocalState`, `HashJoinState`,
//                       `HashJoinBuildSink`, `HashJoinProbeOp`
//   - Nested-Loop Join: `NestedLoopJoinState`, `NestedLoopBuildSink`,
//                       `NestedLoopProbeOp`, `NestedLoopProbeSink`,
//                       `NestedLoopUnmatchedSource`
//   - Index Nested Loop:`IndexNestedLoopProbeOp`
//   - Sort-Merge Join:  `MergeJoinSource`
// =============================================================================

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "common/base/status.hpp"
#include "common/memory_pool.hpp"
#include "common/spill_engine.hpp"
#include "common/types/type.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/hash_table.hpp"
#include "common/vector/tuple_data_collection.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operator_base.hpp"
#include "execution/operators/scan_operators.hpp"
#include "execution/runtime_filter.hpp"
#include "plan/physical_expr.hpp"
#include "plan/plan_types.hpp"

namespace rocksql {

struct PhysicalPlanNode;
class Pipeline;

namespace detail {
struct PipelineTelemetryTable;
}  // namespace detail

// Per-worker mutable cursor & candidate-batch buffer for lock-free parallel
// `HashJoinProbeOp` execution against a read-only in-memory `HashJoinState`.
struct HashJoinProbeLocalState {
  static constexpr uint64_t kNoNext = UINT64_MAX;

  DataChunk cand_chunk;
  bool has_active_probe_input = false;
  size_t probe_cursor = 0;
  uint64_t chain_cursor = kNoNext;
  std::vector<uint64_t> probe_heads;
  std::vector<uint8_t> probe_matched;
  std::vector<uint64_t> cand_build_indices;
  std::vector<size_t> cand_probe_rows;
  std::vector<size_t> direct_unmatched_probes;
  std::vector<size_t> finished_cand_probes;

  // Worker-local stateful executors initialized lazily on first use from
  // `HashJoinState::residual_condition` / `mark_test_expr` (safe across both
  // `HashJoinState::spilled_probe_local`, where those `PhysicalExpr`s are assigned
  // post-ctor, and `AdaptiveInljProbeOp`, where `exec_ctx` is set post-build).
  ExpressionExecutor residual_exec;
  ExpressionExecutor mark_test_exec;
  SelectionVector residual_sel;
  Vector mark_test_vec{LogicalType{TypeId::BOOLEAN}, kStandardVectorSize};

  // Reusable vectorized probe, two-stage prefetch, and column-major
  // gather scratch buffers (worker-local; zero shared mutation across parallel
  // probe threads and zero per-chunk heap allocations after warmup).
  std::vector<uint64_t> probe_hashes;
  std::vector<uint8_t> probe_has_null_key;
  std::vector<uint32_t> valid_probe_rows;
  std::vector<uint32_t> stage1_probe_rows;
  std::vector<uint64_t> stage1_head_ids;
  std::vector<uint64_t> build_gather_ids;
  std::vector<const uint8_t*> gather_row_ptrs;
  SelectionVector probe_out_sel;
  UnifiedVectorFormat key_fmt;
  std::string jsonb_scratch;
  std::vector<uint8_t> semi_mark_state;
  std::vector<uint64_t> single_matched_build;

  void ResetCursor() noexcept {
    has_active_probe_input = false;
    probe_cursor = 0;
    chain_cursor = kNoNext;
    probe_heads.clear();
    probe_matched.clear();
    probe_has_null_key.clear();
  }
};

// Shared compact-row & Grace Hash Join state passed between
// `HashJoinBuildSink` and `HashJoinProbeOp`.
//
// Member Destruction Order Invariant:
//   `tracker` and `spill_scratch_pool` are declared FIRST so all collections,
//   HTs, aux vectors, and spill writers/readers release bytes before their
//   pools destruct; all `SpillBackingFile`, `PartitionedSpillWriter`, and
//   `SpillPartitionHandle` members are declared BEFORE
//   `SpillPartitionHandle::Reader` members, and `Cleanup()` resets readers
//   strictly before releasing handles/writers/backing files.
struct HashJoinState {
  static constexpr size_t kNumPartitions = 16;
  static constexpr uint32_t kMaxPartitionDepth = 4;
  static constexpr uint64_t kNoNext = UINT64_MAX;
  static constexpr uint32_t kPartShift = 56;
  static constexpr uint64_t kPartRowMask = (uint64_t{1} << kPartShift) - 1;
  static constexpr size_t kNullKeyPartIdx = kNumPartitions;
  static_assert(
      kNoNext == TupleDataCollection::kNullRowId,
      "HashJoinState::kNoNext must equal TupleDataCollection::kNullRowId "
      "so unmatched build sentinel vectors pass directly to GatherColumns");

  [[nodiscard]] static constexpr uint64_t PackPartRowId(
      size_t part_idx, uint64_t local_row_id) noexcept {
    return (static_cast<uint64_t>(part_idx) << kPartShift) |
           (local_row_id & kPartRowMask);
  }

  // Flat FIFO bucket list head/tail indices inside `build_tuples`.
  struct KeyBucket {
    uint64_t head = kNoNext;
    uint64_t tail = kNoNext;
  };

  // Independent Radix-partitioned in-memory build sub-table populated in
  // parallel by `HashJoinBuildSink::CombineAndFinalizeParallel`.
  // `part_tracker` is declared FIRST so `build_tuples` and `build_ht` release
  // tracked bytes strictly before `part_tracker` destructs.
  struct BuildPartition {
    explicit BuildPartition(
        std::shared_ptr<QueryMemoryPool> query_pool,
        uint64_t work_mem_bytes = 0, bool is_spillable = true,
        std::shared_ptr<SpillableStageGroup> stage_group = nullptr)
        : part_tracker(std::move(query_pool), work_mem_bytes, is_spillable,
                       std::move(stage_group)),
          build_ht(&part_tracker) {}

    explicit BuildPartition(
        RootMemoryPool* root = nullptr, uint64_t work_mem_bytes = 0,
        bool is_spillable = true, MemoryClass mem_class = MemoryClass::STANDARD,
        std::shared_ptr<SpillableStageGroup> stage_group = nullptr)
        : part_tracker(root, work_mem_bytes, is_spillable, mem_class,
                       std::move(stage_group)),
          build_ht(&part_tracker) {}
    ~BuildPartition() noexcept { Reset(); }

    BuildPartition(const BuildPartition&) = delete;
    BuildPartition& operator=(const BuildPartition&) = delete;

    void SyncAuxTrackedBytes() noexcept {
      const uint64_t want =
          static_cast<uint64_t>(key_buckets.capacity()) * sizeof(KeyBucket) +
          static_cast<uint64_t>(next_in_chain.capacity()) * sizeof(uint64_t) +
          static_cast<uint64_t>(build_matched_count) *
              sizeof(std::atomic<uint8_t>);
      if (want > tracked_aux_bytes) {
        part_tracker.Reserve(want - tracked_aux_bytes);
      } else if (tracked_aux_bytes > want) {
        part_tracker.Release(tracked_aux_bytes - want);
      }
      tracked_aux_bytes = want;
    }

    void ReleaseHashIndex() noexcept {
      build_ht.Reset();
      std::vector<KeyBucket>().swap(key_buckets);
      std::vector<uint64_t>().swap(next_in_chain);
      SyncAuxTrackedBytes();
    }

    void Reset() noexcept {
      build_ht.Reset();
      std::vector<KeyBucket>().swap(key_buckets);
      std::vector<uint64_t>().swap(next_in_chain);
      build_matched.reset();
      build_matched_count = 0;
      SyncAuxTrackedBytes();
      if (build_tuples != nullptr) {
        build_tuples->Reset();
      }
    }

    OperatorMemoryPool part_tracker;
    std::unique_ptr<TupleDataCollection> build_tuples;
    LinearProbingHashTable build_ht;
    std::vector<KeyBucket> key_buckets;
    std::vector<uint64_t> next_in_chain;
    std::unique_ptr<std::atomic<uint8_t>[]> build_matched;
    size_t build_matched_count = 0;
    uint64_t tracked_aux_bytes = 0;
  };

  struct PendingPair {
    SpillPartitionHandle build_part;
    SpillPartitionHandle probe_part;
    uint32_t depth = 0;
  };

  explicit HashJoinState(const ExecContext* ctx = nullptr,
                         detail::PipelineTelemetryTable* tel = nullptr,
                         const PhysicalPlanNode* node = nullptr,
                         uint64_t work_mem_override = 0);
  ~HashJoinState() noexcept;

  HashJoinState(const HashJoinState&) = delete;
  HashJoinState& operator=(const HashJoinState&) = delete;

  void InitLayouts(std::vector<LogicalType> key_col_types);
  void InitResidualChunkFor(DataChunk* target_cand_chunk) const;
  void InitResidualChunk();
  void SyncAuxTrackedBytes() noexcept;
  void ReleaseInMemoryBuild() noexcept;
  void ReportTelemetry() noexcept;
  void Cleanup() noexcept;

  // Allocates a zero-initialized fixed-size atomic match bitmap sized to
  // `count` build rows once build materialization completes (either in
  // `HashJoinBuildSink::Finalize()` or per spilled partition in
  // `NextSpilledOutputChunk`), updating `tracker` via `SyncAuxTrackedBytes()`.
  void AllocateBuildMatched(size_t count);

  // Returns true iff at least one non-disqualified build key exists in memory
  // across either the single `build_ht` or `in_mem_partitions[0..15]`.
  [[nodiscard]] bool HasAnyInMemoryBuildKeys() const noexcept {
    if (!use_partitioned_build) {
      return !build_ht.Empty();
    }
    for (const auto& part : in_mem_partitions) {
      if (part != nullptr && !part->build_ht.Empty()) {
        return true;
      }
    }
    return false;
  }

  // O(1) compact build-row lookup supporting both single-HT `build_tuples` and
  // 16-partition packed row IDs (`kNullKeyPartIdx` maps to NULL-key build rows
  // in `build_tuples`).
  [[nodiscard]] const uint8_t* BuildRowPtr(uint64_t row_id) const noexcept {
    if (!use_partitioned_build) {
      return build_tuples->RowPtr(row_id);
    }
    const size_t p = static_cast<size_t>(row_id >> kPartShift);
    const uint64_t lid = row_id & kPartRowMask;
    if (p == kNullKeyPartIdx) {
      return build_tuples->RowPtr(lid);
    }
    return in_mem_partitions[p]->build_tuples->RowPtr(lid);
  }

  // Advances along a duplicate-key FIFO chain, returning `kNoNext` at tail.
  [[nodiscard]] uint64_t NextInChain(uint64_t row_id) const noexcept {
    if (!use_partitioned_build) {
      return next_in_chain[static_cast<size_t>(row_id)];
    }
    const size_t p = static_cast<size_t>(row_id >> kPartShift);
    const uint64_t lid = row_id & kPartRowMask;
    const uint64_t nxt =
        in_mem_partitions[p]->next_in_chain[static_cast<size_t>(lid)];
    return (nxt == kNoNext) ? kNoNext : PackPartRowId(p, nxt);
  }

  // Column-major vectorized build gather supporting both single `build_tuples`
  // and 16-partition packed build row IDs (`kNullRowId` emits SQL NULLs).
  void GatherBuildColumns(std::span<const uint64_t> row_ids,
                          size_t src_col_offset, size_t col_count,
                          DataChunk* dst, size_t dst_row_offset,
                          size_t dst_col_offset,
                          std::vector<const uint8_t*>* ptr_scratch) const;

  // Marks build row `b_idx` matched using read-before-write relaxed atomics so
  // concurrent parallel probe workers avoid MESI cache-line ping-pong on hot
  // build keys. Visibility into coordinator `Drain()` is guaranteed by the
  // mutex/CV join barrier at the end of `CooperativeScheduler::RunParallel()`.
  void MarkBuildMatched(uint64_t b_idx) const noexcept {
    if (use_partitioned_build) {
      const size_t p = static_cast<size_t>(b_idx >> kPartShift);
      const uint64_t lid = b_idx & kPartRowMask;
      if (p < in_mem_partitions.size() && in_mem_partitions[p] != nullptr &&
          in_mem_partitions[p]->build_matched != nullptr) {
        std::atomic<uint8_t>& slot =
            in_mem_partitions[p]->build_matched[static_cast<size_t>(lid)];
        if (slot.load(std::memory_order_relaxed) == 0) {
          slot.store(1, std::memory_order_relaxed);
        }
      }
      return;
    }
    if (build_matched == nullptr) {
      return;
    }
    std::atomic<uint8_t>& slot = build_matched[static_cast<size_t>(b_idx)];
    if (slot.load(std::memory_order_relaxed) == 0) {
      slot.store(1, std::memory_order_relaxed);
    }
  }

  // Returns true iff build row `b_idx` was matched by at least one probe row.
  [[nodiscard]] bool IsBuildMatched(uint64_t b_idx) const noexcept {
    if (use_partitioned_build) {
      const size_t p = static_cast<size_t>(b_idx >> kPartShift);
      const uint64_t lid = b_idx & kPartRowMask;
      if (p == kNullKeyPartIdx) {
        return build_matched != nullptr &&
               build_matched[static_cast<size_t>(lid)].load(
                   std::memory_order_relaxed) != 0;
      }
      return p < in_mem_partitions.size() && in_mem_partitions[p] != nullptr &&
             in_mem_partitions[p]->build_matched != nullptr &&
             in_mem_partitions[p]->build_matched[static_cast<size_t>(lid)].load(
                 std::memory_order_relaxed) != 0;
    }
    return build_matched != nullptr &&
           build_matched[static_cast<size_t>(b_idx)].load(
               std::memory_order_relaxed) != 0;
  }

  // Merges parallel worker-local build states into `*this` before `Finalize()`.
  [[nodiscard]] Status CombineBuildStates(
      std::vector<std::shared_ptr<HashJoinState>>* local_states);

  // Prepares spilled `(build, probe)` partition pairs for streaming join
  // draining (idempotent; called by `HashJoinProbeOp::Drain()` and
  // `HashJoinProbeOp::PrepareParallelDrain()`).
  [[nodiscard]] Status PrepareSpilledPairs();

  // Lazily allocates all `kNumPartitions` depth-0 probe partition files once
  // before sequential or parallel spilled probe partitioning begins.
  void EnsureProbePartitionsInitialized();

  // Shared two-stage prefetching batch probe populating `local->probe_heads`
  // (`head_id` or `kNoNext`) and `local->probe_has_null_key` (`0`/`1`) across
  // rows `[0 .. input_count)` via `HashVectorTupleBatch`, SwissTable
  // `PrefetchGroup` + `FindSingleHashCandidate`, and build-row prefetching.
  void ProbeKeysBatch(std::span<const Vector> key_vecs, size_t input_count,
                      uint64_t hash_seed, HashJoinProbeLocalState* local) const;

  // Shared vectorized probe core operating over `(key_vecs, probe_payload_vecs)`
  // against the currently resident `build_tuples` / `build_ht`. When
  // `NeedsBuildMatchedBitmap()` holds (`LEFT`, `FULL`, `RIGHT_SEMI`,
  // `RIGHT_ANTI`), matched build rows are marked lock-free via
  // `MarkBuildMatched()`.
  [[nodiscard]] Result<OperatorResult> ProbeBatch(
      std::span<const Vector> key_vecs,
      std::span<const Vector> probe_payload_vecs, size_t input_count,
      DataChunk* output, uint64_t hash_seed,
      HashJoinProbeLocalState* local) const;

  [[nodiscard]] Result<OperatorResult> ProbeSemiAntiBatch(
      std::span<const Vector> key_vecs,
      std::span<const Vector> probe_payload_vecs, size_t input_count,
      DataChunk* output, uint64_t hash_seed,
      HashJoinProbeLocalState* local) const;

  [[nodiscard]] Result<OperatorResult> ProbeMarkBatch(
      std::span<const Vector> key_vecs,
      std::span<const Vector> probe_payload_vecs, size_t input_count,
      DataChunk* output, uint64_t hash_seed,
      HashJoinProbeLocalState* local) const;

  [[nodiscard]] Result<OperatorResult> ProbeSingleBatch(
      std::span<const Vector> key_vecs,
      std::span<const Vector> probe_payload_vecs, size_t input_count,
      DataChunk* output, uint64_t hash_seed,
      HashJoinProbeLocalState* local) const;

  [[nodiscard]] bool IsRightSemi() const noexcept {
    return join_type == JoinType::SEMI && output_build_first;
  }

  [[nodiscard]] bool IsRightAnti() const noexcept {
    return join_type == JoinType::ANTI && output_build_first;
  }

  [[nodiscard]] bool IsFlippedSemiOrAnti() const noexcept {
    return IsRightSemi() || IsRightAnti();
  }

  // True iff probing must mark matching build rows in `build_matched`
  // (`LEFT`, `FULL`, `RIGHT_SEMI`, `RIGHT_ANTI`).
  [[nodiscard]] bool NeedsBuildMatchedBitmap() const noexcept {
    return build_outer || IsFlippedSemiOrAnti();
  }

  // True iff unmatched and NULL-key build rows survive (`LEFT`, `FULL`,
  // `RIGHT_ANTI`). Strictly false for `RIGHT_SEMI`, where NULL-key and
  // unmatched outer build rows must be dropped.
  [[nodiscard]] bool PreservesUnmatchedBuild() const noexcept {
    return build_outer || IsRightAnti();
  }

  // True iff post-probe `Drain()` streams output rows from build tuples.
  [[nodiscard]] bool NeedsFinalBuildEmit() const noexcept {
    return NeedsBuildMatchedBitmap();
  }

  [[nodiscard]] bool PreservesUnmatchedProbe() const noexcept {
    return probe_outer ||
           (join_type == JoinType::ANTI && !output_build_first) ||
           join_type == JoinType::MARK || join_type == JoinType::SINGLE;
  }

  [[nodiscard]] bool NeedsCrossSliceProbeTracking() const noexcept {
    return PreservesUnmatchedProbe() ||
           (join_type == JoinType::SEMI && !output_build_first);
  }

  // Returns true iff this build table feeds a right-build `SEMI`/`ANTI` join
  // whose predicate is pure key-equality (no residual or mark expression).
  // Duplicate build keys carry identical existence semantics and zero output
  // columns, so omitting repeat keys reduces build memory and prevents spill
  // while `total_build_rows` continues tracking total input rows. Strictly
  // gated on `!output_build_first` so flipped outer builds keep multiplicity.
  [[nodiscard]] bool CanDeduplicateBuildKeys() const noexcept {
    return !output_build_first &&
           (join_type == JoinType::SEMI || join_type == JoinType::ANTI) &&
           residual_condition == nullptr && !has_residual_condition &&
           mark_test_expr == nullptr;
  }

  void AllocateSkewProbeState(uint64_t probe_rows, Status* out_status) noexcept;
  void ReleaseSkewProbeBitmap() noexcept;
  void ReleaseSkewSliceState() noexcept;

  void ResetActiveProbeCursor() noexcept { spilled_probe_local.ResetCursor(); }

  // Streams the next output batch across spilled Grace Hash Join partition
  // pairs, unmatched build rows, and `null_key_build_handle`.
  [[nodiscard]] Result<SourceResult> NextSpilledOutputChunk(DataChunk* output);

  // Evaluates `SEMI`/`ANTI`/`MARK`/`SINGLE` against the active build slice when
  // single-key skew / max-depth forces bounded BNL multi-slice streaming.
  [[nodiscard]] Result<OperatorResult> ProbeSkewSliceSpecialBatch(
      std::span<const Vector> key_vecs,
      std::span<const Vector> probe_payload_vecs, size_t input_count,
      DataChunk* output, uint64_t hash_seed, uint64_t probe_start_row,
      HashJoinProbeLocalState* local);

  OperatorMemoryPool tracker;
  OperatorMemoryPool spill_scratch_pool;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;
  std::string spill_dir;

  JoinType join_type = JoinType::INNER;
  bool build_outer = false;
  bool probe_outer = false;
  bool output_build_first = true;
  std::vector<LogicalType> key_types;
  std::vector<LogicalType> build_types;
  std::vector<LogicalType> probe_types;
  std::vector<LogicalType> output_types;

  RowLayout key_layout;
  RowLayout build_layout;
  RowLayout probe_layout;
  bool layouts_initialized = false;

  std::unique_ptr<PhysicalExpr> residual_condition;
  // Set eagerly at pipeline-build / adaptive-switch time BEFORE
  // `HashJoinBuildSink::Consume()` executes so `CanDeduplicateBuildKeys()`
  // knows whether `HashJoinProbeOp` will later attach `residual_condition`.
  bool has_residual_condition = false;

  std::vector<bool> null_safe_keys;
  std::unique_ptr<PhysicalExpr> mark_test_expr;
  bool mark_null_aware = false;
  bool mark_uncorrelated_equi = false;
  uint64_t total_build_rows = 0;
  bool build_has_null_key = false;

  std::vector<RuntimeFilterBuildSpec> rf_builds;
  std::vector<std::shared_ptr<RuntimeFilterState>> spilled_rf_states;

  std::unique_ptr<TupleDataCollection> build_tuples;
  LinearProbingHashTable build_ht;
  std::vector<KeyBucket> key_buckets;
  std::vector<uint64_t> next_in_chain;
  std::unique_ptr<std::atomic<uint8_t>[]> build_matched;
  size_t build_matched_count = 0;
  uint64_t tracked_aux_bytes = 0;

  // Radix-partitioned in-memory build tables (empty on sequential / small-build
  // stages to uphold Guardrail G1 zero overhead).
  std::vector<std::unique_ptr<BuildPartition>> in_mem_partitions;
  bool use_partitioned_build = false;

  // Spilled Grace-Hash partition writers & handles (declared BEFORE all
  // `Reader`s so open readers destruct before backing handles/writers).
  // `build_partitions` and `null_key_build_writer` share ONE
  // `build_spill_file` per worker/coordinator (strictly 1 OS fd per worker,
  // even on `LEFT`/`FULL`/`RIGHT_ANTI` joins with NULL build keys).
  std::shared_ptr<SpillBackingFile> build_spill_file;
  PartitionedSpillWriter build_partitions;
  PartitionedSpillWriter null_key_build_writer;
  // Fixed `kNumPartitions`-slot handles indexed by `part_idx` after build
  // `Finalize()` so `HashJoinProbeOp::PartitionSpilledProbeBatch` checks
  // `build_part_handles[part_idx].Empty()` in O(1) before `PrepareSpilledPairs`
  // compacts and prunes them into `pending_pairs`.
  std::vector<SpillPartitionHandle> build_part_handles;
  SpillPartitionHandle null_key_build_handle;
  PartitionedSpillWriter probe_partitions;
  std::vector<PendingPair> pending_pairs;

  enum class SpillPhase : uint8_t {
    UNINITIALIZED = 0,
    LOAD_NEXT_PAIR,
    LOAD_NEXT_BUILD_SLICE,
    STREAM_EMPTY_PROBE_BUILD,
    STREAM_EMPTY_BUILD_PROBE,
    PROBE_ACTIVE_PAIR,
    EMIT_UNMATCHED_BUILD,
    EMIT_SKEW_UNMATCHED_PROBE,
    STREAM_NULL_KEY_BUILD,
    DONE,
  };

  SpillPhase spill_phase = SpillPhase::UNINITIALIZED;
  SpillPartitionHandle active_build_part;
  SpillPartitionHandle active_probe_part;
  uint32_t active_pair_depth = 0;
  uint64_t active_pair_seed = 0;
  uint64_t active_unmatched_build_cursor = 0;

  SpillPartitionHandle::Reader active_build_reader;
  SpillPartitionHandle::Reader active_probe_reader;
  SpillPartitionHandle::Reader null_key_build_reader;

  HashJoinProbeLocalState spilled_probe_local;
  DataChunk spilled_probe_chunk;
  bool spilled_probe_batch_active = false;
  uint64_t spilled_probe_batch_start_row = 0;

  // Bounded BNL build-slice state for un-splittable single-key skew or
  // `depth >= kMaxPartitionDepth` partitions exceeding `work_mem` / query cap.
  bool skew_slice_mode = false;
  bool skew_slice_has_more = false;
  bool suppress_unmatched_probe = false;
  std::vector<uint8_t> skew_probe_state;
  uint64_t tracked_skew_probe_bytes = 0;
  uint64_t skew_probe_row_cursor = 0;
  uint64_t skew_slice_count = 0;
  uint64_t skew_max_build_rows = 0;

  uint64_t reported_spilled_bytes = 0;
  uint64_t reported_spilled_uncompressed_bytes = 0;
  uint32_t reported_spill_runs = 0;
  bool spilled = false;
  bool pairs_prepared = false;
  bool build_finalized = false;
  bool closed = false;
  // Set `true` ONLY on worker-local `HashJoinState`s owned by
  // `SpilledHashJoinDrainWorkerOp` so finishing one claimed `PendingPair`
  // returns `SourceResult::FINISHED` without closing `local_state_`.
  bool keep_open_on_empty_pairs = false;

  // Parallel spilled Grace-Hash synchronization:
  //   - `probe_part_mu`: 16-way lock striping protecting chunk-batched writes
  //     into `probe_partitions.AppendRecord(p, ...)` during parallel probe
  //     partitioning.
  //   - `parallel_drain_mu`: protects claiming/pushing `pending_pairs` during
  //     concurrent partition-pair draining.
  //   - `parallel_null_key_claimed`: guarantees `null_key_build_handle` is
  //     emitted at most once across concurrent drain workers.
  std::array<std::mutex, kNumPartitions> probe_part_mu;
  std::mutex parallel_drain_mu;
  std::atomic<bool> parallel_null_key_claimed{false};
};

// Build-side pipeline sink materializing `children[0]` rows into `HashJoinState`
// (`TupleDataCollection` + `LinearProbingHashTable`), transitioning to 16-way
// Grace-Hash partitioning when `work_mem` is exceeded.
class HashJoinBuildSink final
    : public ParallelSinkBase<HashJoinBuildSink, SinkKind::HASH_JOIN_BUILD> {
 public:
  HashJoinBuildSink(std::shared_ptr<HashJoinState> state,
                    std::vector<std::unique_ptr<PhysicalExpr>> build_keys,
                    const ExecContext* exec_ctx = nullptr,
                    uint64_t build_estimated_rows = 0);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] std::unique_ptr<PhysicalSink> CreateWorkerSink() const override;

  [[nodiscard]] const std::shared_ptr<HashJoinState>& state() const noexcept {
    return state_;
  }

 protected:
  [[nodiscard]] Status CombineTypedWorkers(
      std::span<HashJoinBuildSink*> worker_sinks) override;
  [[nodiscard]] Result<bool> CombineAndFinalizeTypedParallel(
      std::span<HashJoinBuildSink*> worker_sinks,
      uint32_t effective_workers) override;

 private:
  [[nodiscard]] Status TransitionBuildToSpill(std::string* jsonb_scratch,
                                              std::string* spill_buf);

  std::shared_ptr<HashJoinState> state_;
  std::vector<std::unique_ptr<PhysicalExpr>> build_keys_;
  const ExecContext* exec_ctx_ = nullptr;
  uint64_t build_estimated_rows_ = 0;

  // Persistent worker-local stateful key executor and reusable key/combined
  // vectors (declared AFTER `build_keys_` so `build_key_exec_` destructs
  // before the referenced `PhysicalExpr` ASTs). Shared upstream references are
  // cleared via `ReleaseSharedRef()` on every `Consume()` exit.
  ExpressionExecutor build_key_exec_;
  std::vector<Vector> key_vecs_;
  std::vector<Vector> combined_cols_;

  // Reusable batch-hashing and spill scratch buffers avoiding per-chunk heap
  // allocations during `Consume()`.
  std::vector<uint64_t> build_hashes_;
  UnifiedVectorFormat build_key_fmt_;
  std::string build_jsonb_scratch_;
  std::string build_spill_buf_;
};

// Streaming hash-probe operator supporting ALL 8 join types (`INNER`, `LEFT`,
// `RIGHT`, `FULL`, `SEMI`, `ANTI`, `MARK`, and `SINGLE`), `output_build_first`
// column ordering, optional `residual_condition` filtering, unbounded fan-out
// via `HAVE_MORE_OUTPUT`, and post-EOF draining via `Drain()` (both in-memory
// `LEFT`/`FULL` unmatched build emission and spilled Grace Hash Join pairs).
class HashJoinProbeOp final : public PhysicalOperator {
 public:
  HashJoinProbeOp(std::shared_ptr<HashJoinState> state,
                  std::vector<std::unique_ptr<PhysicalExpr>> probe_keys,
                  std::unique_ptr<PhysicalExpr> residual_condition,
                  const ExecContext* exec_ctx = nullptr,
                  bool owns_shared_cleanup = true);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return state_->output_types;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;
  [[nodiscard]] Result<OperatorResult> Drain(DataChunk* output) override;
  void Close() noexcept override;

  // Native parallel operator contract:
  //   - In-memory: lock-free concurrent probing; coordinator post-parallel
  //     `Drain()` emits unmatched `LEFT`/`FULL` build rows.
  //   - Spilled: chunk-batched 16-way lock-striped probe partitioning followed
  //     by concurrent Grace-Hash partition-pair draining with worker-scaled
  //     `work_mem = max(kMinWorkMemBytes, parent_work_mem / drain_workers)`.
  [[nodiscard]] bool SupportsParallel() const noexcept override {
    return state_ != nullptr && state_->build_finalized;
  }
  [[nodiscard]] std::unique_ptr<PhysicalOperator> CloneForWorker()
      const override;

  [[nodiscard]] bool IsSpilled() const noexcept {
    return state_ != nullptr && state_->spilled;
  }

  [[nodiscard]] bool NeedsParallelDrain() const noexcept override {
    return state_ != nullptr &&
           (state_->spilled || state_->NeedsFinalBuildEmit());
  }

  [[nodiscard]] bool SupportsConcurrentParallelDrain() const noexcept override {
    return state_ != nullptr && state_->spilled;
  }

  [[nodiscard]] Result<uint32_t> PrepareParallelDrain(
      uint32_t max_workers) override;

  [[nodiscard]] std::unique_ptr<PhysicalOperator> CreateParallelDrainWorker(
      uint32_t drain_workers) override;

 private:
  [[nodiscard]] Result<OperatorResult> PartitionSpilledProbeBatch(
      const DataChunk& input, DataChunk* output);

  std::shared_ptr<HashJoinState> state_;
  std::vector<std::unique_ptr<PhysicalExpr>> probe_keys_;
  const ExecContext* exec_ctx_ = nullptr;
  bool owns_shared_cleanup_ = true;
  bool in_mem_drain_started_ = false;
  size_t in_mem_drain_part_idx_ = 0;
  uint64_t in_mem_build_cursor_ = 0;

  // Persistent worker-local stateful probe-key executor and probe cursor state
  // (declared AFTER `state_` and `probe_keys_` so state trees destruct before
  // any referenced `PhysicalExpr` ASTs).
  ExpressionExecutor probe_key_exec_;
  HashJoinProbeLocalState probe_local_;
  std::vector<Vector> active_key_vecs_;
  std::vector<Vector> combined_probe_;

  // Reusable per-worker chunk staging buckets for 16-way lock-striped spilled
  // probe partitioning (`owns_shared_cleanup_ == false`).
  std::array<std::vector<std::string>, HashJoinState::kNumPartitions>
      worker_part_batches_;
};

// Shared right-side compact materialization and match tracking state for
// `PhysicalNestedLoopJoin`.
struct NestedLoopJoinState {
  explicit NestedLoopJoinState(const ExecContext* ctx = nullptr,
                               detail::PipelineTelemetryTable* tel = nullptr,
                               const PhysicalPlanNode* node = nullptr);
  ~NestedLoopJoinState() noexcept;

  NestedLoopJoinState(const NestedLoopJoinState&) = delete;
  NestedLoopJoinState& operator=(const NestedLoopJoinState&) = delete;

  void ReportTelemetry() noexcept;
  void Cleanup() noexcept;
  [[nodiscard]] Status AppendProbeOutputChunk(const DataChunk& chunk);
  [[nodiscard]] Status SpillProbeOutputToDisk();
  [[nodiscard]] bool CanSpillProbeOutput() const noexcept;

  // Declared strictly FIRST so all collections and `SpillStream`s release
  // memory before their owning `OperatorMemoryPool` destructs.
  OperatorMemoryPool tracker;
  OperatorMemoryPool probe_spill_tracker;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;

  JoinType join_type = JoinType::INNER;
  bool left_outer = false;
  bool right_outer = false;
  std::vector<LogicalType> left_types;
  std::vector<LogicalType> right_types;
  std::vector<LogicalType> output_types;

  RowLayout right_layout;
  std::unique_ptr<TupleDataCollection> right_tuples;
  std::vector<uint8_t> right_matched;
  uint64_t tracked_matched_bytes = 0;

  // Memory-tracked and spillable `RIGHT`/`FULL` probe-phase output buffer
  // backed by `TupleDataCollection` and `SpillStream`.
  std::string spill_dir;
  RowLayout probe_output_layout;
  bool probe_output_layout_init = false;
  std::unique_ptr<TupleDataCollection> probe_output_tuples;
  SpillStream probe_spill_file;
  std::string probe_ser_buf;
  bool probe_spilled = false;
  uint64_t probe_output_row_count = 0;
  uint64_t reported_spilled_bytes = 0;
  uint64_t reported_spilled_uncompressed_bytes = 0;
  uint32_t reported_spill_runs = 0;

  bool build_finalized = false;
  bool probe_finalized = false;
  bool closed = false;
};

// Right-side build sink materializing `children[1]` rows into compact
// `TupleDataCollection` storage for nested-loop join.
class NestedLoopBuildSink final : public PhysicalSink {
 public:
  explicit NestedLoopBuildSink(std::shared_ptr<NestedLoopJoinState> state,
                               const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  std::shared_ptr<NestedLoopJoinState> state_;
  const ExecContext* exec_ctx_ = nullptr;
};

// Streaming nested-loop probe operator evaluating `CROSS`, `SEMI`, `ANTI`,
// `MARK`, `SINGLE`, or arbitrary non-equi `condition` predicates.
class NestedLoopProbeOp final : public PhysicalOperator {
 public:
  NestedLoopProbeOp(std::shared_ptr<NestedLoopJoinState> state,
                    std::unique_ptr<PhysicalExpr> condition,
                    const ExecContext* exec_ctx = nullptr,
                    std::unique_ptr<PhysicalExpr> mark_test_expr = nullptr,
                    bool mark_null_aware = false);

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return state_->output_types;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;
  void Close() noexcept override;

 private:
  [[nodiscard]] Result<OperatorResult> ExecuteSemiAnti(const DataChunk& input,
                                                       DataChunk* output);
  [[nodiscard]] Result<OperatorResult> ExecuteMark(const DataChunk& input,
                                                   DataChunk* output);
  [[nodiscard]] Result<OperatorResult> ExecuteSingle(const DataChunk& input,
                                                     DataChunk* output);
  void ResetInputCursor() noexcept;

  std::shared_ptr<NestedLoopJoinState> state_;
  std::unique_ptr<PhysicalExpr> condition_;
  std::unique_ptr<PhysicalExpr> mark_test_expr_;
  bool mark_null_aware_ = false;
  const ExecContext* exec_ctx_ = nullptr;

  // Persistent stateful executors and scratch outputs declared AFTER
  // `condition_` and `mark_test_expr_`.
  ExpressionExecutor cond_exec_;
  ExpressionExecutor mark_exec_;
  SelectionVector cond_sel_;
  Vector mark_vec_{LogicalType{TypeId::BOOLEAN}, kStandardVectorSize};

  bool has_active_input_ = false;
  size_t left_cursor_ = 0;
  uint64_t right_cursor_ = 0;
  std::vector<uint8_t> left_matched_;

  DataChunk cand_chunk_;
  std::vector<size_t> cand_left_rows_;
  std::vector<uint64_t> cand_right_indices_;
  std::vector<size_t> finished_left_rows_;
};

// Probe-side sink used when `state_->right_outer == true` (`RIGHT` or `FULL`).
class NestedLoopProbeSink final : public PhysicalSink {
 public:
  NestedLoopProbeSink(std::shared_ptr<NestedLoopJoinState> state,
                      std::unique_ptr<PhysicalExpr> condition,
                      const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  std::shared_ptr<NestedLoopJoinState> state_;
  NestedLoopProbeOp probe_op_;
  const ExecContext* exec_ctx_ = nullptr;
};

// Downstream source emitting probe-phase batches followed by unmatched right
// build rows (NULL-padded on left columns) for `RIGHT` / `FULL` nested-loop
// joins.
class NestedLoopUnmatchedSource final : public PhysicalSource {
 public:
  NestedLoopUnmatchedSource(std::shared_ptr<NestedLoopJoinState> state,
                            std::vector<LogicalType> output_types);
  ~NestedLoopUnmatchedSource() noexcept override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  std::shared_ptr<NestedLoopJoinState> state_;
  std::vector<LogicalType> output_types_;
  std::optional<SpillStream::Reader> probe_spill_reader_;
  uint64_t probe_row_cursor_ = 0;
  uint64_t right_cursor_ = 0;
};

// Streaming Index Nested Loop Join probe operator.
class IndexNestedLoopProbeOp final : public PhysicalOperator {
 public:
  IndexNestedLoopProbeOp(
      JoinType join_type, bool output_outer_first,
      std::vector<LogicalType> outer_types,
      std::vector<LogicalType> inner_types,
      std::vector<LogicalType> output_types,
      std::shared_ptr<const TableCatalogEntry> inner_table,
      PhysicalIndexScanSpec inner_spec,
      std::vector<uint32_t> inner_projected_cols,
      std::unique_ptr<PhysicalExpr> inner_residual_filter,
      std::unique_ptr<PhysicalExpr> residual_condition, const Transaction* txn,
      const ExecContext* exec_ctx = nullptr,
      detail::PipelineTelemetryTable* telemetry = nullptr,
      const PhysicalPlanNode* inner_plan_node = nullptr,
      std::optional<ScanReadOptions> inner_read_opts_override = std::nullopt,
      std::vector<RuntimeFilterProbeSpec> inner_rf_probes = {});

  ~IndexNestedLoopProbeOp() override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;

  void Close() noexcept override;

 private:
  struct EvaluatedRangeVectors {
    std::vector<Vector> eq_vecs;
    std::vector<size_t> eq_expr_indices;
    std::optional<Vector> low_vec;
    std::optional<size_t> low_expr_idx;
    bool low_inclusive = true;
    std::optional<Vector> high_vec;
    std::optional<size_t> high_expr_idx;
    bool high_inclusive = true;
    bool is_point_lookup = false;
  };

  void ReleaseChunkRangeRefs() noexcept;
  [[nodiscard]] Status EvaluateChunkRanges(const DataChunk& input);
  [[nodiscard]] std::vector<PhysicalIndexScan::ResolvedRange> SliceRowRanges(
      size_t outer_row) const;
  [[nodiscard]] Status EvaluateInnerFilter();
  [[nodiscard]] Result<bool> EvaluateJoinResidual(const DataChunk& outer_chunk,
                                                  size_t outer_row,
                                                  size_t inner_row);
  void AppendMatchedRow(const DataChunk& outer_chunk, size_t outer_row,
                        size_t inner_row, DataChunk* output,
                        size_t out_row) const;
  void AppendUnmatchedOuterRow(const DataChunk& outer_chunk, size_t outer_row,
                               DataChunk* output, size_t out_row) const;

  JoinType join_type_ = JoinType::INNER;
  bool output_outer_first_ = true;
  std::vector<LogicalType> outer_types_;
  std::vector<LogicalType> inner_types_;
  std::vector<LogicalType> output_types_;

  PhysicalIndexScanSpec lookup_spec_;
  std::unique_ptr<PhysicalExpr> inner_residual_filter_;
  std::unique_ptr<PhysicalExpr> residual_condition_;
  PhysicalIndexScan inner_scan_;
  const ExecContext* exec_ctx_ = nullptr;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* inner_plan_node_ = nullptr;

  // Persistent stateful executors declared AFTER `lookup_spec_`,
  // `inner_residual_filter_`, and `residual_condition_` so their state trees
  // destruct strictly before the referenced `PhysicalExpr` ASTs.
  ExpressionExecutor range_exec_;
  ExpressionExecutor inner_filter_exec_;
  ExpressionExecutor residual_exec_;
  bool range_exec_valid_ = true;
  Vector inner_filter_vec_{LogicalType{TypeId::BOOLEAN}, kStandardVectorSize};
  Vector residual_out_{LogicalType{TypeId::BOOLEAN}, 1};

  bool has_active_input_ = false;
  size_t outer_cursor_ = 0;
  bool probe_active_ = false;
  bool inner_scan_exhausted_ = false;
  bool outer_matched_ = false;

  std::vector<EvaluatedRangeVectors> chunk_range_vecs_;
  DataChunk inner_chunk_;
  size_t inner_row_cursor_ = 0;
  std::vector<uint8_t> inner_filter_passed_;
  // Chunk-level BKA mapping from outer row index (`[0 .. input.size())`) to
  // its deduplicated inner row index in `inner_chunk_` (or `kNoMatch`).
  std::vector<uint32_t> bka_outer_to_inner_;
  DataChunk residual_cand_chunk_;
};

// Callback probing the exact finalized output row count of an upstream
// materialized breaker stage (`std::nullopt` when spilled/streaming count is
// not known upfront).
using MaterializedRowCountFn = std::function<std::optional<uint64_t>()>;

// Stage-boundary AQE-2 operator wrapping `IndexNestedLoopProbeOp`:
// before probing the first outer chunk, compares the exact materialized outer
// row count against the optimizer estimate and switches to an in-place
// streaming `HashJoin` (built on the inner table via `PhysicalSeqScan`) when
// outer cardinality exploded (`>= 256` rows, `>= 4x` underestimate, and
// `hj_cost < inlj_cost * 0.80`).
class AdaptiveInljProbeOp final : public PhysicalOperator {
 public:
  AdaptiveInljProbeOp(JoinType join_type, bool output_outer_first,
                      std::vector<LogicalType> outer_types,
                      std::vector<LogicalType> inner_types,
                      std::vector<LogicalType> output_types,
                      std::shared_ptr<const TableCatalogEntry> inner_table,
                      PhysicalIndexScanSpec inner_spec,
                      std::vector<uint32_t> inner_projected_cols,
                      std::unique_ptr<PhysicalExpr> inner_residual_filter,
                      std::unique_ptr<PhysicalExpr> residual_condition,
                      double estimated_outer_rows,
                      MaterializedRowCountFn outer_row_count_fn,
                      Transaction* txn, const ExecContext* exec_ctx,
                      detail::PipelineTelemetryTable* telemetry,
                      const PhysicalPlanNode* inlj_plan_node,
                      const PhysicalPlanNode* inner_plan_node,
                      AdaptiveJoinCostSpec cost_spec = {},
                      std::vector<RuntimeFilterProbeSpec> inner_rf_probes = {});

  ~AdaptiveInljProbeOp() override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;
  [[nodiscard]] Result<OperatorResult> Drain(DataChunk* output) override;
  void Close() noexcept override;

 private:
  [[nodiscard]] Status EnsureModeDecided();
  void RemapHashJoinOutput(const DataChunk& hj_chunk, DataChunk* output) const;

  JoinType join_type_ = JoinType::INNER;
  bool output_outer_first_ = true;
  std::vector<LogicalType> outer_types_;
  std::vector<LogicalType> inner_types_;
  std::vector<LogicalType> output_types_;

  std::shared_ptr<const TableCatalogEntry> inner_table_;
  PhysicalIndexScanSpec inner_spec_;
  std::vector<uint32_t> inner_projected_cols_;
  std::unique_ptr<PhysicalExpr> inner_residual_filter_;
  std::unique_ptr<PhysicalExpr> residual_condition_;
  double estimated_outer_rows_ = 1.0;
  MaterializedRowCountFn outer_row_count_fn_;

  Transaction* txn_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* inlj_plan_node_ = nullptr;
  const PhysicalPlanNode* inner_plan_node_ = nullptr;
  AdaptiveJoinCostSpec cost_spec_;
  std::vector<RuntimeFilterProbeSpec> inner_rf_probes_;

  bool decided_ = false;
  bool switched_to_hash_join_ = false;
  bool needs_output_remap_ = false;
  bool closed_ = false;

  std::unique_ptr<IndexNestedLoopProbeOp> inlj_op_;
  std::shared_ptr<HashJoinState> hj_state_;
  std::unique_ptr<HashJoinProbeOp> hj_probe_op_;
  DataChunk hj_out_chunk_;
};

// Streaming Sort-Merge Join Source (`MergeJoinSource`).
//
// Member Destruction Order Invariant:
//   - `tracker_` is declared BEFORE `right_group_tuples_` and
//     `right_matched_flags_`.
//   - `group_spill_file_` is declared BEFORE `group_spill_reader_`.
class MergeJoinSource final : public PhysicalSource {
 public:
  MergeJoinSource(JoinType join_type, std::unique_ptr<Pipeline> left_pipe,
                  std::unique_ptr<Pipeline> right_pipe,
                  std::vector<LogicalType> left_types,
                  std::vector<LogicalType> right_types,
                  std::vector<LogicalType> output_types,
                  std::vector<std::unique_ptr<PhysicalExpr>> left_keys,
                  std::vector<std::unique_ptr<PhysicalExpr>> right_keys,
                  std::vector<SortOrderSpec> key_order_specs,
                  std::unique_ptr<PhysicalExpr> residual_condition,
                  const ExecContext* exec_ctx = nullptr,
                  detail::PipelineTelemetryTable* telemetry = nullptr,
                  const PhysicalPlanNode* plan_node = nullptr);

  ~MergeJoinSource() override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  enum class State : uint8_t {
    INIT = 0,
    MERGE_ADVANCE = 1,
    EMIT_GROUP_MATCHES = 2,
    EMIT_UNMATCHED_RIGHT_GROUP = 3,
    DRAIN_LEFT_TAIL = 4,
    DRAIN_RIGHT_TAIL = 5,
    DONE = 6,
  };

  struct StreamCursor {
    Pipeline* pipe = nullptr;
    std::vector<std::unique_ptr<PhysicalExpr>> key_exprs;
    // Declared AFTER `key_exprs` and initialized post-move in `MergeJoinSource`
    // constructor so `key_exec` destructs strictly before `key_exprs`.
    ExpressionExecutor key_exec;
    bool key_exec_valid = true;
    DataChunk data_chunk;
    std::vector<Vector> key_vecs;
    size_t row_idx = 0;
    bool valid = false;
    bool eof = false;

    void InitExecutor(const ExecContext* exec_ctx);
    void ReleaseKeyRefs() noexcept;
    [[nodiscard]] Status Advance(const ExecContext* exec_ctx);
    [[nodiscard]] bool CurrentKeyHasNull() const noexcept;
  };

  [[nodiscard]] Status LoadRightGroup();
  void ClearRightGroup() noexcept;
  [[nodiscard]] Status RewindRightGroupReader();
  [[nodiscard]] Result<const uint8_t*> ReadNextGroupRightRow();
  [[nodiscard]] Result<bool> EvaluateResidual(const uint8_t* right_row_ptr);
  void WriteLeftCells(DataChunk* out, size_t out_row) const;
  void WriteRightCursorCells(DataChunk* out, size_t out_row) const;
  void WriteNullRange(DataChunk* out, size_t start_col, size_t col_count,
                      size_t out_row) const;
  void ReportTelemetry() noexcept;

  OperatorMemoryPool tracker_;
  OperatorMemoryPool spill_scratch_pool_;
  detail::PipelineTelemetryTable* telemetry_ = nullptr;
  const PhysicalPlanNode* plan_node_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  std::string spill_dir_;

  JoinType join_type_ = JoinType::INNER;
  std::vector<LogicalType> left_types_;
  std::vector<LogicalType> right_types_;
  std::vector<LogicalType> output_types_;
  std::vector<SortOrderSpec> key_order_specs_;
  std::unique_ptr<PhysicalExpr> residual_condition_;
  // Persistent stateful executor declared AFTER `residual_condition_`.
  ExpressionExecutor residual_exec_;

  RowLayout key_layout_;
  RowLayout right_layout_;
  RowLayout::RowBuffer group_key_buf_;
  RowLayout::RowBuffer spill_right_row_buf_;

  // `group_spill_file_` declared BEFORE `group_spill_reader_`!
  SpillStream group_spill_file_;
  std::optional<SpillStream::Reader> group_spill_reader_;
  std::unique_ptr<TupleDataCollection> right_group_tuples_;
  std::vector<uint8_t> right_matched_flags_;
  uint64_t matched_flags_tracked_bytes_ = 0;
  std::string spill_rec_buf_;

  bool group_spilled_ = false;
  uint64_t group_row_count_ = 0;
  uint64_t group_scan_pos_ = 0;
  bool left_row_matched_ = false;

  std::unique_ptr<Pipeline> left_pipe_;
  std::unique_ptr<Pipeline> right_pipe_;
  StreamCursor left_cursor_;
  StreamCursor right_cursor_;

  DataChunk eval_chunk_;
  Vector eval_out_;
  bool eval_chunk_init_ = false;

  State state_ = State::INIT;
  uint64_t reported_spilled_bytes_ = 0;
  uint64_t reported_spilled_uncompressed_bytes_ = 0;
  uint32_t reported_spill_runs_ = 0;
  bool closed_ = false;
};

// =============================================================================
// PhysicalRangeJoin — Sorted / Max-Hi Segment Tree Range & Band Join
// =============================================================================

// Shared build-side state for `PhysicalRangeJoin` (`SINGLE_INEQ` and
// `INTERVAL`, optional equi-partition keys, in-memory sorted index + flat
// array-backed Max-Hi Segment Tree, out-of-core block-spill fallback, and
// lock-free atomic `build_matched` flags for parallel in-memory probe).
//
// Member declaration invariant: `tracker` is declared FIRST and
// `build_spill_file` is declared BEFORE any reader so teardown releases all
// memory back to `RootMemoryPool` and unlinks `.spill` files deterministically.
struct RangeJoinState {
  struct EquiGroup {
    uint32_t start = 0;
    uint32_t end = 0;
  };

  struct BuildBlockDesc {
    uint64_t start_offset = 0;
    uint64_t end_offset = 0;
    uint64_t row_count = 0;
  };

  explicit RangeJoinState(const ExecContext* ctx = nullptr,
                          detail::PipelineTelemetryTable* tel = nullptr,
                          const PhysicalPlanNode* node = nullptr);
  ~RangeJoinState() noexcept;

  RangeJoinState(const RangeJoinState&) = delete;
  RangeJoinState& operator=(const RangeJoinState&) = delete;

  // Builds the sorted row-ID index, equi-key group slices, and (for `INTERVAL`
  // mode) flat array-backed Max-Hi Segment Tree over currently resident
  // `build_tuples`. Excludes NULL-key rows and statically empty intervals from
  // the searchable index while retaining them in `build_tuples` for unmatched
  // `LEFT`/`FULL` build emission.
  [[nodiscard]] Status BuildIndexForResidentTuples();

  // Releases `sorted_ids`, `equi_groups`, and `seg_max_hi_row` while returning
  // exact tracked bytes to `tracker`.
  void ClearIndex() noexcept;

  // Flushes currently resident `build_tuples` into one frame-aligned block in
  // `build_spill_file`, appends its `BuildBlockDesc`, and resets `build_tuples`.
  [[nodiscard]] Status FlushResidentBuildBlock();

  // Loads spilled block `block_idx` from `build_spill_file` into `build_tuples`
  // and constructs its resident sorted index + Max-Hi Segment Tree.
  [[nodiscard]] Status LoadSpilledBuildBlock(size_t block_idx);

  // Records peak memory and delta spill statistics into `telemetry`.
  void ReportTelemetry() noexcept;

  // Deterministically releases all resident buffers, tracked index arrays,
  // matched bitsets, and temporary spill files.
  void Cleanup() noexcept;

  OperatorMemoryPool tracker;
  OperatorMemoryPool spill_scratch_pool;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;
  std::string spill_dir;

  JoinType join_type = JoinType::INNER;
  RangeJoinMode mode = RangeJoinMode::SINGLE_INEQ;
  BinaryOp lo_op = BinaryOp::LT;
  BinaryOp hi_op = BinaryOp::LTE;
  bool build_outer = false;
  bool probe_outer = false;
  bool output_build_first = true;

  std::vector<LogicalType> equi_types;
  LogicalType range_type{TypeId::INT4};
  std::vector<LogicalType> build_types;
  std::vector<LogicalType> probe_types;
  std::vector<LogicalType> output_types;

  // Build row layout: `[equi_keys..., build_lo_key, (build_hi_key?), payload...]`.
  size_t lo_col_idx = 0;
  size_t hi_col_idx = 0;
  size_t payload_offset = 0;
  RowLayout build_row_layout;
  std::vector<SortOrderSpec> equi_order_specs;
  std::vector<SortOrderSpec> sort_order_specs;
  std::unique_ptr<TupleDataCollection> build_tuples;

  // Searchable index over resident `build_tuples` (tracked in `tracker`).
  std::vector<uint32_t> sorted_ids;
  std::vector<EquiGroup> equi_groups;
  std::vector<uint32_t> seg_max_hi_row;
  uint64_t tracked_index_bytes = 0;

  // In-memory lock-free `build_matched` flags (`build_outer && !spilled`).
  std::unique_ptr<std::atomic<uint8_t>[]> build_matched;
  uint64_t build_matched_count = 0;
  uint64_t tracked_matched_bytes = 0;

  // Out-of-core block-spill state (`spilled == true`).
  SpillStream build_spill_file;
  std::vector<BuildBlockDesc> build_blocks;
  std::vector<std::vector<uint8_t>> spilled_build_matched;
  uint64_t tracked_spilled_matched_bytes = 0;
  std::string spill_rec_buf;

  uint64_t block_budget_bytes = kDefaultWorkMemBytes / 4;
  uint64_t reported_spilled_bytes = 0;
  uint64_t reported_spilled_uncompressed_bytes = 0;
  uint32_t reported_spill_runs = 0;

  bool spilled = false;
  bool build_finalized = false;
  bool closed = false;
};

// Build-side pipeline sink materializing `children[0]` rows into
// `RangeJoinState`, spilling bounded `<= work_mem / 4` blocks when exceeding
// budget and constructing the in-memory sorted index + Max-Hi Segment Tree on
// `Finalize()`.
class RangeJoinBuildSink final : public PhysicalSink {
 public:
  RangeJoinBuildSink(std::shared_ptr<RangeJoinState> state,
                     std::vector<std::unique_ptr<PhysicalExpr>> build_equi_keys,
                     std::unique_ptr<PhysicalExpr> build_lo_key,
                     std::unique_ptr<PhysicalExpr> build_hi_key,
                     const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  std::shared_ptr<RangeJoinState> state_;
  std::vector<std::unique_ptr<PhysicalExpr>> build_equi_keys_;
  std::unique_ptr<PhysicalExpr> build_lo_key_;
  std::unique_ptr<PhysicalExpr> build_hi_key_;
  const ExecContext* exec_ctx_ = nullptr;

  // Persistent stateful expression executors declared AFTER owned ASTs so they
  // destruct strictly before referenced `PhysicalExpr` nodes.
  ExpressionExecutor key_exec_;
  std::vector<Vector> key_vecs_;
  std::vector<Vector> combined_cols_;
};

// Streaming range/interval probe operator supporting all 6 join types
// (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`), native parallel probe
// when in-memory (`!spilled`), bounded out-of-core block-spill probing when
// `spilled == true`, and streaming `Drain()` for unmatched `LEFT`/`FULL` build
// rows.
class RangeJoinProbeOp final : public PhysicalOperator {
 public:
  RangeJoinProbeOp(std::shared_ptr<RangeJoinState> state,
                   std::vector<std::unique_ptr<PhysicalExpr>> probe_equi_keys,
                   std::unique_ptr<PhysicalExpr> probe_range_key,
                   std::unique_ptr<PhysicalExpr> residual_condition,
                   const ExecContext* exec_ctx = nullptr,
                   bool owns_shared_cleanup = true);
  ~RangeJoinProbeOp() noexcept override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return state_->output_types;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;
  [[nodiscard]] Result<OperatorResult> Drain(DataChunk* output) override;
  void Close() noexcept override;

  // Native parallel probe is enabled strictly when the build side fits in
  // memory (read-only shared sorted index + lock-free atomic `build_matched`).
  [[nodiscard]] bool SupportsParallel() const noexcept override {
    return state_ != nullptr && state_->build_finalized && !state_->spilled;
  }

  [[nodiscard]] std::unique_ptr<PhysicalOperator> CloneForWorker()
      const override;

  [[nodiscard]] bool NeedsParallelDrain() const noexcept override {
    return state_ != nullptr && state_->build_outer;
  }

 private:
  // Probes the currently loaded resident index for a single probe row represented
  // by `(equi_vecs, range_vec)` at `row_idx`, populating `cand_build_rows_`.
  void CollectCandidateMatchesForVectors(std::span<const Vector> equi_vecs,
                                         const Vector& range_vec,
                                         size_t row_idx);

  // Probes the currently loaded resident index for a buffered compact probe row
  // (`probe_buf_`) at `probe_row_ptr`, populating `cand_build_rows_`.
  void CollectCandidateMatchesForCompactProbe(const uint8_t* probe_row_ptr);

  // Evaluates `residual_condition_` (if non-null) on a candidate `(probe,
  // build)` row pair in `[logical_left || logical_right]` column order.
  [[nodiscard]] Result<bool> EvaluateResidualForVectorProbe(
      const DataChunk& probe_chunk, size_t probe_row,
      const uint8_t* build_row_ptr);
  [[nodiscard]] Result<bool> EvaluateResidualForCompactProbe(
      const uint8_t* probe_row_ptr, const uint8_t* build_row_ptr);

  // Emits one matched or outer-padded output row into `output` at `out_row`.
  void EmitMatchedVectorRow(const DataChunk& probe_chunk, size_t probe_row,
                            const uint8_t* build_row_ptr, DataChunk* output,
                            size_t out_row) const;
  void EmitUnmatchedVectorProbeRow(const DataChunk& probe_chunk,
                                   size_t probe_row, DataChunk* output,
                                   size_t out_row) const;
  void EmitMatchedCompactRow(const uint8_t* probe_row_ptr,
                             const uint8_t* build_row_ptr, DataChunk* output,
                             size_t out_row) const;
  void EmitUnmatchedCompactProbeRow(const uint8_t* probe_row_ptr,
                                    DataChunk* output, size_t out_row) const;
  void EmitUnmatchedBuildRow(const uint8_t* build_row_ptr, DataChunk* output,
                             size_t out_row) const;

  // Executes in-memory streaming probe over `input`.
  [[nodiscard]] Result<OperatorResult> ExecuteInMemory(const DataChunk& input,
                                                       DataChunk* output);

  // Executes spilled block-probe state machine over buffered `probe_buf_`.
  [[nodiscard]] Result<OperatorResult> ExecuteSpilledProbeBatch(
      DataChunk* output);
  void ReleaseSpilledProbeBuffer() noexcept;

  std::shared_ptr<RangeJoinState> state_;
  std::vector<std::unique_ptr<PhysicalExpr>> probe_equi_keys_;
  std::unique_ptr<PhysicalExpr> probe_range_key_;
  std::unique_ptr<PhysicalExpr> residual_condition_;
  const ExecContext* exec_ctx_ = nullptr;
  bool owns_shared_cleanup_ = true;

  // Persistent stateful expression executors declared AFTER owned ASTs.
  ExpressionExecutor probe_key_exec_;
  ExpressionExecutor residual_exec_;

  // Reusable per-chunk probe key buffers and residual evaluation scratch.
  std::vector<Vector> active_key_vecs_;
  bool active_chunk_ready_ = false;
  size_t active_probe_row_ = 0;
  size_t active_cand_idx_ = 0;
  bool active_probe_matched_ = false;
  std::vector<uint32_t> cand_build_rows_;
  std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> seg_stack_;

  DataChunk eval_chunk_;
  Vector eval_out_;
  bool eval_chunk_init_ = false;

  // In-memory `LEFT`/`FULL` drain cursor.
  uint64_t in_mem_drain_cursor_ = 0;

  // Out-of-core spilled probe buffering & multi-block state machine.
  RowLayout probe_buf_layout_;
  size_t probe_buf_range_col_ = 0;
  size_t probe_buf_payload_offset_ = 0;
  std::unique_ptr<TupleDataCollection> probe_buf_;
  std::vector<uint8_t> probe_buf_matched_;
  uint64_t tracked_probe_matched_bytes_ = 0;
  std::vector<Vector> probe_combined_cols_;

  enum class SpillProbePhase : uint8_t {
    BUFFERING = 0,
    PROBING_BLOCKS = 1,
    EMITTING_UNMATCHED_PROBES = 2,
  };
  SpillProbePhase spill_probe_phase_ = SpillProbePhase::BUFFERING;
  size_t spill_block_idx_ = 0;
  uint64_t spill_probe_row_ = 0;
  size_t spill_cand_idx_ = 0;
  bool spill_block_loaded_ = false;

  // Spilled `LEFT`/`FULL` unmatched build drain cursors.
  bool spill_drain_flushed_buf_ = false;
  size_t spill_drain_block_idx_ = 0;
  uint64_t spill_drain_row_idx_ = 0;
  bool spill_drain_block_loaded_ = false;
};

// =============================================================================
// PhysicalAsOfJoin — Streaming O(1)-RAM Two-Pointer As-Of Join Source
// =============================================================================

// Streaming two-pointer As-Of join physical source supporting `INNER` and
// `LEFT` joins lowered from canonical PostgreSQL `LATERAL ... LIMIT 1` queries.
// Holds at most ONE compact `best_right_buf_` row in RAM (`O(1)` operator
// memory; external spill safety is delegated to upstream `PhysicalSortNode`s).
class PhysicalAsOfJoinSource final : public PhysicalSource {
 public:
  PhysicalAsOfJoinSource(
      JoinType join_type, BinaryOp asof_op, std::unique_ptr<Pipeline> left_pipe,
      std::unique_ptr<Pipeline> right_pipe,
      std::vector<std::unique_ptr<PhysicalExpr>> left_equi_keys,
      std::vector<std::unique_ptr<PhysicalExpr>> right_equi_keys,
      std::unique_ptr<PhysicalExpr> left_asof_key,
      std::unique_ptr<PhysicalExpr> right_asof_key,
      std::vector<LogicalType> left_types, std::vector<LogicalType> right_types,
      std::vector<LogicalType> output_types,
      const ExecContext* exec_ctx = nullptr);
  ~PhysicalAsOfJoinSource() noexcept override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

 private:
  struct StreamCursor {
    Pipeline* pipe = nullptr;
    std::vector<std::unique_ptr<PhysicalExpr>> key_exprs;
    // Declared AFTER `key_exprs` so `key_exec` destructs strictly before ASTs.
    ExpressionExecutor key_exec;
    DataChunk data_chunk;
    std::vector<Vector> key_vecs;
    size_t row_idx = 0;
    bool valid = false;
    bool eof = false;

    void InitExecutor(const ExecContext* exec_ctx);
    void ReleaseKeyRefs() noexcept;
    [[nodiscard]] Status Advance(const ExecContext* exec_ctx);
    [[nodiscard]] bool CurrentKeyHasNull() const noexcept;
  };

  [[nodiscard]] Status AdvanceRightSkipNulls();
  [[nodiscard]] int CompareCursorEquiKeys() const;
  [[nodiscard]] bool RightSatisfiesAsOf() const;
  void CaptureBestRightRow();
  void WriteLeftCells(DataChunk* out, size_t out_row) const;
  void WriteNullRange(DataChunk* out, size_t start_col, size_t col_count,
                      size_t out_row) const;

  const ExecContext* exec_ctx_ = nullptr;
  JoinType join_type_ = JoinType::LEFT;
  BinaryOp asof_op_ = BinaryOp::LTE;

  std::vector<LogicalType> left_types_;
  std::vector<LogicalType> right_types_;
  std::vector<LogicalType> output_types_;
  std::vector<SortOrderSpec> equi_order_specs_;

  // Single-row compact buffer layout: `[equi_keys..., asof_key, right_payload...]`.
  size_t n_equi_ = 0;
  size_t best_asof_col_ = 0;
  size_t best_payload_offset_ = 0;
  RowLayout best_layout_;
  RowLayout::RowBuffer best_row_buf_;
  std::vector<Vector> best_pack_vecs_;
  bool has_best_ = false;

  std::unique_ptr<Pipeline> left_pipe_;
  std::unique_ptr<Pipeline> right_pipe_;
  StreamCursor left_cursor_;
  StreamCursor right_cursor_;

  bool initialized_ = false;
  bool closed_ = false;
};

}  // namespace rocksql
