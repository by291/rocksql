#pragma once

// =============================================================================
// execution/operators/spatial_join.hpp — Parallel & Spillable STR-Tree Join
// =============================================================================
//
// Declares RockSQL's native `PhysicalSpatialJoin` execution operator across all
// 12 `SpatialPredKind`s and all 6 relational join types (`INNER`, `LEFT`,
// `RIGHT`, `FULL`, `SEMI`, `ANTI`):
//   - `SpatialBuildSummary`: global and per-block SRID / geographic bounds
//     parity metadata collected during Build for O(1) fault gating.
//   - `SpatialJoinState`: shared build-side state owning `OperatorMemoryPool`
//     (declared FIRST), `TupleDataCollection`, flat-array `StrTree` +
//     `non_empty_row_ids` / `empty_row_ids`, lock-free atomic `build_matched`,
//     and frame-aligned `SpillStream` block spill state.
//   - `SpatialJoinBuildSink`: materializes `[build_geom, payload...]` into
//     bounded blocks, constructs `StrTree` (`node_capacity = 16`), and enforces
//     the post-build memory budget guard.
//   - `SpatialJoinProbeOp`: morsel-driven lock-free parallel Probe (when
//     in-memory) with worker-local `PreparedGeometryLruCache(256)`, antimeridian
//     2-box deduplication, residual-aware multi-tenant fault parity (Branch B),
//     out-of-core block-spill probing, and `LEFT`/`FULL` unmatched build drain.
//
// Dependency Invariant:
//   Zero `<geos_c.h>`, zero `src/spatial_index/`, zero `src/optimizer/`,
//   zero `dynamic_cast`, zero new `thread_local`.
// =============================================================================

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/index_enums.hpp"
#include "common/base/status.hpp"
#include "common/types/geometry_geos.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/str_tree.hpp"
#include "common/types/type.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operator_base.hpp"
#include "plan/physical_expr.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "runtime/tuple_data_collection.hpp"

namespace rocksql {

struct ExecContext;
struct PhysicalPlanNode;

namespace detail {
struct PipelineTelemetryTable;
}  // namespace detail

// -----------------------------------------------------------------------------
// Spatial Join Build-Side Summary & Shared State
// -----------------------------------------------------------------------------

// Accumulated SRID and geographic-coordinate summary across a build block or
// the entire build input, enabling O(1) fault-parity checks during Probe.
struct SpatialBuildSummary {
  int32_t uniform_srid = 0;          // 0 = none/zero-only, >0 = single, -1 = mixed
  bool has_non_null_geom = false;    // true iff >= 1 non-NULL geometry exists
  bool has_non_geo_srid = false;     // true iff any non-NULL srid not in {0, 4326}
  bool has_out_of_geo_bounds = false;// true iff any non-EMPTY outside [-180,180]x[-90,90]

  // Incorporates one validated non-NULL `RSG1` header into this summary.
  void MergeHeader(const GeometryHeader& hdr) noexcept {
    has_non_null_geom = true;
    uniform_srid = MergeUniformSrid(uniform_srid, hdr.srid);
    if (hdr.srid != 0 && hdr.srid != 4326) {
      has_non_geo_srid = true;
    }
    if (!hdr.is_empty() &&
        (hdr.bbox.min_x < -180.0 || hdr.bbox.max_x > 180.0 ||
         hdr.bbox.min_y < -90.0 || hdr.bbox.max_y > 90.0)) {
      has_out_of_geo_bounds = true;
    }
  }
};

// Shared build-side state for `PhysicalSpatialJoin`.
//
// Member declaration invariant: `tracker` is declared FIRST and
// `build_spill_file` is declared BEFORE any reader so C++ reverse-order
// destruction returns every tracked byte to `RootMemoryPool` and unlinks
// `.spill` files deterministically.
struct SpatialJoinState {
  static constexpr uint16_t kDefaultNodeCapacity = 16;
  static constexpr size_t kBuildGeomColIdx = 0;
  static constexpr size_t kBuildPayloadOffset = 1;

  struct BuildBlockDesc {
    uint64_t start_offset = 0;
    uint64_t end_offset = 0;
    uint64_t row_count = 0;
    SpatialBuildSummary summary{};
  };

  explicit SpatialJoinState(const ExecContext* ctx = nullptr,
                            detail::PipelineTelemetryTable* tel = nullptr,
                            const PhysicalPlanNode* node = nullptr);
  ~SpatialJoinState() noexcept;

  SpatialJoinState(const SpatialJoinState&) = delete;
  SpatialJoinState& operator=(const SpatialJoinState&) = delete;

  // Builds the flat-array `StrTree` (`node_capacity = 16`) and populates
  // `non_empty_row_ids` / `empty_row_ids` over currently resident
  // `build_tuples`, charging exact footprint bytes to `tracker`.
  [[nodiscard]] Status BuildIndexForResidentTuples();

  // Drops `str_tree`, `non_empty_row_ids`, and `empty_row_ids`, returning
  // `tracked_index_bytes` back to `tracker`.
  void ClearIndex() noexcept;

  // Flushes currently resident `build_tuples` into one frame-aligned block in
  // `build_spill_file`, appends its `BuildBlockDesc`, and resets resident state.
  [[nodiscard]] Status FlushResidentBuildBlock();

  // Clears the resident index and splits resident `build_tuples` into multiple
  // spilled blocks each estimated at `<= max_block_bytes` (invoked by the
  // post-build budget guard if `StrTree` overhead pushes usage over `eff_wm`).
  [[nodiscard]] Status SpillResidentTuplesSplitByBudget(
      uint64_t max_block_bytes);

  // Loads spilled block `block_idx` from `build_spill_file` into `build_tuples`,
  // restores `resident_summary`, and rebuilds `str_tree` + ID vectors.
  [[nodiscard]] Status LoadSpilledBuildBlock(size_t block_idx);

  // Reports peak memory and incremental spill telemetry into `telemetry`.
  void ReportTelemetry() noexcept;

  // Deterministically releases all resident buffers, index vectors, matched
  // flags/bitsets, and temporary spill files.
  void Cleanup() noexcept;

  // Declared FIRST so child containers release tracked bytes before teardown.
  OperatorMemoryPool tracker;
  OperatorMemoryPool spill_scratch_pool;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;
  const ExecContext* exec_ctx = nullptr;
  std::string spill_dir;

  // Physical join configuration (`join_type` is already flipped when
  // `output_build_first == false`; `pred_kind` is oriented as
  // `pred_kind(build_geom, probe_geom)`).
  JoinType join_type = JoinType::INNER;
  SpatialPredKind pred_kind = SpatialPredKind::INTERSECTS;
  bool has_radius = false;
  bool build_outer = false;
  bool probe_outer = false;
  bool output_build_first = true;

  std::vector<LogicalType> build_types;
  std::vector<LogicalType> probe_types;
  std::vector<LogicalType> output_types;

  // Build row layout: `[build_geom (col 0, GEOMETRY), payload_cols...]`.
  RowLayout build_row_layout;
  std::unique_ptr<TupleDataCollection> build_tuples;
  uint64_t resident_payload_bytes = 0;

  // Resident spatial index and auxiliary row-ID vectors (tracked in `tracker`).
  StrTree str_tree;
  std::vector<uint32_t> non_empty_row_ids;
  std::vector<uint32_t> empty_row_ids;
  uint64_t tracked_index_bytes = 0;

  // Global summary spans all build rows across all blocks; `resident_summary`
  // describes only the currently loaded block.
  SpatialBuildSummary global_summary{};
  SpatialBuildSummary resident_summary{};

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

// -----------------------------------------------------------------------------
// Build Sink
// -----------------------------------------------------------------------------

// Materializes `children[0]` into `[build_geom, payload_cols...]` blocks in
// `SpatialJoinState`, spilling frame-aligned blocks under memory pressure and
// building the in-memory `StrTree` on `Finalize()`.
class SpatialJoinBuildSink final : public PhysicalSink {
 public:
  SpatialJoinBuildSink(std::shared_ptr<SpatialJoinState> state,
                       std::unique_ptr<PhysicalExpr> build_geom_expr,
                       const ExecContext* exec_ctx = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

 private:
  std::shared_ptr<SpatialJoinState> state_;
  std::unique_ptr<PhysicalExpr> build_geom_expr_;
  const ExecContext* exec_ctx_ = nullptr;

  // Stateful executor declared AFTER `build_geom_expr_` for safe teardown.
  ExpressionExecutor geom_exec_;
  Vector geom_vec_;
  std::vector<Vector> combined_cols_;
};

// -----------------------------------------------------------------------------
// Probe Operator
// -----------------------------------------------------------------------------

// Streaming STR-Tree spatial join probe operator supporting all 12 spatial
// predicates and all 6 relational join types, lock-free parallel Probe when
// in-memory, worker-local `PreparedGeometryLruCache(256)`, out-of-core
// block-spill fallback, and `LEFT`/`FULL` unmatched build drain.
class SpatialJoinProbeOp final : public PhysicalOperator {
 public:
  static constexpr size_t kPreparedCacheCapacity = 256;
  static constexpr size_t kPreparedWkbMinBytes = 128;

  SpatialJoinProbeOp(std::shared_ptr<SpatialJoinState> state,
                     std::unique_ptr<PhysicalExpr> probe_geom_expr,
                     std::unique_ptr<PhysicalExpr> probe_radius_expr,
                     std::unique_ptr<PhysicalExpr> residual_condition,
                     const ExecContext* exec_ctx = nullptr,
                     bool owns_shared_cleanup = true);
  ~SpatialJoinProbeOp() noexcept override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return state_->output_types;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;
  [[nodiscard]] Result<OperatorResult> Drain(DataChunk* output) override;
  void Close() noexcept override;

  // Lock-free parallel probe is enabled strictly when the finalized build side
  // fits in memory (immutable `StrTree` + relaxed atomic `build_matched`).
  [[nodiscard]] bool SupportsParallel() const noexcept override {
    return state_ != nullptr && state_->build_finalized && !state_->spilled;
  }

  [[nodiscard]] std::unique_ptr<PhysicalOperator> CloneForWorker()
      const override;

  [[nodiscard]] bool NeedsParallelDrain() const noexcept override {
    return state_ != nullptr && state_->build_outer;
  }

 private:
  enum class CandMode : uint8_t {
    SKIP = 0,
    STR_TREE_FILTERED = 1,
    EXACT_TRUE = 2,
    BRANCH_B_RESIDUAL_FIRST = 3,
  };

  struct PreparedProbeState {
    CandMode mode = CandMode::SKIP;
    std::string_view rsg1;
    GeometryHeader hdr{};
    double radius = 0.0;
    bool has_radius = false;
  };

  // Executes steps 1-5 (NULL short-circuit, `ReadHeader`, empty-build check,
  // O(1) parity gate with Branch A / Branch B, fast paths, and `StrTree`
  // query + antimeridian 2-box dedup) for one probe row.
  [[nodiscard]] Status PrepareProbeCandidates(bool probe_is_null,
                                              std::string_view probe_rsg1,
                                              std::optional<double> radius_opt,
                                              const SpatialBuildSummary& summary,
                                              PreparedProbeState* out_state);

  // Evaluates exact spatial predicate (with leaf BBox pruning and worker-local
  // `PreparedGeometryLruCache`) for one resident build row.
  [[nodiscard]] Result<bool> EvalCandidateSpatial(
      uint32_t build_row_idx, const PreparedProbeState& probe,
      bool apply_leaf_bbox_filter);

  // Evaluates `residual_condition_` in logical `left || right` order.
  [[nodiscard]] Result<bool> EvaluateResidualForVectorProbe(
      const DataChunk& probe_chunk, size_t probe_row,
      const uint8_t* build_row_ptr);
  [[nodiscard]] Result<bool> EvaluateResidualForCompactProbe(
      const uint8_t* probe_row_ptr, const uint8_t* build_row_ptr);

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

  [[nodiscard]] Result<OperatorResult> ExecuteInMemory(const DataChunk& input,
                                                       DataChunk* output);
  [[nodiscard]] Result<OperatorResult> ExecuteSpilledProbeBatch(
      DataChunk* output);
  void ReleaseSpilledProbeBuffer() noexcept;
  void FlushTelemetry() noexcept;

  std::shared_ptr<SpatialJoinState> state_;
  std::unique_ptr<PhysicalExpr> probe_geom_expr_;
  std::unique_ptr<PhysicalExpr> probe_radius_expr_;
  std::unique_ptr<PhysicalExpr> residual_condition_;
  const ExecContext* exec_ctx_ = nullptr;
  bool owns_shared_cleanup_ = true;

  // Stateful executors declared AFTER owned AST expressions.
  ExpressionExecutor probe_exec_;
  ExpressionExecutor residual_exec_;

  // Worker-local bounded LRU cache for prepared non-point build geometries.
  geometry_geos::PreparedGeometryLruCache prep_cache_{kPreparedCacheCapacity};

  // Worker-local telemetry accumulators flushed once into `telemetry` on Close.
  uint64_t local_nodes_visited_ = 0;
  uint64_t local_bbox_candidates_ = 0;
  uint64_t local_refine_rejected_ = 0;
  uint64_t local_prepared_hits_ = 0;
  bool stats_flushed_ = false;

  // Per-chunk in-memory probe state (resumable across `HAVE_MORE_OUTPUT`).
  Vector active_geom_vec_;
  Vector active_radius_vec_;
  Vector probe_radius_f8_vec_;
  bool active_chunk_ready_ = false;
  size_t active_probe_row_ = 0;
  size_t active_cand_idx_ = 0;
  bool active_cands_collected_ = false;
  bool active_probe_matched_ = false;
  PreparedProbeState active_probe_state_{};
  std::vector<uint32_t> cand_build_rows_;

  DataChunk eval_chunk_;
  Vector eval_out_;
  bool eval_chunk_init_ = false;

  // In-memory `LEFT`/`FULL` drain cursor.
  uint64_t in_mem_drain_cursor_ = 0;

  // Spilled probe buffering layout: `[probe_geom, (probe_radius?), payload...]`.
  RowLayout probe_buf_layout_;
  size_t probe_buf_radius_col_ = 1;
  size_t probe_buf_payload_offset_ = 1;
  std::unique_ptr<TupleDataCollection> probe_buf_;
  uint64_t probe_buf_payload_bytes_ = 0;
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
  bool spill_cands_collected_ = false;
  bool spill_block_loaded_ = false;
  PreparedProbeState spill_probe_state_{};
  uint32_t current_block_idx_ = 0;

  // Spilled `LEFT`/`FULL` unmatched build drain cursors.
  bool spill_drain_flushed_buf_ = false;
  size_t spill_drain_block_idx_ = 0;
  uint64_t spill_drain_row_idx_ = 0;
  bool spill_drain_block_loaded_ = false;
};

}  // namespace rocksql
