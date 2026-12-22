#pragma once

// =============================================================================
// plan/physical_plan_base.hpp — Base Physical Plan Types, Kind & Telemetry
// =============================================================================
//
// Core abstractions shared by every physical plan category sub-header:
//   - `AqeActionFlags` and `OperatorTelemetry` (`EXPLAIN ANALYZE` profiling)
//   - `PhysicalPlanKind` (all 43 physical operator variants)
//   - `PhysicalPlanNode` base class
//   - `RuntimeFilterBuildSpec` / `RuntimeFilterProbeSpec`
//   - `MergeKeyOrder` (shared by `MergeJoin` and `StreamAgg`)
//
// Kept free of scan/join/analytics/DML concrete headers and sidecar/virtual
// catalog dependencies so leaf sub-headers stay acyclic and lightweight.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "plan/plan_types.hpp"

namespace rocksql {

struct PhysicalPlanNode;

// Bitmask of Stage-Boundary AQE adaptive actions recorded on an operator during
// `EXPLAIN ANALYZE` execution.
enum class AqeActionFlags : uint8_t {
  NONE = 0,
  EMPTY_BUILD_SKIP = 1u << 0,
  INLJ_TO_HASHJOIN = 1u << 1,
  DOP_ADJUSTED = 1u << 2,
};

// Per-operator runtime execution telemetry collected by `PipelineExecutor`
// when `collect_telemetry == true` (`EXPLAIN ANALYZE`) and formatted by
// `Planner::FormatExplain`.
//
// `loops` counts how many times the operator's owning plan tree was invoked
// (`1` for top-level operators, `0` for unexecuted/short-circuited subplans,
// `N` for correlated subplans executed across `N` outer rows).
struct OperatorTelemetry {
  const PhysicalPlanNode* plan_node = nullptr;
  uint64_t actual_rows = 0;
  double elapsed_ms = 0.0;
  uint64_t loops = 0;
  uint64_t peak_memory_bytes = 0;
  uint64_t spilled_bytes = 0;
  uint64_t spilled_uncompressed_bytes = 0;
  uint32_t spill_runs = 0;
  uint32_t workers_used = 0;
  uint64_t rf_filtered_rows = 0;
  uint8_t aqe_flags = 0;

  // Fine-grained execution profiling (`EXPLAIN (ANALYZE, BUFFERS)`).
  double io_wait_ms = 0.0;          // RocksDB block read I/O wall time (ms)
  double lock_wait_ms = 0.0;        // Row-lock acquisition wait time (ms)
  uint64_t multiget_calls = 0;      // Transaction::MultiGet batch calls
  uint64_t multiget_keys = 0;       // Total keys fetched via MultiGet
  uint64_t block_cache_hits = 0;    // RocksDB PerfContext block_cache_hit_count
  uint64_t block_cache_misses = 0;  // RocksDB PerfContext block_read_count
  uint64_t storage_bytes_read = 0;  // Logical KV bytes (get + multiget + iter)
  uint64_t toast_fetches = 0;       // External cf_blob values fetched
  uint64_t toast_bytes_read = 0;    // Stored cf_blob payload bytes read

  // Native PAX columnar scan telemetry (`EXPLAIN (ANALYZE, BUFFERS)`).
  uint64_t segments_pruned = 0;
  uint64_t row_groups_total = 0;
  uint64_t row_groups_pruned_zonemap = 0;
  uint64_t row_groups_pruned_rf = 0;
  uint64_t mini_blocks_skipped_late_mat = 0;
  uint64_t delta_rows_merged = 0;
  uint64_t patch_rows_merged = 0;
  uint64_t stage_rows_scanned = 0;
  uint64_t cold_tombstones_applied = 0;
  uint64_t pax_bytes_read = 0;
  bool fell_back_to_row_store = false;

  // Native HNSW vector index scan telemetry (`EXPLAIN (ANALYZE, BUFFERS)`).
  uint64_t vector_hnsw_visited = 0;
  uint64_t vector_delta_scanned = 0;
  uint64_t vector_mvcc_filtered = 0;
  uint64_t vector_filter_rejected = 0;
  bool vector_fallback_exact = false;

  // Native BM25 full-text index scan telemetry (`EXPLAIN (ANALYZE, BUFFERS)`).
  uint64_t bm25_blocks_visited = 0;
  uint64_t bm25_blocks_skipped = 0;
  uint64_t bm25_docs_scored = 0;
  uint64_t bm25_delta_scanned = 0;
  uint64_t bm25_mvcc_filtered = 0;
  uint64_t bm25_filter_rejected = 0;
  bool bm25_fallback_exact = false;

  // Inline transactional GIN inverted index scan telemetry (`EXPLAIN ANALYZE`).
  uint64_t gin_seeks = 0;
  uint64_t gin_postings = 0;
  uint64_t gin_candidates = 0;
  uint64_t gin_recheck_filtered = 0;
  bool gin_fallback_exact = false;

  // Native STR-Tree spatial index scan & `SPATIAL_JOIN` telemetry
  // (`EXPLAIN (ANALYZE, BUFFERS)`).
  uint64_t spatial_rtree_nodes_visited = 0;
  uint64_t spatial_bbox_candidates = 0;
  uint64_t spatial_delta_scanned = 0;
  uint64_t spatial_mvcc_filtered = 0;
  uint64_t spatial_refine_rejected = 0;
  uint64_t spatial_prepared_hits = 0;
  bool spatial_fallback_exact = false;

  // Declarative partition pruning telemetry (`PhysicalPartitionAppendNode`).
  uint32_t partitions_total = 0;
  uint32_t partitions_pruned_static = 0;
  uint32_t partitions_pruned_dynamic = 0;

  // Generic operator-specific note emitted in `EXPLAIN (ANALYZE, BUFFERS)`
  // (e.g., table-valued function counters via `TableFuncState::FormatTelemetry`).
  std::string custom_note;
};

// Discriminator for physical plan nodes (43 variants).
enum class PhysicalPlanKind {
  SEQ_SCAN,
  VIRTUAL_SCAN,
  INDEX_SCAN,
  MULTI_INDEX_SCAN,
  VECTOR_INDEX_SCAN,
  BM25_INDEX_SCAN,
  TRIGRAM_INDEX_SCAN,
  GIN_INDEX_SCAN,
  SPATIAL_INDEX_SCAN,
  TABLE_FUNC,
  JSON_TABLE,
  VALUES,
  UNION,
  PARTITION_APPEND,
  SET_OP,
  CTE_ANCHOR,
  CTE_SCAN,
  RECURSIVE_UNION,
  WORK_TABLE_SCAN,
  FILTER,
  PROJECTION,
  HASH_JOIN,
  MERGE_JOIN,
  RANGE_JOIN,
  SPATIAL_JOIN,
  ASOF_JOIN,
  NESTED_LOOP_JOIN,
  INDEX_NESTED_LOOP_JOIN,
  DEPENDENT_JOIN,
  HASH_AGG,
  STREAM_AGG,
  GAPFILL,
  WINDOW,
  PARTITIONED_TOP_N,
  SORT,
  TOP_N,
  LIMIT,
  DISTINCT,
  SORTED_DISTINCT,
  LOCK_ROWS,
  INSERT,
  UPDATE,
  DELETE
};

// Base class for all physical plan nodes. Each node carries its output
// `schema`, ordered child physical plans, and CBO estimates (`estimated_rows`,
// `estimated_cost`).
struct PhysicalPlanNode {
  PhysicalPlanKind kind;
  std::vector<ColumnSchema> schema;
  std::vector<std::unique_ptr<PhysicalPlanNode>> children;
  double estimated_rows = 0.0;
  double estimated_cost = 0.0;
  double estimated_startup_cost = 0.0;
  // Cached bottom-up output row width in bytes populated by `AnnotateNodeCost`
  // (`0.0` when unset) so parent operators avoid `O(N^2)` subtree re-walks.
  double estimated_row_width_bytes = 0.0;

  PhysicalPlanNode(PhysicalPlanKind k, std::vector<ColumnSchema> out_schema)
      : kind(k), schema(std::move(out_schema)) {}
  virtual ~PhysicalPlanNode() = default;

  PhysicalPlanNode(const PhysicalPlanNode&) = delete;
  PhysicalPlanNode& operator=(const PhysicalPlanNode&) = delete;
  PhysicalPlanNode(PhysicalPlanNode&&) = delete;
  PhysicalPlanNode& operator=(PhysicalPlanNode&&) = delete;
};

// Static immutable descriptor attached to a `PhysicalHashJoinNode` instructing
// `HashJoinBuildSink` to populate a Runtime Filter (Exact IN-list / Dense
// Bitset / Blocked Bloom + Min/Max, or multi-column Composite Exact/Bloom)
// under `filter_id`.
struct RuntimeFilterBuildSpec {
  uint32_t filter_id = 0;
  size_t build_key_idx = 0;
  // Non-empty iff this is a multi-column composite RF (`>= 2` build key
  // indices, which may be non-contiguous in `PhysicalHashJoinNode::build_keys`).
  std::vector<size_t> build_key_indices;

  RuntimeFilterBuildSpec() = default;
  RuntimeFilterBuildSpec(uint32_t fid, size_t b_idx,
                         std::vector<size_t> b_indices = {})
      : filter_id(fid),
        build_key_idx(b_idx),
        build_key_indices(std::move(b_indices)) {}

  [[nodiscard]] bool IsComposite() const noexcept {
    return build_key_indices.size() >= 2;
  }
};

// Static immutable descriptor attached to a Probe-side `PhysicalSeqScanNode`,
// `PhysicalIndexScanNode`, or `PhysicalMultiIndexScanNode` instructing it to
// prune rows/ranges using `filter_id`.
struct RuntimeFilterProbeSpec {
  uint32_t filter_id = 0;
  uint32_t probe_col_idx = 0;
  uint32_t table_col_idx = 0;
  // Non-empty iff this is a multi-column composite RF (`>= 2` output/table
  // column indices aligned 1:1 with `RuntimeFilterBuildSpec::build_key_indices`).
  std::vector<uint32_t> probe_col_indices;
  std::vector<uint32_t> table_col_indices;

  RuntimeFilterProbeSpec() = default;
  RuntimeFilterProbeSpec(uint32_t fid, uint32_t p_col, uint32_t t_col,
                         std::vector<uint32_t> p_cols = {},
                         std::vector<uint32_t> t_cols = {})
      : filter_id(fid),
        probe_col_idx(p_col),
        table_col_idx(t_col),
        probe_col_indices(std::move(p_cols)),
        table_col_indices(std::move(t_cols)) {}

  [[nodiscard]] bool IsComposite() const noexcept {
    return probe_col_indices.size() >= 2;
  }
};

// Per-key ordering direction & NULL placement shared by `PhysicalMergeJoinNode`,
// `MergeJoinSource`, and `PhysicalStreamAggNode` (children MUST deliver their
// keys in this exact order).
struct MergeKeyOrder {
  bool is_desc = false;
  bool nulls_first = false;
};

}  // namespace rocksql
