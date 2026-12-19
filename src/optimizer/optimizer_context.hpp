#pragma once

// =============================================================================
// optimizer/optimizer_context.hpp — Optimizer Config, Cost Params & Context
// =============================================================================
//
// Lightweight, acyclic carrier for per-statement optimizer configuration and
// runtime session parameters threaded through `Optimizer::Optimize`,
// `CostModel`, and `Planner::CreatePhysicalPlan`:
//   - `CostParameters`: calibrated operator cost coefficients (exact defaults
//     matching RockSQL's baseline CBO formulas) plus PostgreSQL-style
//     `disable_cost` soft penalty.
//   - `OptimizerToggles`: PostgreSQL-compatible boolean planner toggles
//     (`enable_seqscan`, `enable_indexscan`, `enable_hashjoin`,
//     `enable_mergejoin`, `enable_nestloop`, `enable_inlj`,
//     `enable_runtime_filter`).
//   - `OptimizerConfig`: immutable value-comparable configuration snapshot
//     embedded in `SessionGucs` and `PreparedStatement` Plan Cache
//     invalidation fingerprints.
//   - `OptimizerStats`: optional rewrite-loop convergence diagnostics.
//   - `OptimizerContext`: authoritative context passed to optimizer passes and
//     physical lowering.
//
// Invariant: Keeps minimal includes (`<cstdint>`, `<limits>`,
// `common/base/config.hpp`) and forward-declares `Catalog` so `session.hpp`,
// `planner.hpp`, `cost_model.hpp`, and `optimizer.hpp` can include it cleanly
// without circular header dependencies.
// =============================================================================

#include <cstdint>
#include <limits>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/base/config.hpp"

namespace rocksql {

struct BoundExpr;
class LogicalPropertyDeriver;
class Value;
struct CteLogicalPropertiesMap;
struct PhysicalCteStatsMap;

namespace planner_detail {
struct SubqueryCompileMemo;
}  // namespace planner_detail

// Valid GUC bounds for floating-point cost weights (`seq_page_cost`,
// `random_page_cost`): finite values in `[0.0, 1.0e9]`.
inline constexpr double kMaxCostParamValue = 1.0e9;

// Default and hard upper bounds on Stage 2 fixed-point rewrite loop iterations.
inline constexpr uint32_t kDefaultMaxRewriteIterations = 4;
inline constexpr uint32_t kMaxRewriteIterationsLimit = 16;

// Calibrated operator cost weights.
// INVARIANT: Default field values match RockSQL's baseline `CostModel`
// coefficients so default plans and existing CBO tests exhibit zero drift.
struct CostParameters {
  // User-tunable PostgreSQL-compatible I/O weights:
  double seq_page_cost = 1.0;  // SeqScan per-row cost
  double random_page_cost =
      4.0;  // Non-covering secondary IndexScan / INLJ cost

  // Calibrated internal operator coefficients:
  double index_covering_row_cost =
      1.2;                       // PK & covering secondary IndexScan/INLJ
  double index_seek_cost = 2.0;  // Per-range seek overhead & startup
  double inlj_probe_setup_cost = 10.0;  // Per-probe INLJ seek setup overhead
  // Per-probe setup overhead for non-BKA INLJ range/prefix seeks (no RocksDB
  // Bloom filter, no batched MultiGet, per-outer-row TxnIterator seek across
  // overlapping LSM levels).
  double inlj_range_probe_setup_cost = 30.0;
  double inlj_residual_row_cost =
      0.5;  // Per-inner-row INLJ residual filter cost
  double hash_build_row_cost = 1.5;
  double hash_probe_row_cost = 1.0;
  double join_output_row_cost = 0.2;
  double nlj_pair_cost = 0.5;
  double merge_join_input_row_cost = 0.6;
  double merge_join_output_row_cost = 0.25;
  double sort_comparison_cost = 0.5;
  double topn_heap_comparison_cost = 0.35;

  // PostgreSQL-style soft penalty added to disabled operators so queries still
  // succeed when no alternative operator is legal (e.g. `enable_seqscan = off`
  // on an unindexed table, or all join operators disabled simultaneously).
  double disable_cost = 1.0e10;

  // PostgreSQL-compatible parallel cost GUCs (exposed via SET/SHOW/RESET):
  double parallel_setup_cost = 1000.0;  // Worker spawn & barrier setup overhead
  double parallel_tuple_cost = 0.1;     // Per-tuple worker->coordinator combine

  // Calibrated storage, width, spill, and parallelism weights:
  double baseline_row_width_bytes = 64.0;  // Reference narrow OLTP tuple width
  double row_width_cost_weight = 0.5;      // Width scaling slope above baseline
  double point_get_cost = 1.5;             // RocksDB Bloom PK Point-Get cost
  double spill_io_penalty = 3.0;           // External spill write+read penalty
  double parallel_efficiency = 0.75;       // Amdahl efficiency per extra worker
  double min_parallel_rows = 4096.0;       // Min rows before parallel speedup

  // Calibrated streaming ordered operator weights:
  double stream_agg_row_cost = 0.6;       // Streaming ordered GROUP BY CPU/row
  double sorted_distinct_row_cost = 0.4;  // Streaming ordered DISTINCT CPU/row

  // Columnar/PAX scan coefficients (used when `StorageAccessPath::kind ==
  // AccessPathKind::COLUMNAR_SCAN`; inactive for `ROW_ROCKSDB`).
  double columnar_scan_row_cost = 0.25;
  double columnar_rowgroup_overhead_cost = 0.5;

  bool operator==(const CostParameters&) const = default;
};

inline constexpr CostParameters kDefaultCostParameters{};

// Boolean planner toggles (PostgreSQL-compatible names + RockSQL INLJ / RF).
struct OptimizerToggles {
  bool enable_seqscan = true;
  bool enable_columnar_scan = true;
  bool enable_indexscan = true;
  bool enable_hashjoin = true;
  bool enable_mergejoin = true;
  bool enable_nestloop = true;
  bool enable_inlj = true;
  bool enable_runtime_filter = true;
  bool enable_eager_aggregation = true;
  bool enable_partitioned_topn = true;
  bool enable_cost_based_cte = true;
  bool enable_multi_index_scan = true;
  bool enable_spatial_indexscan = true;
  bool enable_spatial_join = true;

  bool operator==(const OptimizerToggles&) const = default;
};

// Selectivity estimation feature toggles threaded from `OptimizerConfig` into
// `SelectivityEstimator`, `CostModel`, `IndexSelection`, and
// `LogicalPropertyDeriver`.
struct SelectivityConfig {
  bool enable_extended_stats = true;
  bool enable_exponential_backoff = true;

  // Optional non-owning sample bound parameters for Parameter-Sensitive Plan
  // Cache (PSP) variant compilation. Consulted EXCLUSIVELY for cardinality /
  // selectivity estimation — never for constant folding, semantic rewrites, or
  // `known_empty` pruning.
  const std::vector<Value>* sample_params = nullptr;

  // Optional non-owning catalog + snapshot view enabling `BoundExpr`
  // expression-index `IndexStats` selectivity lookups gated by MVCC visibility
  // and partial-index `PredicateImplies`.
  const CatalogView* catalog = nullptr;
  uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max();

  // Optional non-owning canonicalized enclosing AND-conjuncts populated by
  // `EstimateAndConjunctsSelectivityT` so partial-index expression stats are
  // consulted ONLY when the enclosing query implies the index predicate.
  const std::vector<const BoundExpr*>* enclosing_conjuncts = nullptr;

  bool operator==(const SelectivityConfig&) const = default;
};

// Immutable per-statement optimizer configuration snapshot (value-comparable
// for `PreparedStatement` Generic Plan Cache invalidation).
struct OptimizerConfig {
  OptimizerToggles toggles;
  CostParameters cost;
  uint64_t work_mem_bytes = kDefaultWorkMemBytes;
  uint32_t max_parallel_workers = kDefaultMaxParallelWorkersPerGather;
  uint32_t max_rewrite_iterations = kDefaultMaxRewriteIterations;
  // Minimum deduplicated constant count for rewriting an un-indexed or
  // oversized `IN` / `NOT IN` predicate into `HashJoin(SEMI/ANTI, Values)`.
  uint32_t large_in_hash_join_threshold = 64;

  // Enables constraint-driven semantic rewrites (redundant outer &
  // FK inner join elimination, redundant DISTINCT elimination, GROUP BY FD key
  // pruning, and 3VL CHECK-constraint contradiction pruning).
  bool enable_constraint_rewrites = true;

  // Enables multi-column extended statistics (`mcv`, `dependencies`,
  // `ndistinct`) and exponential-backoff multi-predicate selectivity fallback.
  bool enable_extended_stats = true;
  bool enable_exponential_backoff = true;

  // Deterministic DPhyp `EmitCsgCmp` pair enumeration budget before falling
  // back to GOO + Linearized DP (`O(n^3)`), preventing dense cliques from
  // causing planning latency spikes.
  uint32_t max_dphyp_csg_cmp_pairs = 10000;

  bool operator==(const OptimizerConfig&) const = default;
};

[[nodiscard]] inline constexpr SelectivityConfig SelectivityConfigFrom(
    const OptimizerConfig& cfg) noexcept {
  return SelectivityConfig{cfg.enable_extended_stats,
                           cfg.enable_exponential_backoff};
}

// Optional lightweight diagnostics populated by `Optimizer::Optimize` when
// `OptimizerContext::stats != nullptr`.
struct OptimizerStats {
  uint32_t rewrite_iterations = 0;
  bool rewrite_converged = true;
  uint32_t plan_feature_walks = 0;
  uint32_t join_dp_csg_cmp_pairs = 0;
  bool join_dp_used_fallback = false;
  uint32_t eager_agg_rewrites = 0;
  uint32_t partitioned_topn_rewrites = 0;
  uint32_t cte_inlined_count = 0;
  uint32_t multi_index_scans_selected = 0;
  uint32_t subquery_memo_hits = 0;
  uint32_t subquery_memo_misses = 0;
};

// Authoritative context passed to optimizer passes, `CostModel`, and physical
// lowering (`Planner::CreatePhysicalPlan`).
struct OptimizerContext {
  CatalogView catalog;
  uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max();
  OptimizerConfig config;
  OptimizerStats* stats = nullptr;  // Optional non-owning observer.

  // Optional non-owning CTE logical property scope (populated on `CTE_ANCHOR`
  // / `RECURSIVE_UNION` descent so `CTE_SCAN` / `WORK_TABLE_SCAN` leaves
  // inherit producer cardinality, column stats, unique keys, and non-nulls).
  const CteLogicalPropertiesMap* cte_props = nullptr;

  // Optional non-owning memoized `LogicalPropertyDeriver` scoped to the
  // current immutable logical plan tree. Never shared across in-place tree
  // mutations or into newly built expression subquery trees.
  LogicalPropertyDeriver* logical_props = nullptr;

  // Optional non-owning physical CTE stats scope (used by
  // `CostModel::EstimatePhysicalNode` and `ResolvePhysicalColumnSources`).
  const PhysicalCteStatsMap* physical_cte_stats = nullptr;

  // Optional non-owning sample bound parameters for PSP variant compilation
  // (strictly outside `OptimizerConfig` so GUC cache-key equality is unchanged).
  const std::vector<Value>* psp_sample_params = nullptr;

  // Optional non-owning per-compile subquery physical-plan memoization table
  // keyed by `(orig_subquery, outer_slot_fingerprint)` so competing optimizer
  // candidates reuse identical compiled expression subplans in O(1).
  planner_detail::SubqueryCompileMemo* subquery_memo = nullptr;
};

[[nodiscard]] inline constexpr SelectivityConfig SelectivityConfigFrom(
    const OptimizerContext& ctx) noexcept {
  return SelectivityConfig{ctx.config.enable_extended_stats,
                           ctx.config.enable_exponential_backoff,
                           ctx.psp_sample_params, &ctx.catalog,
                           ctx.snapshot_read_ts};
}

}  // namespace rocksql
