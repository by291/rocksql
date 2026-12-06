#pragma once

// =============================================================================
// server/plan_cache_manager.hpp — Prepared Statement Plan Cache & PSP Dispatch
// =============================================================================
//
// Owns PostgreSQL-style Generic vs Custom plan caching, Phase 4.5b Parameter-
// Sensitive Plan (PSP) sensitivity profiling & LRU multi-variant caching, and
// single-use `Parse()` -> run-#1 `BoundStatement` reuse — completely decoupled
// from `Session`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_stmt.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/psp_dispatcher.hpp"
#include "planner/physical_plan.hpp"
#include "server/mdl_extractor.hpp"
#include "server/metadata_lock_planner.hpp"
#include "server/session_config.hpp"

namespace rocksql {

class Catalog;
struct ExecContext;
class Transaction;

namespace ast {
struct Statement;
}  // namespace ast

// Compiled physical plan returned by `PlanCacheManager::PreparePlan()`.
struct PreparedExecutionPlan {
  std::shared_ptr<const PhysicalPlanNode> physical_plan;
  BoundStmtKind bound_kind = BoundStmtKind::SELECT;
};

// Immutable cached Generic Plan compiled for a `PreparedStatement` together
// with its invalidation fingerprint, post-bind sequence MDL requirements, and
// MVCC metadata-creation watermark.
struct CachedGenericPlan {
  std::shared_ptr<const PhysicalPlanNode> physical_plan;
  BoundStmtKind bound_kind = BoundStmtKind::SELECT;
  std::vector<ColumnSchema> output_schema;
  std::vector<MdlLockTarget> post_bind_seq_mdl_targets;
  double estimated_cost = 0.0;

  uint64_t ddl_epoch = 0;
  std::vector<std::string> search_path;
  std::string timezone;
  std::vector<LogicalType> param_types;
  std::vector<std::pair<uint32_t, uint64_t>> table_stats_versions;
  OptimizerConfig optimizer_config;

  // Maximum commit timestamp across all indexes, CHECK/FK/NOT NULL constraints,
  // and `min_compatible_read_ts` on referenced tables used when compiling this
  // Generic Plan. An older `REPEATABLE READ` / `SERIALIZABLE` snapshot
  // (`txn.read_ts() < max_meta_created_commit_ts`) MUST NOT reuse this plan.
  uint64_t max_meta_created_commit_ts = 0;
};

// Per-`PreparedStatement` plan cache state shared via `std::shared_ptr` between
// `PreparedStatement` and any `Portal` bound from it so closing or overwriting
// the statement never aliases or invalidates an open portal.
struct PlanCacheState {
  static constexpr uint64_t kCustomPlanWarmupCount = 5;
  static constexpr size_t kMaxPspVariants = 8;

  PlanCacheState();
  ~PlanCacheState();

  // Single-use validated `BoundStatement` captured during `Session::Parse()`
  // (Phase 6.2 H6.2), reused on run #1 when `(ddl_epoch, search_path,
  // timezone, param_types)` match and no uncommitted catalog writes exist.
  struct CachedParseBind {
    std::unique_ptr<BoundStatement> bound;
    uint64_t ddl_epoch = 0;
    std::vector<std::string> search_path;
    std::string timezone;
    std::vector<LogicalType> param_types;
  };
  std::optional<CachedParseBind> cached_parse_bind;

  std::optional<CachedGenericPlan> generic_plan;

  // Warmup-window invalidation fingerprint across runs 1..5 and PSP variants.
  bool warmup_tracked = false;
  uint64_t tracked_ddl_epoch = 0;
  std::vector<std::string> tracked_search_path;
  std::string tracked_timezone;
  std::vector<LogicalType> tracked_param_types;
  std::vector<std::pair<uint32_t, uint64_t>> tracked_stats_versions;
  OptimizerConfig tracked_optimizer_config;
  uint64_t custom_plan_count = 0;
  double total_custom_cost = 0.0;

  // Phase 4.5b Parameter-Sensitive Plan Cache (PSP) multi-variant LRU cache
  // (most-recently-used at `back()`, evict `front()` at `kMaxPspVariants`).
  bool psp_profile_computed = false;
  PspStatementProfile psp_profile;
  struct PspVariantEntry {
    uint32_t bucket_key = 0;
    CachedGenericPlan plan;
  };
  std::vector<PspVariantEntry> psp_variants;
  uint64_t total_psp_hits = 0;
  uint64_t total_psp_misses = 0;

  // Cumulative observability counters surfaced by `GetPreparedStatementStats`.
  uint64_t total_custom_executions = 0;
  uint64_t total_generic_executions = 0;
  uint64_t total_invalidations = 0;
  uint64_t total_parse_bind_reuses = 0;
};

// Stateless coordinator compiling, validating, and dispatching cached Generic,
// Custom, and PSP plans for prepared and simple statements.
class PlanCacheManager {
 public:
  // Builds an `OptimizerContext` for `catalog` and `snapshot_read_ts` using
  // the session's active `SessionConfig::effective()` parameters.
  [[nodiscard]] static OptimizerContext BuildOptimizerContext(
      const CatalogView& catalog, const SessionConfig& config,
      uint64_t snapshot_read_ts) noexcept;

  // Compiles or reuses a physical execution plan for `stmt` inside `txn`,
  // acquiring any required post-bind DML sequence MDL via `mdl_planner`.
  [[nodiscard]] static Result<PreparedExecutionPlan> PreparePlan(
      Catalog* catalog, const MetadataLockPlanner& mdl_planner,
      const MdlExecContext& mdl_ctx, const SessionConfig& config,
      const ast::Statement& stmt, Transaction* txn,
      const std::vector<LogicalType>* param_type_hints,
      const ExecContext* exec_ctx, PlanCacheState* plan_cache);
};

}  // namespace rocksql
