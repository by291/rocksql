#pragma once

// =============================================================================
// server/plan_cache_manager.hpp — Per-Table Versioned Plan Cache & PSP Dispatch
// =============================================================================
//
// Owns PostgreSQL-style Generic vs Custom plan caching, per-table / per-view /
// unqualified-name dependency validation (`PlanDependencySet`), zero-warmup
// `PointPlan` / `PointDML` fast-path dispatch, Parameter-Sensitive Plan (PSP)
// multi-variant caching, single-use `Parse()` -> run-#1 `BoundStatement` reuse,
// and cached canonicalized statement MDL target fingerprints — completely
// decoupled from `Session`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "binder/bound_stmt.hpp"
#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "optimizer/optimizer_context.hpp"
#include "optimizer/psp_dispatcher.hpp"
#include "plan/physical_plan.hpp"
#include "plan/point_plan.hpp"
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

// Per-table 5-epoch dependency tracked on cached plans and MDL target lists.
// Unrelated table DDL leaves all epochs untouched; replica reloptions, parent
// partition topology mutations, `APPEND_ONLY` staging swaps, and dependent
// Continuous Aggregate lifecycle (`cagg_epoch`) bump their respective isolated
// epochs so cached plans invalidate without bumping `schema_epoch`.
struct TableEpochDep {
  uint32_t table_id = 0;
  uint64_t schema_epoch = 0;
  uint64_t replica_epoch = 0;
  uint64_t topology_epoch = 0;
  uint64_t storage_gen_epoch = 0;
  uint64_t cagg_epoch = 0;

  bool operator==(const TableEpochDep&) const = default;
};

// Per-view schema-epoch dependency tracked on cached plans and MDL target
// lists (including transitively expanded views).
struct ViewEpochDep {
  uint32_t view_id = 0;
  uint64_t schema_epoch = 0;

  bool operator==(const ViewEpochDep&) const = default;
};

// Per-Continuous-Aggregate epoch dependency tracked on cached plans and MDL
// target lists (both direct references and views over materialized views).
// `watermark_epoch` advances on every incremental refresh so `realtime = on`
// fusion plans immediately re-bind with the updated watermark `W` without
// invalidating unrelated queries.
struct MatviewEpochDep {
  uint32_t matview_id = 0;
  uint64_t schema_epoch = 0;
  uint64_t watermark_epoch = 0;

  bool operator==(const MatviewEpochDep&) const = default;
};

// Tracks an unqualified relation name referenced by a statement together with
// its resolved `(kind, schema, object_id)` identity at bind / MDL time so
// creating a shadowing relation in an earlier `search_path` schema invalidates
// cached plans and cached MDL targets immediately.
struct UnqualifiedNameDep {
  std::string rel_name;
  ResolvedRelationKind kind = ResolvedRelationKind::NONE;
  std::string resolved_schema;
  uint32_t resolved_id = 0;

  bool operator==(const UnqualifiedNameDep&) const = default;
};

// Fine-grained per-object invalidation fingerprint shared by cached plans,
// parse-bind state, warmup trackers, and canonicalized MDL target lists.
struct PlanDependencySet {
  // Global `Catalog::ddl_epoch()` last verified against this dependency set.
  // When `cat.ddl_epoch() == validated_ddl_epoch`, validation succeeds in one
  // atomic load with zero per-object lookups.
  uint64_t validated_ddl_epoch = 0;

  // `Catalog::schema_ddl_epoch()`, bumped only on `CREATE/DROP/ALTER SCHEMA`.
  uint64_t schema_ddl_epoch = 0;

  std::vector<TableEpochDep> tables;
  std::vector<ViewEpochDep> views;
  std::vector<MatviewEpochDep> matviews;
  std::vector<UnqualifiedNameDep> unqualified_names;

  // True when the statement references objects without individual schema
  // epochs (such as explicit sequences via `nextval(...)` or user composite
  // types in casts), falling back conservatively to exact `ddl_epoch` matching.
  bool require_exact_ddl_epoch = false;
};

// Canonicalized statement MDL target list cached per prepared statement and
// validated via `PlanDependencySet` + `search_path`. Pre-encoded
// `encoded_keys` match `targets` 1:1 to eliminate per-query MDL key formatting
// and string heap allocations on cache hits.
struct CachedStmtMdl {
  std::vector<MdlLockTarget> targets;
  std::vector<std::string> encoded_keys;
  PlanDependencySet deps;
  std::vector<std::string> search_path;
};

// Compiled execution plan returned by `PlanCacheManager::PreparePlan()`.
//
// Invariant:
//   - For zero-pipeline point `SELECT` lookups, `point_plan != nullptr` and
//     `physical_plan == nullptr`.
//   - For all other statements (including point DML `INSERT`/`UPDATE`/`DELETE`),
//     `physical_plan != nullptr` and `point_plan == nullptr`.
struct PreparedExecutionPlan {
  std::shared_ptr<const PhysicalPlanNode> physical_plan;
  std::shared_ptr<const PointPlan> point_plan;
  BoundStmtKind bound_kind = BoundStmtKind::SELECT;
};

// Immutable cached Generic Plan compiled for a `PreparedStatement` together
// with its per-object invalidation fingerprint, post-bind sequence MDL
// requirements, and MVCC metadata-creation watermark.
struct CachedGenericPlan {
  std::shared_ptr<const PhysicalPlanNode> physical_plan;
  std::shared_ptr<const PointPlan> point_plan;
  BoundStmtKind bound_kind = BoundStmtKind::SELECT;
  std::vector<ColumnSchema> output_schema;
  std::vector<MdlLockTarget> post_bind_seq_mdl_targets;
  double estimated_cost = 0.0;
  uint64_t plan_shape_hash = 0;
  bool is_point_fast_path = false;

  PlanDependencySet deps;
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

  // Returns true iff this statement currently retains any evictable compiled
  // payloads (`generic_plan`, `psp_variants`, `cached_parse_bind`, or
  // `cached_stmt_mdl`).
  [[nodiscard]] bool HasCachedPayloads() const noexcept;

  // Estimates resident heap bytes owned by this statement's cached payloads
  // for bounded per-session LRU eviction accounting (`0` when empty).
  [[nodiscard]] uint64_t EstimatedBytes() const noexcept;

  // Releases all compiled plan payloads (`generic_plan`, `psp_variants`,
  // `cached_parse_bind`, `cached_stmt_mdl`) and resets warmup/PSP profiling
  // state while preserving cumulative execution/invalidation counters.
  void EvictCachedPlans() noexcept;

  // Single-use validated `BoundStatement` captured during `Session::Parse()`,
  // reused on run #1 when `(deps, search_path, timezone, param_types)` remain
  // valid and no uncommitted catalog writes exist.
  struct CachedParseBind {
    std::unique_ptr<BoundStatement> bound;
    PlanDependencySet deps;
    std::vector<std::string> search_path;
    std::string timezone;
    std::vector<LogicalType> param_types;
  };
  std::optional<CachedParseBind> cached_parse_bind;

  std::optional<CachedGenericPlan> generic_plan;
  std::optional<CachedStmtMdl> cached_stmt_mdl;

  // Warmup-window invalidation fingerprint across runs 1..5 and PSP variants.
  bool warmup_tracked = false;
  PlanDependencySet tracked_deps;
  std::vector<std::string> tracked_search_path;
  std::string tracked_timezone;
  std::vector<LogicalType> tracked_param_types;
  std::vector<std::pair<uint32_t, uint64_t>> tracked_stats_versions;
  OptimizerConfig tracked_optimizer_config;
  uint64_t custom_plan_count = 0;
  double total_custom_cost = 0.0;
  bool custom_shape_uniform = false;
  uint64_t custom_shape_hash = 0;

  // Parameter-Sensitive Plan Cache (PSP) multi-variant LRU cache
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
  uint64_t total_point_plan_executions = 0;
  uint64_t total_mdl_cache_hits = 0;
};

// Stateless coordinator compiling, validating, and dispatching cached Generic,
// Custom, Point, and PSP plans for prepared and simple statements.
class PlanCacheManager {
 public:
  // Builds an `OptimizerContext` for `catalog` and `snapshot_read_ts` using
  // the session's active `SessionConfig::effective()` parameters.
  [[nodiscard]] static OptimizerContext BuildOptimizerContext(
      const CatalogView& catalog, const SessionConfig& config,
      uint64_t snapshot_read_ts) noexcept;

  // Validates `deps` against `cat`:
  //   - Fast path: returns `true` in 1 atomic load when
  //     `cat.ddl_epoch() == deps->validated_ddl_epoch`.
  //   - Per-object fallback: verifies `schema_ddl_epoch`, every referenced
  //     table/view `schema_epoch`, and every unqualified relation resolution
  //     against `cat.ResolveRelation("", rel_name)`, advancing
  //     `deps->validated_ddl_epoch` when all match.
  [[nodiscard]] static bool ValidateDependencies(const CatalogView& cat,
                                                 PlanDependencySet* deps);

  // Collects a `PlanDependencySet` capturing all referenced user tables,
  // transitive FK tables (for DML), transitively expanded views, and
  // unqualified AST relation names for `stmt` / `bound`.
  [[nodiscard]] static PlanDependencySet BuildPlanDependencySet(
      const ast::Statement& stmt, const BoundStatement* bound,
      const CatalogView& cat);

  // Collects a `PlanDependencySet` for a freshly acquired canonicalized MDL
  // target list `locked_targets`. Returns `std::nullopt` when any `TABLE`
  // target did not resolve to a live table or view (preventing caching of
  // missing-relation error paths).
  [[nodiscard]] static std::optional<PlanDependencySet>
  TryBuildMdlDependencySet(const ast::Statement& stmt,
                           const std::vector<MdlLockTarget>& locked_targets,
                           const CatalogView& cat);

  // Compiles or reuses a physical or zero-pipeline point execution plan for
  // `stmt` inside `txn`, acquiring any required post-bind DML sequence MDL via
  // `mdl_planner`.
  [[nodiscard]] static Result<PreparedExecutionPlan> PreparePlan(
      Catalog* catalog, const MetadataLockPlanner& mdl_planner,
      const MdlExecContext& mdl_ctx, const SessionConfig& config,
      const ast::Statement& stmt, Transaction* txn,
      const std::vector<LogicalType>* param_type_hints,
      const ExecContext* exec_ctx, PlanCacheState* plan_cache);
};

}  // namespace rocksql
