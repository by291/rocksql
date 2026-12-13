#pragma once

// =============================================================================
// optimizer/analysis/logical_properties.hpp — Logical Properties & Memoized Deriver
// =============================================================================
//
// First-class, purely logical property derivation and scoped O(N) memoization
// over immutable `LogicalPlanNode` trees (independent of `CostParameters` and
// `OptimizerToggles`):
//   - `UniqueKey`: minimal candidate keys distinguishing PostgreSQL
//     `NULLS DISTINCT` unique constraints (`nulls_distinct == true`) from
//     strict `IS NOT DISTINCT FROM` keys (`nulls_distinct == false`).
//   - `FunctionalDependency`: `determinant -> dependents` holding under
//     `IS NOT DISTINCT FROM` equality (restricted to exact-equality types so
//     distinctly observable equal values like `-0.0`/`+0.0`, `'1 day'`/`'24h'`,
//     or `'1'::jsonb`/`'1.0'::jsonb` never produce unsound FDs).
//   - `LogicalProperties`: `estimated_rows`, `known_empty`, `max_one_row`,
//     `column_stats` (`LogicalColumnStatMap`), `unique_keys`,
//     `non_null_bindings`, and `functional_dependencies`, plus Armstrong
//     closure helpers (`IsNonNull`, `IsConstant`, `HasUniqueKeySubsetOf`,
//     `Closure`, `Determines`).
//   - `CteLogicalPropertiesMap`: strictly separated `cte_producers` (populated
//     by `LogicalCteAnchor`, read by `LogicalCteScan`) and
//     `work_table_producers` (populated by `LogicalRecursiveUnion`, read by
//     `LogicalWorkTableScan`) so recursive CTEs sharing `cte_id` never collide.
//   - `LogicalPropertyDeriver`: external scoped memoizer bound to one
//     immutable logical tree snapshot (never stored inside mutable
//     `LogicalPlanNode`s, eliminating stale ancestor-cache hazards).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "binder/bound_expr.hpp"
#include "optimizer/cbo/cost_model.hpp"
#include "optimizer/logical_plan.hpp"

namespace rocksql {

// Canonical sorted, deduplicated, non-empty candidate key over a node's output
// `LogicalPlanNode::bindings`.
struct UniqueKey {
  std::vector<ColumnBinding> columns;

  // Semantic discriminator:
  //   - `false` (STRICT / `IS NOT DISTINCT FROM` unique):
  //       No two output rows agree on `columns` even when columns hold NULLs.
  //       Safe for DISTINCT elimination, GROUP BY FD pruning, and all joins.
  //   - `true` (PG `NULLS DISTINCT` unique with >= 1 nullable column):
  //       Multiple NULL-containing rows may coexist, but any all-non-NULL key
  //       tuple matches AT MOST ONE row under SQL 3VL `=`. Safe for SQL `=`
  //       equi-join cardinality / LEFT JOIN elimination, NOT for DISTINCT or
  //       GROUP BY FD pruning.
  bool nulls_distinct = false;

  bool operator==(const UniqueKey&) const = default;
};

// Functional dependency `determinant -> dependents` holding across all output
// rows under `IS NOT DISTINCT FROM` equality:
//   - Both vectors are strictly sorted, deduplicated subsets of `node.bindings`.
//   - `dependents` is non-empty and disjoint from `determinant`.
//   - Empty `determinant` (`{} -> {x}`) denotes a constant column `x`.
struct FunctionalDependency {
  std::vector<ColumnBinding> determinant;
  std::vector<ColumnBinding> dependents;

  bool operator==(const FunctionalDependency&) const = default;
};

// Hard bounds preventing combinatorial explosion on multi-way cross joins.
inline constexpr size_t kMaxUniqueKeys = 16;
inline constexpr size_t kMaxFunctionalDeps = 64;

// Purely logical cardinality, statistics, and constraint summary for one
// `LogicalPlanNode`.
//
// Invariants:
//   - Every `ColumnBinding` in `column_stats`, `unique_keys`,
//     `non_null_bindings`, and `functional_dependencies` belongs to
//     `node.bindings`.
//   - `known_empty == true` implies `max_one_row == true` and
//     `estimated_rows == 0.0`.
//   - `TableStats::row_count == 0` sets `estimated_rows = 0.0` ONLY (never
//     `known_empty = true`), because catalog stats may be stale.
struct LogicalProperties {
  double estimated_rows = 1.0;
  bool known_empty = false;
  bool max_one_row = false;

  LogicalColumnStatMap column_stats;
  std::vector<UniqueKey> unique_keys;
  ankerl::unordered_dense::set<ColumnBinding> non_null_bindings;
  std::vector<FunctionalDependency> functional_dependencies;

  [[nodiscard]] bool IsNonNull(ColumnBinding b) const noexcept;
  [[nodiscard]] bool IsConstant(ColumnBinding b) const noexcept;

  // Returns `true` iff `max_one_row == true` OR some `UniqueKey K` in
  // `unique_keys` (with `!K.nulls_distinct` when `require_strict == true`)
  // satisfies `K.columns ⊆ cols`.
  [[nodiscard]] bool HasUniqueKeySubsetOf(
      const ankerl::unordered_dense::set<ColumnBinding>& cols,
      bool require_strict = true) const noexcept;

  // Computes the Armstrong attribute closure of `seed` over `output_bindings`
  // using `max_one_row`, strict `unique_keys`, and `functional_dependencies`.
  [[nodiscard]] ankerl::unordered_dense::set<ColumnBinding> Closure(
      const ankerl::unordered_dense::set<ColumnBinding>& seed,
      const std::vector<ColumnBinding>& output_bindings) const;

  // Returns `true` iff `lhs` functionally determines `rhs` across all output
  // rows (under `IS NOT DISTINCT FROM` equality).
  [[nodiscard]] bool Determines(
      const ankerl::unordered_dense::set<ColumnBinding>& lhs, ColumnBinding rhs,
      const std::vector<ColumnBinding>& output_bindings) const;
};

// Producer summary registered by `LogicalCteAnchor` / `LogicalRecursiveUnion`
// and positionally remapped by downstream `LogicalCteScan` /
// `LogicalWorkTableScan` consumers.
struct CteProducerProperties {
  LogicalProperties props;
  std::vector<ColumnBinding> output_bindings;
};

// Scoped CTE property environment with strictly separated namespaces so a
// materialized recursive CTE (`LogicalCteAnchor(id)` wrapping
// `LogicalRecursiveUnion(id)`) never collides between its working-table scans
// and outer CTE scans.
struct CteLogicalPropertiesMap {
  ankerl::unordered_dense::map<uint64_t, CteProducerProperties> cte_producers;
  ankerl::unordered_dense::map<uint64_t, CteProducerProperties>
      work_table_producers;
};

// Returns `true` iff values of `type` that compare equal under
// `IS NOT DISTINCT FROM` are indistinguishable under all SQL observations
// (true for exact scalars and composites composed solely of them; false for
// `FLOAT8`, `INTERVAL`, `JSONB`, `SQL_NULL`, `INVALID`, and composites
// containing them).
[[nodiscard]] bool IsExactFdType(const LogicalType& type) noexcept;

// Remaps `prod_props` positionally from `prod_bindings` onto `target_bindings`
// (used for `LogicalSubquery`, `LogicalCteScan`, and `LogicalWorkTableScan`).
[[nodiscard]] LogicalProperties RemapLogicalPropertiesByPosition(
    const LogicalProperties& prod_props,
    const std::vector<ColumnBinding>& prod_bindings,
    const std::vector<ColumnBinding>& target_bindings);

// External scoped memoizer deriving `LogicalProperties` in a single O(N) pass
// over an immutable `LogicalPlanNode` tree.
class LogicalPropertyDeriver {
 public:
  explicit LogicalPropertyDeriver(
      const CatalogView& catalog,
      uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max(),
      const CteLogicalPropertiesMap* outer_ctes = nullptr,
      SelectivityConfig sel_cfg = {});

  // Returns cached `LogicalProperties` for `node`, deriving bottom-up on first
  // visit and hitting the O(1) cache on subsequent lookups. Visits ALL child
  // subtrees (including DML sinks and INLJ inner scans) so calling `Derive`
  // once at the root pre-warms every descendant.
  [[nodiscard]] const LogicalProperties& Derive(const LogicalPlanNode& node);

  void Clear() noexcept;

  [[nodiscard]] uint64_t cache_hits() const noexcept { return cache_hits_; }
  [[nodiscard]] uint64_t cache_misses() const noexcept { return cache_misses_; }

 private:
  [[nodiscard]] LogicalProperties ComputeNode(const LogicalPlanNode& node);

  // Domain-cohesive `ComputeNode` handlers keeping each operator family small
  // and readable while sharing `Derive()`, `catalog_`, and `active_ctes_`.
  [[nodiscard]] LogicalProperties ComputeScanNode(const LogicalPlanNode& node);
  [[nodiscard]] LogicalProperties ComputeCteNode(const LogicalPlanNode& node);
  [[nodiscard]] LogicalProperties ComputeFilterOrProjectionNode(
      const LogicalPlanNode& node);
  [[nodiscard]] LogicalProperties ComputeJoinOrInljNode(
      const LogicalPlanNode& node);
  [[nodiscard]] LogicalProperties ComputeAggregateOrWindowNode(
      const LogicalPlanNode& node);
  [[nodiscard]] LogicalProperties ComputeSetOpOrPassThroughNode(
      const LogicalPlanNode& node);

  CatalogView catalog_;
  uint64_t snapshot_read_ts_ = std::numeric_limits<uint64_t>::max();
  CteLogicalPropertiesMap active_ctes_;
  SelectivityConfig sel_cfg_{};
  // Stable-address storage (`std::deque`) indexed by a flat hash map so
  // `Derive()` returns valid `const LogicalProperties&` references even when
  // nested recursive `Derive()` calls insert new entries.
  std::deque<LogicalProperties> cache_storage_;
  ankerl::unordered_dense::map<const LogicalPlanNode*, size_t> cache_index_;
  uint64_t next_cte_scan_remap_id_ = 0;
  uint64_t cache_hits_ = 0;
  uint64_t cache_misses_ = 0;
};

}  // namespace rocksql
