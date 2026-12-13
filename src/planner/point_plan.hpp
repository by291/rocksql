#pragma once

// =============================================================================
// planner/point_plan.hpp — Zero-Pipeline Single-Row Point SELECT Plan IR
// =============================================================================
//
// Binder-free physical IR produced by `PointPlanner::TryBuildPointSelectPlan`
// (`rocksql_optimizer`) and executed directly by `ExecutePointSelect`
// (`rocksql_execution`) with zero `PipelineBuilder`, `PipelineDriver`,
// `DataChunk`, or `QueryMemoryPool` overhead.
//
// Layer Isolation:
//   - Lives in `rocksql_physical_plan` (`PUBLIC rocksql_catalog rocksql_function`).
//   - Strictly FREE of `binder/`, `parser/`, `optimizer/`, `execution/`, and
//     `server/` includes.
// =============================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/types/type.hpp"
#include "planner/physical_expr.hpp"
#include "planner/plan_types.hpp"

namespace rocksql {

// Compiled zero-pipeline execution plan for a single-table primary-key or
// snapshot-visible unique-secondary-index equality `SELECT` returning at most
// one row.
//
// Slot Layout Invariant:
//   - `needed_col_indices` lists the deduplicated base-table column indices
//     referenced by `residual_filter` and `select_exprs` (ordered ascending).
//   - Every `PhysicalColumnRefExpr::col_idx` inside `residual_filter` and
//     `select_exprs` addresses `0 .. needed_col_indices.size() - 1`.
//   - `key_exprs`, `limit_expr`, and `offset_expr` contain zero column
//     references and evaluate directly against `ExecContext::config.params`.
struct PointPlan {
  // Maps one `needed_col_indices[i]` slot onto its source cell inside a
  // covering unique secondary index `(logical_key, encoded_val)` entry:
  //   - `from_idx == true`:  `pos` indexes `unique_index->key_columns`.
  //   - `from_idx == false`: `pos` indexes `table->pk_col_indices`.
  struct CoveringSlot {
    bool from_idx = false;
    uint32_t pos = 0;
  };

  // Target base table metadata (immutable catalog snapshot).
  std::shared_ptr<const TableCatalogEntry> table;

  // `std::nullopt` for clustered primary-key lookup; populated for a
  // snapshot-visible unique secondary index lookup.
  std::optional<IndexCatalogEntry> unique_index;

  // True iff `unique_index.has_value()` and every column in
  // `needed_col_indices` can be decoded directly from the index `(key, val)`
  // without a second base-table `Transaction::Get()`.
  bool is_covering = false;

  // Point lookup key expressions ordered 1:1 with `table->pk_col_indices` (PK)
  // or `unique_index->key_columns` (unique secondary index), already coerced
  // to each key column's declared `LogicalType`.
  std::vector<std::unique_ptr<PhysicalExpr>> key_exprs;

  // Minimal deduplicated base-table column indices decoded from `RowCodec` (or
  // covering index cells) for `residual_filter` and `select_exprs`.
  std::vector<uint32_t> needed_col_indices;

  // Declared `LogicalType` aligned 1:1 with `needed_col_indices`.
  std::vector<LogicalType> needed_col_types;

  // Cached full base-table column types (`0 .. table->columns.size() - 1`)
  // passed directly to `DecodeTableRow` without per-query allocation.
  std::vector<LogicalType> full_table_types;

  // Precomputed secondary-index key metadata (`idx_types`, `idx_is_desc`,
  // `pk_types`, and `covering_slots` aligned 1:1 with `needed_col_indices`)
  // populated once at plan time when `unique_index.has_value()`.
  std::vector<LogicalType> idx_types;
  std::vector<bool> idx_is_desc;
  std::vector<LogicalType> pk_types;
  std::vector<CoveringSlot> covering_slots;

  // Optional residual `WHERE` predicate beyond the matched key equalities.
  std::unique_ptr<PhysicalExpr> residual_filter;

  // Output projection expressions aligned 1:1 with `output_schema`.
  std::vector<std::unique_ptr<PhysicalExpr>> select_exprs;
  std::vector<ColumnSchema> output_schema;

  // Optional `LIMIT` and `OFFSET` expressions (`INT8`), validated before
  // storage lookup so negative bounds fail identically to `PhysicalLimit`.
  std::unique_ptr<PhysicalExpr> limit_expr;
  std::unique_ptr<PhysicalExpr> offset_expr;

  // Highest `created_commit_ts` of any index referenced by this plan (`0` for
  // primary-key lookups or uncommitted creator-overlay indexes) so plan-cache
  // MVCC snapshot gating validates visibility in O(1).
  uint64_t max_index_created_commit_ts = 0;

  // Nominal cost estimate in microseconds for `PreparedStatementStats`.
  uint64_t estimated_cost_micros = 1;

  PointPlan() = default;
  ~PointPlan() = default;

  PointPlan(const PointPlan&) = delete;
  PointPlan& operator=(const PointPlan&) = delete;
  PointPlan(PointPlan&&) noexcept = default;
  PointPlan& operator=(PointPlan&&) noexcept = default;
};

}  // namespace rocksql
