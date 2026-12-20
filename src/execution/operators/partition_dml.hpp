#pragma once

// =============================================================================
// execution/operators/partition_dml.hpp — Partitioned Parent DML Sinks
// =============================================================================
//
// Declares the partitioned parent DML execution sinks:
//   - `PhysicalPartitionInsert`:
//       Routes incoming rows across `RANGE` / `LIST` / `HASH` partitions via
//       `PartitionDirectory::RouteRow` (with a zero-copy single-child fast
//       path, Stage 1C `ensure_auto_partition` hook, lazy per-child
//       `PhysicalInsert` instantiation, parent-to-child arbiter/index ID
//       remapping, and `ON CONFLICT DO UPDATE` cross-partition row movement).
//   - `PhysicalPartitionDelete`:
//       Dispatches rows tagged with virtual `kPartitionTableIdColIdx` to
//       lazily instantiated per-child `PhysicalDelete` sinks (with single-child
//       zero-copy fast path and unified `DmlReturningState` finalization).
// =============================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator_base.hpp"
#include "execution/operators/dml_operators.hpp"
#include "plan/physical_expr.hpp"

namespace rocksql {

class Catalog;
class PartitionDirectory;
class Transaction;

// Partitioned parent `INSERT` / `COPY FROM` sink delegating row-level writes,
// constraints, index updates, and `ON CONFLICT` handling to lazily created
// per-child `PhysicalInsert` sinks.
class PhysicalPartitionInsert final : public PhysicalSink {
 public:
  PhysicalPartitionInsert(
      std::shared_ptr<const TableCatalogEntry> parent_table, Transaction* txn,
      Catalog* catalog,
      std::shared_ptr<DmlReturningState> returning_state = nullptr,
      std::optional<PhysicalOnConflict> on_conflict = std::nullopt,
      const ExecContext* exec_ctx = nullptr,
      std::vector<PhysicalCheckConstraint> check_constraints = {},
      std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs =
          nullptr,
      std::vector<CompiledGeneratedCol> generated_cols = {},
      std::vector<CompiledInlineIndex> inline_indexes = {});

  ~PhysicalPartitionInsert() override;

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] uint64_t RowsAffected() const noexcept override;

 private:
  [[nodiscard]] Result<uint32_t> RouteKeyValues(
      std::span<const Value> key_vals,
      std::shared_ptr<const PartitionDirectory>* cached_dir);

  [[nodiscard]] Result<PhysicalInsert*> GetOrCreateChildInsert(
      uint32_t child_tid);

  [[nodiscard]] Status HandleCrossPartitionMove(
      std::span<const Value> moved_user_row);

  std::shared_ptr<const TableCatalogEntry> parent_table_;
  Transaction* txn_ = nullptr;
  Catalog* catalog_ = nullptr;
  std::shared_ptr<DmlReturningState> returning_state_;
  std::optional<PhysicalOnConflict> on_conflict_;
  const ExecContext* exec_ctx_ = nullptr;
  std::vector<PhysicalCheckConstraint> check_constraints_;
  std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs_;
  std::vector<CompiledGeneratedCol> generated_cols_;
  std::vector<CompiledInlineIndex> inline_indexes_;

  std::vector<uint32_t> key_col_indices_;
  std::vector<LogicalType> user_schema_types_;
  size_t user_col_count_ = 0;

  // Lazily instantiated child `PhysicalInsert` sinks keyed by `child_tid`,
  // with deterministic insertion order preserved in `child_order_`.
  ankerl::unordered_dense::map<uint32_t, std::unique_ptr<PhysicalInsert>>
      child_inserts_;
  std::vector<uint32_t> child_order_;
};

// Partitioned parent `DELETE` / `DELETE ... USING` sink routing scanned rows
// (tagged via `partition_id_col_slot`) to lazily created per-child
// `PhysicalDelete` sinks.
class PhysicalPartitionDelete final : public PhysicalSink {
 public:
  PhysicalPartitionDelete(
      std::shared_ptr<const TableCatalogEntry> parent_table,
      uint32_t partition_id_col_slot, Transaction* txn,
      std::unique_ptr<PhysicalExpr> where_predicate = nullptr,
      const ExecContext* exec_ctx = nullptr,
      std::shared_ptr<DmlReturningState> returning_state = nullptr,
      bool has_from_clause = false, std::vector<uint32_t> target_col_slots = {},
      std::vector<uint32_t> extra_returning_col_slots = {},
      Catalog* catalog = nullptr,
      std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs =
          nullptr,
      std::vector<CompiledInlineIndex> inline_indexes = {});

  ~PhysicalPartitionDelete() override;

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] uint64_t RowsAffected() const noexcept override;

 private:
  [[nodiscard]] Result<PhysicalDelete*> GetOrCreateChildDelete(
      uint32_t child_tid);

  std::shared_ptr<const TableCatalogEntry> parent_table_;
  uint32_t partition_id_col_slot_ = UINT32_MAX;
  Transaction* txn_ = nullptr;
  std::unique_ptr<PhysicalExpr> where_predicate_;
  const ExecContext* exec_ctx_ = nullptr;
  std::shared_ptr<DmlReturningState> returning_state_;
  bool has_from_clause_ = false;
  std::vector<uint32_t> target_col_slots_;
  std::vector<uint32_t> extra_returning_col_slots_;
  Catalog* catalog_ = nullptr;
  std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs_;
  std::vector<CompiledInlineIndex> inline_indexes_;

  ankerl::unordered_dense::map<uint32_t, std::unique_ptr<PhysicalDelete>>
      child_deletes_;
  std::vector<uint32_t> child_order_;
};

}  // namespace rocksql
