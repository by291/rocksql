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
//   - `PhysicalPartitionUpdate`:
//       Handles partitioned parent `UPDATE` / `UPDATE ... FROM`:
//         * Fast path (`!modifies_partition_key_`): strips virtual
//           `partition_id_col_slot` via zero-copy `DataChunk` view when
//           `!has_from_clause_` and delegates directly to lazily instantiated
//           per-child `PhysicalUpdate` sinks.
//         * Cross-partition path (`modifies_partition_key_`): runs two-phase
//           row movement — Phase 1 locks/EPQ-checks source rows, forwards
//           same-partition rows to `child_updates_`, and deletes cross-partition
//           source rows (PK + inline indexes + external TOAST blobs + incoming
//           FKs) while staging fully detoasted destination rows into a
//           spillable `CrossPartitionMoveBuffer`; Phase 2 finalizes all
//           `child_updates_`, drains moved rows into `child_inserts_` (fresh
//           TOAST re-encoding under destination `storage_id`/`col_id`, fresh
//           `_rowid` on keyless tables, `PendingWriteKind`-aware swap safety),
//           and seals `DmlReturningState` once.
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
  bool has_generated_partition_key_ = false;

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

namespace partition_dml_detail {

// Clones parent/child-local `CompiledInlineIndex` templates matching
// `child_tbl`'s concrete indexes (`child_idx.index_id == ci.index_id` for
// child-local indexes or `child_idx.parent_index_id == ci.index_id` for
// inherited indexes) and remaps each `index_id` onto `child_idx.index_id`.
[[nodiscard]] std::vector<CompiledInlineIndex> RemapInlineIndexesForChild(
    const TableCatalogEntry& child_tbl,
    std::span<const CompiledInlineIndex> parent_inline_indexes);

// Clones `PhysicalCheckConstraint` templates applicable to `child_tid`
// (parent-wide checks with `target_table_id == 0` plus child-local checks with
// `target_table_id == child_tid`). Passing `child_tid == 0` clones parent-wide
// checks only.
[[nodiscard]] std::vector<PhysicalCheckConstraint>
CloneCheckConstraintsForChild(std::span<const PhysicalCheckConstraint> src,
                              uint32_t child_tid);

// Clones parent `CompiledGeneratedCol` templates for a concrete child.
[[nodiscard]] std::vector<CompiledGeneratedCol> CloneGeneratedCols(
    std::span<const CompiledGeneratedCol> src);

// Extracts `DataChunk` column types for initializing per-child sub-chunks.
[[nodiscard]] std::vector<LogicalType> ExtractChunkTypes(
    const DataChunk& chunk);

}  // namespace partition_dml_detail

// Partitioned parent `UPDATE` / `UPDATE ... FROM` sink supporting both
// same-partition fast delegation and two-phase cross-partition row migration.
class PhysicalPartitionUpdate final : public PhysicalSink {
 public:
  PhysicalPartitionUpdate(
      std::shared_ptr<const TableCatalogEntry> parent_table,
      uint32_t partition_id_col_slot,
      std::vector<PhysicalUpdateAssignment> assignments, Transaction* txn,
      std::unique_ptr<PhysicalExpr> where_predicate = nullptr,
      const ExecContext* exec_ctx = nullptr,
      std::shared_ptr<DmlReturningState> returning_state = nullptr,
      bool has_from_clause = false, std::vector<uint32_t> target_col_slots = {},
      std::vector<uint32_t> extra_returning_col_slots = {},
      std::vector<PhysicalCheckConstraint> check_constraints = {},
      Catalog* catalog = nullptr,
      std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs =
          nullptr,
      std::vector<CompiledGeneratedCol> generated_cols = {},
      std::vector<CompiledInlineIndex> inline_indexes = {});

  ~PhysicalPartitionUpdate() override;

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] uint64_t RowsAffected() const noexcept override;

 private:
  struct CrossPartitionMoveBuffer;

  struct CachedSourceChild {
    std::shared_ptr<const TableCatalogEntry> table;
    std::vector<CompiledInlineIndex> inline_indexes;
    bool compat_checked = false;
    bool has_incoming_fks = false;
  };

  [[nodiscard]] Result<CachedSourceChild*> GetOrCacheSourceChild(
      uint32_t child_tid);
  [[nodiscard]] Result<PhysicalUpdate*> GetOrCreateChildUpdate(
      uint32_t child_tid);
  [[nodiscard]] Result<PhysicalInsert*> GetOrCreateChildInsert(
      uint32_t child_tid);

  [[nodiscard]] Status DispatchToChildUpdate(uint32_t child_tid,
                                             const DataChunk& chunk);
  [[nodiscard]] Status DispatchContiguousRunsToChildUpdates(
      const DataChunk& chunk, std::span<const uint32_t> row_tids);

  [[nodiscard]] Result<uint32_t> RouteKeyValues(
      std::span<const Value> key_vals,
      std::shared_ptr<const PartitionDirectory>* cached_dir);

  [[nodiscard]] Status EvaluateAssignments(const DataChunk& chunk,
                                           std::vector<Vector>* out_vecs);

  [[nodiscard]] Status DeleteMovedSourceRow(
      const CachedSourceChild& src, std::string_view old_pk_key,
      std::span<const Value> old_row, std::span<const Value> pk_vals,
      std::string_view old_raw_row, std::optional<uint64_t> epq_conflict_ts);

  std::shared_ptr<const TableCatalogEntry> parent_table_;
  uint32_t partition_id_col_slot_ = UINT32_MAX;
  std::vector<PhysicalUpdateAssignment> assignments_;
  ExpressionExecutor assignment_exec_;
  bool assignment_exec_ready_ = false;
  Transaction* txn_ = nullptr;
  std::unique_ptr<PhysicalExpr> where_predicate_;
  const ExecContext* exec_ctx_ = nullptr;
  std::shared_ptr<DmlReturningState> returning_state_;
  bool has_from_clause_ = false;
  std::vector<uint32_t> target_col_slots_;
  std::vector<uint32_t> extra_returning_col_slots_;
  std::vector<PhysicalCheckConstraint> check_constraints_;
  std::vector<PhysicalCheckConstraint> parent_check_constraints_;
  Catalog* catalog_ = nullptr;
  std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs_;
  std::vector<CompiledGeneratedCol> generated_cols_;
  std::vector<CompiledGeneratedCol> affected_generated_cols_;
  std::vector<CompiledInlineIndex> inline_indexes_;

  size_t user_col_count_ = 0;
  std::vector<LogicalType> full_schema_types_;
  std::vector<uint32_t> all_col_indices_;
  std::vector<LogicalType> user_schema_types_;
  std::vector<uint32_t> user_col_indices_;
  std::vector<LogicalType> extra_returning_types_;
  std::vector<uint32_t> extra_returning_indices_;
  std::vector<uint32_t> key_col_indices_;
  bool modifies_partition_key_ = false;
  bool has_volatile_assignment_ = false;

  ankerl::unordered_dense::map<uint32_t, CachedSourceChild> source_children_;
  ankerl::unordered_dense::map<uint32_t, std::unique_ptr<PhysicalUpdate>>
      child_updates_;
  std::vector<uint32_t> child_update_order_;
  ankerl::unordered_dense::map<uint32_t, std::unique_ptr<PhysicalInsert>>
      child_inserts_;
  std::vector<uint32_t> child_insert_order_;

  std::unique_ptr<DmlTargetPkSet> seen_target_pks_;
  std::unique_ptr<FkEnforcer> src_fk_enforcer_;
  std::unique_ptr<CrossPartitionMoveBuffer> move_buffer_;
  uint64_t moved_rows_ = 0;
};

}  // namespace rocksql
