#pragma once

// =============================================================================
// execution/dml_operators.hpp — MVCC DML Physical Sinks & RETURNING Streaming
// =============================================================================
//
// Declares the terminal DML pipeline sinks writing into MVCC `Transaction` and
// the shared columnar state used when `RETURNING` is requested (`R4`):
//   - `DmlReturningState` / `DmlReturningSource`: Zero-overhead columnar
//     pipeline-breaker buffer connecting DML sinks to downstream `Projection`
//   - `PhysicalInsert`: Constraint & index-aware row insertion
//   - `PhysicalUpdate`: Halloween-safe two-path MVCC update (streaming fast
//     path + PIMPL-isolated spillable PK/UNIQUE-shifting slow path)
//   - `PhysicalDelete`: Pessimistic row-locking MVCC deletion
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog_types.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator_base.hpp"

namespace rocksql {

class Catalog;
class Transaction;

// Shared columnar buffer connecting a DML sink (`PhysicalInsert`,
// `PhysicalUpdate`, `PhysicalDelete`) to `DmlReturningSource` across a
// pipeline break when a `RETURNING` clause is present (`R4` DML output
// streaming).
//
// Zero-overhead invariant: when no `RETURNING` clause is present, DML sinks
// receive `nullptr` and never allocate or touch `DmlReturningState`.
struct DmlReturningState {
  std::vector<LogicalType> output_types;
  std::vector<DataChunk> chunks;
  uint64_t rows_affected = 0;
  bool finalized = false;

  // Appends one affected user-visible row (`user_row.size() ==
  // output_types.size()`) into the active columnar `DataChunk`, opening a new
  // `kStandardVectorSize`-row chunk whenever the current one fills.
  void AppendRow(std::span<const Value> user_row);

  // Marks the producing DML sink completed with its authoritative row count.
  void MarkFinalized(uint64_t total_rows) noexcept {
    rows_affected = total_rows;
    finalized = true;
  }
};

// Downstream pipeline source draining columnar `DataChunk`s emitted by a
// DML sink into an enclosing `PhysicalProjection(returning_exprs)` via
// zero-copy vector references (`DrainBufferedDataChunk`).
class DmlReturningSource final : public PhysicalSource {
 public:
  explicit DmlReturningSource(std::shared_ptr<DmlReturningState> state);

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

 private:
  std::shared_ptr<DmlReturningState> state_;
  std::vector<LogicalType> output_types_;
  size_t chunk_cursor_ = 0;
};

// Pipeline sink validating `NOT NULL` (`23502`) and primary key uniqueness
// (`23505` against both `stmt_write_set_` and committed MVCC state), allocating
// hidden `_rowid`s when needed, and buffering `WriteIntent::INSERT` puts into
// the active `Transaction`.
class PhysicalInsert final : public PhysicalSink {
 public:
  PhysicalInsert(std::shared_ptr<const TableCatalogEntry> table,
                 Transaction* txn, Catalog* catalog,
                 std::shared_ptr<DmlReturningState> returning_state = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] uint64_t rows_inserted() const noexcept {
    return rows_inserted_;
  }

 private:
  std::shared_ptr<const TableCatalogEntry> table_;
  Transaction* txn_ = nullptr;
  Catalog* catalog_ = nullptr;
  std::shared_ptr<DmlReturningState> returning_state_;
  uint64_t rows_inserted_ = 0;
};

// Halloween-safe two-phase MVCC update sink with pessimistic row locking,
// single-table `READ COMMITTED` EvalPlanQual (EPQ), and two-path execution:
//   - Streaming Fast Path (`!modifies_pk_ && !modifies_unique_index_`):
//     1. `Consume()` acquires `EXCLUSIVE` locks on each candidate `old_pk_key`,
//        runs post-lock MVCC / EPQ verification, evaluates `SET` expressions,
//        enforces `NOT NULL` (`23502`), and streams mutations directly into
//        `txn_->BufferPut` / `txn_->BufferDelete` (`O(1)` operator memory,
//        skipping untouched secondary indexes).
//     2. `Finalize()` is an immediate no-op returning `Status::Ok()`.
//   - Spillable Slow Path (`modifies_pk_ || modifies_unique_index_`):
//     1. `Consume()` locks candidate rows, runs EPQ and `SET` evaluation, and
//        immediately encodes compact `RowMutationPlan`s into `UpdatePlanBuffer`
//        (enforcing `txn_max_write_bytes` fail-fast `53400` and spilling plans,
//        vacated keys, and target keys to `<data_dir>/tmp/upd_<txn_id>_*.spill`
//        once resident memory reaches `txn_buffer_spill_bytes`).
//     2. `Finalize()` validates intra-statement uniqueness via linear K-Way
//        merge before locking destination PKs, checks external uniqueness for
//        non-vacated targets, emits vacated tombstones (C1) then updated puts
//        (C2), and unlinks all temporary spill files.
class PhysicalUpdate final : public PhysicalSink {
 public:
  PhysicalUpdate(std::shared_ptr<const TableCatalogEntry> table,
                 std::vector<BoundUpdateAssignment> assignments,
                 Transaction* txn,
                 std::unique_ptr<BoundExpr> where_predicate = nullptr,
                 const ExecContext* exec_ctx = nullptr,
                 std::shared_ptr<DmlReturningState> returning_state = nullptr);
  ~PhysicalUpdate() override;

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] uint64_t rows_updated() const noexcept {
    return rows_updated_;
  }

 private:
  struct UpdatePlanBuffer;

  [[nodiscard]] Status ApplyStreamingUpdateRow(
      std::span<const Value> old_row, std::span<const Value> new_row,
      std::vector<Value>* pk_vals);
  [[nodiscard]] Status EmitOrBufferRow(std::span<const Value> old_row,
                                       std::span<const Value> new_row,
                                       std::vector<Value>* old_pk_vals,
                                       std::vector<Value>* new_pk_vals);
  [[nodiscard]] Status FinalizeSlowPath();

  std::shared_ptr<const TableCatalogEntry> table_;
  std::vector<BoundUpdateAssignment> assignments_;
  Transaction* txn_ = nullptr;
  std::unique_ptr<BoundExpr> where_predicate_;
  const ExecContext* exec_ctx_ = nullptr;
  std::shared_ptr<DmlReturningState> returning_state_;
  std::vector<LogicalType> full_schema_types_;
  std::vector<uint32_t> all_col_indices_;
  std::vector<uint32_t> user_col_indices_;
  size_t user_col_count_ = 0;
  bool modifies_pk_ = false;
  bool modifies_unique_index_ = false;
  std::vector<size_t> affected_index_indices_;
  std::unique_ptr<UpdatePlanBuffer> slow_path_buffer_;
  uint64_t rows_updated_ = 0;
};

// MVCC delete sink acquiring `EXCLUSIVE` row locks, checking post-lock
// concurrency (`40001` under `REPEATABLE READ`; `READ COMMITTED` EPQ re-check
// + fresh index key computation), and buffering `BufferDelete` tombstones for
// the base table PK and every secondary/unique index key.
class PhysicalDelete final : public PhysicalSink {
 public:
  PhysicalDelete(std::shared_ptr<const TableCatalogEntry> table,
                 Transaction* txn,
                 std::unique_ptr<BoundExpr> where_predicate = nullptr,
                 const ExecContext* exec_ctx = nullptr,
                 std::shared_ptr<DmlReturningState> returning_state = nullptr);

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] uint64_t rows_deleted() const noexcept {
    return rows_deleted_;
  }

 private:
  std::shared_ptr<const TableCatalogEntry> table_;
  Transaction* txn_ = nullptr;
  std::unique_ptr<BoundExpr> where_predicate_;
  const ExecContext* exec_ctx_ = nullptr;
  std::shared_ptr<DmlReturningState> returning_state_;
  std::vector<LogicalType> full_schema_types_;
  std::vector<uint32_t> all_col_indices_;
  size_t user_col_count_ = 0;
  uint64_t rows_deleted_ = 0;
};

}  // namespace rocksql
