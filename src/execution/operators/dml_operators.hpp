#pragma once

// =============================================================================
// execution/operators/dml_operators.hpp — MVCC DML Physical Sinks & RETURNING Streaming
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
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operator_base.hpp"
#include "plan/physical_expr.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/spill_engine.hpp"
#include "runtime/tuple_data_collection.hpp"

namespace rocksql {

class AppendOnlyWriteBuffer;
class Catalog;
class FkEnforcer;
class DmlTargetPkSet;
class Transaction;
struct PhysicalPlanNode;

namespace detail {
struct PipelineTelemetryTable;
}  // namespace detail

// Shared columnar & spillable buffer connecting a DML sink (`PhysicalInsert`,
// `PhysicalUpdate`, `PhysicalDelete`) to `DmlReturningSource` across a
// pipeline break when a `RETURNING` clause is present.
//
// Zero-overhead invariant: when no `RETURNING` clause is present, DML sinks
// receive `nullptr` and never allocate or touch `DmlReturningState`.
//
// Memory-bounded invariant: small/medium OLTP DMLs stay in memory inside
// `chunks` tracked by `tracker` (zero serialization overhead). Once `tracker`
// crosses `work_mem`, resident chunks are flushed in FIFO order into
// `spill_file` (`SpillStream` with `LZ4`/`Zstd`) and subsequent rows
// stream via `spill_staging_chunk` so arbitrarily large `INSERT/UPDATE/DELETE
// ... RETURNING` statements never OOM.
struct DmlReturningState {
  // Declared FIRST so C++ reverse member destruction releases `chunks`,
  // `spill_staging_chunk`, and `spill_file` strictly before
  // `~OperatorMemoryPool()`.
  OperatorMemoryPool tracker;
  OperatorMemoryPool spill_scratch_pool;
  std::vector<LogicalType> output_types;
  RowLayout layout;
  const ExecContext* exec_ctx = nullptr;
  detail::PipelineTelemetryTable* telemetry = nullptr;
  const PhysicalPlanNode* plan_node = nullptr;

  // In-memory FIFO chunks used while `!spilled`.
  std::vector<DataChunk> chunks;
  uint64_t last_chunk_tracked_bytes = 0;
  uint64_t total_tracked_chunk_bytes = 0;

  // Spill state used once `spilled == true` (`SpillStream`).
  DataChunk spill_staging_chunk;
  SpillStream spill_file;
  std::string ser_buf;
  bool spilled = false;

  uint64_t rows_affected = 0;
  bool finalized = false;
  bool closed = false;
  uint64_t reported_spilled_bytes = 0;
  uint64_t reported_spilled_uncompressed_bytes = 0;
  uint32_t reported_spill_runs = 0;

  explicit DmlReturningState(std::vector<LogicalType> types = {},
                             const ExecContext* ctx = nullptr,
                             detail::PipelineTelemetryTable* tel = nullptr,
                             const PhysicalPlanNode* node = nullptr);
  ~DmlReturningState() noexcept;

  DmlReturningState(const DmlReturningState&) = delete;
  DmlReturningState& operator=(const DmlReturningState&) = delete;

  // Appends one affected user-visible row (`user_row.size() ==
  // output_types.size()`), spilling to `SpillStream` when `work_mem` is
  // exceeded (or returning `53200 OUT_OF_MEMORY` when non-spillable global RAM
  // is exhausted).
  [[nodiscard]] Status AppendRow(std::span<const Value> user_row);

  // Flushes any buffered spill staging rows, seals `spill_file`, records
  // telemetry, and marks the producing DML sink finalized.
  [[nodiscard]] Status MarkFinalized(uint64_t total_rows);

  // Reports peak memory & spill deltas idempotently to `telemetry`.
  void ReportTelemetry() noexcept;

  // Releases resident chunks and unlinks any active `.spill` file immediately.
  // Safe and idempotent on error, cancellation, early `LIMIT`, or teardown.
  void Cleanup() noexcept;

 private:
  [[nodiscard]] bool CanSpill() const noexcept;
  [[nodiscard]] Status ReconcileActiveChunkMemory();
  [[nodiscard]] Status SpillResidentToDisk();
  [[nodiscard]] Status FlushStagingChunkToSpill();
};

// Downstream pipeline source draining columnar `DataChunk`s (in-memory or
// spilled FIFO `SpillStream`) emitted by a DML sink into an enclosing
// `PhysicalProjection(returning_exprs)`.
class DmlReturningSource final : public PhysicalSource {
 public:
  explicit DmlReturningSource(std::shared_ptr<DmlReturningState> state);
  ~DmlReturningSource() noexcept override;

  [[nodiscard]] Result<SourceResult> GetData(DataChunk* chunk) override;
  void Close() noexcept override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return output_types_;
  }

 private:
  std::shared_ptr<DmlReturningState> state_;
  std::vector<LogicalType> output_types_;
  size_t chunk_cursor_ = 0;
  std::optional<SpillStream::Reader> spill_reader_;
};

// Pipeline sink validating `NOT NULL` (`23502`) and primary/unique key
// uniqueness (`23505` against both `stmt_write_set_` and MVCC state),
// allocating hidden `_rowid`s when needed, and buffering `WriteIntent::INSERT`
// puts into the active `Transaction`.
//
// When `on_conflict` is present (`DO NOTHING` or `DO UPDATE`), acquires
// canonical `EXCLUSIVE` arbiter row locks (`unique index keys sorted by
// index_id` -> `pk_key`), handles concurrent `READ COMMITTED` / `REPEATABLE
// READ` conflicts via `Get` + `GetLatestCommittedRow` + `CheckPostLockRow`,
// enforces PostgreSQL's `21000` same-statement double-affect guard, and emits
// only inserted/updated rows to `returning_state_` (if requested).
class PhysicalInsert final : public PhysicalSink {
 public:
  PhysicalInsert(std::shared_ptr<const TableCatalogEntry> table,
                 Transaction* txn, Catalog* catalog,
                 std::shared_ptr<DmlReturningState> returning_state = nullptr,
                 std::optional<PhysicalOnConflict> on_conflict = std::nullopt,
                 const ExecContext* exec_ctx = nullptr,
                 std::vector<PhysicalCheckConstraint> check_constraints = {},
                 std::shared_ptr<const PhysicalFkCascadeExprMap>
                     fk_cascade_exprs = nullptr,
                 std::vector<CompiledGeneratedCol> generated_cols = {},
                 std::vector<CompiledInlineIndex> inline_indexes = {});
  ~PhysicalInsert() override;

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] uint64_t rows_inserted() const noexcept {
    return rows_inserted_;
  }
  [[nodiscard]] uint64_t RowsAffected() const noexcept override {
    return rows_inserted_;
  }

  // When owned by `PhysicalPartitionInsert` or `PhysicalPartitionUpdate`, the
  // parent sink calls `returning_state_->MarkFinalized(total_rows)` once across
  // all children rather than each child finalizing early.
  void SetDeferReturningFinalize(bool defer) noexcept {
    defer_returning_finalize_ = defer;
  }

  // Callback invoked when `ON CONFLICT DO UPDATE` modifies a partition key
  // column so the updated row leaves this child partition's bound.
  using CrossPartitionMoveCallback =
      std::function<Status(std::span<const Value> updated_user_row)>;
  void SetCrossPartitionMoveCallback(CrossPartitionMoveCallback cb) noexcept {
    cross_partition_move_cb_ = std::move(cb);
  }

  // Plain insert of an already-evaluated user-width row arriving from a
  // cross-partition `ON CONFLICT DO UPDATE` or `UPDATE` row movement:
  // raises `23505` on destination PK/unique collision (never re-triggering
  // `ON CONFLICT`), re-toasts fresh under this child's `storage_id` and
  // `col_id`s, and records `new_pk_key` in `stmt_touched_pks_` for `21000`.
  [[nodiscard]] Status InsertMovedRowNoConflict(
      std::span<const Value> moved_user_row);

  // Exposes the adaptive `APPEND_ONLY` dual-path write buffer when targeting a
  // `USING pax` table (`nullptr` for heap / `REPLICA` / `TIERED` tables).
  [[nodiscard]] AppendOnlyWriteBuffer* append_only_buffer() noexcept {
    return append_only_buf_.get();
  }

 private:
  [[nodiscard]] Result<bool> KeyExistsForInsertCheck(
      const std::string& logical_key);
  [[nodiscard]] Status ConsumeRowWithOnConflict(
      const std::vector<Value>& excluded_user_row, size_t user_col_count);

  std::shared_ptr<const TableCatalogEntry> table_;
  Transaction* txn_ = nullptr;
  Catalog* catalog_ = nullptr;
  std::shared_ptr<DmlReturningState> returning_state_;
  std::optional<PhysicalOnConflict> on_conflict_;
  std::vector<PhysicalCheckConstraint> check_constraints_;
  std::vector<CompiledGeneratedCol> generated_cols_;
  std::vector<CompiledInlineIndex> inline_indexes_;
  std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs_;
  std::vector<LogicalType> user_schema_types_;
  const ExecContext* exec_ctx_ = nullptr;

  // Lazily populated only when `on_conflict_.has_value()` (zero overhead for
  // plain `INSERT`).
  std::vector<LogicalType> full_schema_types_;
  std::vector<uint32_t> all_col_indices_;
  std::vector<LogicalType> pk_types_;
  std::vector<LogicalType> conflict_schema_types_;
  DataChunk conflict_chunk_;
  bool conflict_chunk_initialized_ = false;
  std::unordered_set<std::string> stmt_touched_pks_;
  std::unordered_set<std::string> stmt_vacated_keys_;

  bool has_incoming_fks_ = false;
  std::unique_ptr<FkEnforcer> fk_enforcer_;
  std::unique_ptr<AppendOnlyWriteBuffer> append_only_buf_;
  bool defer_returning_finalize_ = false;
  CrossPartitionMoveCallback cross_partition_move_cb_;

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
//        non-vacated targets, emits vacated tombstones then updated puts,
//        and unlinks all temporary spill files.
class PhysicalUpdate final : public PhysicalSink {
 public:
  PhysicalUpdate(
      std::shared_ptr<const TableCatalogEntry> table,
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
      std::vector<CompiledInlineIndex> inline_indexes = {},
      std::vector<uint8_t> skip_detoast_columns = {});
  ~PhysicalUpdate() override;

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] uint64_t rows_updated() const noexcept { return rows_updated_; }
  [[nodiscard]] uint64_t RowsAffected() const noexcept override {
    return rows_updated_;
  }

  void SetDeferReturningFinalize(bool defer) noexcept {
    defer_returning_finalize_ = defer;
  }

 private:
  struct UpdatePlanBuffer;

  [[nodiscard]] Status EvaluateAssignments(const DataChunk& chunk,
                                           std::vector<Vector>* out_vecs);
  [[nodiscard]] Status ApplyStreamingUpdateRow(
      std::span<const Value> old_row, std::span<const Value> new_row,
      std::vector<Value>* pk_vals, std::span<const Value> extra_returning_vals,
      std::string_view cached_old_pk_key = {},
      std::span<const PreservedToastCell> preserved_toast = {},
      std::span<const std::string> old_blob_keys_to_delete = {});
  [[nodiscard]] Status EmitOrBufferRow(
      std::span<const Value> old_row, std::span<const Value> new_row,
      std::vector<Value>* old_pk_vals, std::vector<Value>* new_pk_vals,
      std::span<const Value> extra_returning_vals,
      std::string_view cached_old_pk_key = {},
      std::string_view old_raw_row = {},
      std::span<const PreservedToastCell> preserved_toast = {},
      std::span<const std::string> old_blob_keys_to_delete = {},
      uint64_t epq_commit_ts = 0);
  [[nodiscard]] Status FinalizeSlowPath();

  std::shared_ptr<const TableCatalogEntry> table_;
  std::vector<PhysicalUpdateAssignment> assignments_;
  // Persistent stateful executor bound to `assignments_` (MUST be declared
  // AFTER `assignments_` so its `ExpressionState` tree destructs first).
  ExpressionExecutor assignment_exec_;
  bool assignment_exec_ready_ = false;
  // Maps each table column `c in [0 .. total_cols - 1]` to its winning
  // assignment index in `assignments_` (or `-1` if untouched).
  std::vector<int32_t> col_to_assign_idx_;
  // Non-zero for any column modified directly by `SET` or indirectly via a
  // dependent `GENERATED ALWAYS AS (...) STORED` column.
  std::vector<uint8_t> modified_col_mask_;
  // Per-table-column skip-detoast mask matching the target table scan.
  std::vector<uint8_t> skip_detoast_columns_;
  Transaction* txn_ = nullptr;
  std::unique_ptr<PhysicalExpr> where_predicate_;
  const ExecContext* exec_ctx_ = nullptr;
  std::shared_ptr<DmlReturningState> returning_state_;

  // `UPDATE ... FROM` execution state:
  //   - `target_col_slots_` maps each target table column (including hidden
  //     `_rowid` if keyless) to its physical slot inside the joined child
  //     chunk, surviving arbitrary `JoinOrder` swaps. Defaults to `[0..N-1]`
  //     for plain single-table `UPDATE`.
  //   - `extra_returning_col_slots_` holds the physical slots of joined `FROM`
  //     columns appended after target user columns in `RETURNING` output.
  //   - `seen_target_pks_` enforces PostgreSQL's "update each target row at
  //     most once" rule when multiple `FROM` rows match the same target PK
  //     (lazily allocated ONLY when `has_from_clause_ == true`). Governed by
  //     `OperatorMemoryPool` with automatic `SortedSpillFile` overflow on large
  //     multi-table updates.
  bool has_from_clause_ = false;
  std::vector<uint32_t> target_col_slots_;
  std::vector<uint32_t> extra_returning_col_slots_;
  std::vector<LogicalType> extra_returning_types_;
  std::vector<uint32_t> extra_returning_indices_;
  std::unique_ptr<DmlTargetPkSet> seen_target_pks_;

  std::vector<LogicalType> full_schema_types_;
  std::vector<LogicalType> user_schema_types_;
  std::vector<PhysicalCheckConstraint> check_constraints_;
  std::vector<CompiledGeneratedCol> generated_cols_;
  std::vector<CompiledGeneratedCol> affected_generated_cols_;
  std::vector<CompiledInlineIndex> inline_indexes_;
  bool any_affected_non_plain_index_ = false;
  std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs_;
  std::vector<uint32_t> all_col_indices_;
  std::vector<uint32_t> user_col_indices_;
  size_t user_col_count_ = 0;
  bool modifies_pk_ = false;
  bool modifies_unique_index_ = false;
  std::vector<size_t> affected_index_indices_;
  std::unique_ptr<UpdatePlanBuffer> slow_path_buffer_;
  Catalog* catalog_ = nullptr;
  bool modifies_outgoing_fk_ = false;
  bool has_incoming_fks_ = false;
  std::unique_ptr<FkEnforcer> fk_enforcer_;
  bool defer_returning_finalize_ = false;
  uint64_t rows_updated_ = 0;
};

// MVCC delete sink acquiring `EXCLUSIVE` row locks, checking post-lock
// concurrency (`40001` under `REPEATABLE READ`; `READ COMMITTED` EPQ re-check
// + fresh index key computation for single-table `DELETE`, or `40001` on
// concurrent update for multi-table `DELETE ... USING`), and buffering
// `BufferDelete` tombstones for the base table PK and every secondary/unique
// index key.
class PhysicalDelete final : public PhysicalSink {
 public:
  PhysicalDelete(
      std::shared_ptr<const TableCatalogEntry> table, Transaction* txn,
      std::unique_ptr<PhysicalExpr> where_predicate = nullptr,
      const ExecContext* exec_ctx = nullptr,
      std::shared_ptr<DmlReturningState> returning_state = nullptr,
      bool has_from_clause = false, std::vector<uint32_t> target_col_slots = {},
      std::vector<uint32_t> extra_returning_col_slots = {},
      Catalog* catalog = nullptr,
      std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs =
          nullptr,
      std::vector<CompiledInlineIndex> inline_indexes = {});
  ~PhysicalDelete() override;

  [[nodiscard]] Result<SinkResult> Consume(const DataChunk& chunk) override;
  [[nodiscard]] Status Finalize() override;

  [[nodiscard]] uint64_t rows_deleted() const noexcept { return rows_deleted_; }
  [[nodiscard]] uint64_t RowsAffected() const noexcept override {
    return rows_deleted_;
  }

  void SetDeferReturningFinalize(bool defer) noexcept {
    defer_returning_finalize_ = defer;
  }

 private:
  std::shared_ptr<const TableCatalogEntry> table_;
  Transaction* txn_ = nullptr;
  std::unique_ptr<PhysicalExpr> where_predicate_;
  const ExecContext* exec_ctx_ = nullptr;
  std::shared_ptr<DmlReturningState> returning_state_;

  // `DELETE ... USING` execution state mirroring `PhysicalUpdate`:
  //   - `target_col_slots_` locates each target column in joined child chunks.
  //   - `extra_returning_col_slots_` locates joined `USING` columns appended
  //     after target user columns for `RETURNING`.
  //   - `seen_target_pks_` deduplicates repeated target PK matches across
  //     multiple joined `USING` rows (lazily allocated ONLY when
  //     `has_from_clause_ == true`, with automatic `SortedSpillFile` spill).
  bool has_from_clause_ = false;
  std::vector<uint32_t> target_col_slots_;
  std::vector<uint32_t> extra_returning_col_slots_;
  std::unique_ptr<DmlTargetPkSet> seen_target_pks_;

  std::vector<LogicalType> full_schema_types_;
  std::vector<LogicalType> user_schema_types_;
  std::vector<uint32_t> all_col_indices_;
  std::vector<CompiledInlineIndex> inline_indexes_;
  size_t user_col_count_ = 0;
  Catalog* catalog_ = nullptr;
  std::shared_ptr<const PhysicalFkCascadeExprMap> fk_cascade_exprs_;
  bool has_incoming_fks_ = false;
  std::unique_ptr<FkEnforcer> fk_enforcer_;
  bool defer_returning_finalize_ = false;
  uint64_t rows_deleted_ = 0;
};

}  // namespace rocksql
