#pragma once

// =============================================================================
// execution/operators/gapfill.hpp — O(1)-RAM Streaming PhysicalGapfillOperator
// =============================================================================
//
// Executes `PhysicalGapfillNode` (`time_bucket_gapfill` + `locf` /
// `interpolate`) as a serial streaming `PhysicalOperator`:
//   - Expects upstream rows ordered by `(group_key_col_indices, bucket_col ASC)`
//     (enforced by `PhysicalOptimizer`).
//   - Lazily synthesizes missing buckets in `kStandardVectorSize`-row chunks
//     via `OperatorResult::HAVE_MORE_OUTPUT` without ever materializing
//     synthetic gap rows in memory.
//   - Uses a zero-buffer fast path when no `INTERPOLATE` columns are present,
//     and an `OperatorMemoryPool`-tracked observed-row lookahead deque (holding
//     strictly observed input rows awaiting right-side non-NULL anchors) when
//     one or more `INTERPOLATE` columns are present.
//   - Enforces `rocksql.max_gapfill_buckets` (`54000`) and cooperative query
//     cancellation (`exec_ctx->CheckCancelled()`) on every emitted chunk.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/time_bucket_math.hpp"
#include "common/types/timezone.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operator_base.hpp"
#include "plan/physical_expr.hpp"
#include "plan/physical_plan.hpp"
#include "runtime/memory_pool.hpp"

namespace rocksql {

class PhysicalGapfillOperator final : public PhysicalOperator {
 public:
  PhysicalGapfillOperator(uint32_t bucket_col_idx,
                          std::vector<uint32_t> group_key_col_indices,
                          std::unique_ptr<PhysicalExpr> width_expr,
                          std::unique_ptr<PhysicalExpr> start_expr,
                          std::unique_ptr<PhysicalExpr> finish_expr,
                          std::unique_ptr<PhysicalExpr> origin_expr,
                          std::unique_ptr<PhysicalExpr> offset_expr,
                          std::unique_ptr<PhysicalExpr> timezone_expr,
                          bool start_exclusive, bool finish_inclusive,
                          std::vector<PhysicalGapfillFillSpec> fill_specs,
                          std::vector<LogicalType> child_types,
                          std::vector<LogicalType> out_types,
                          const ExecContext* exec_ctx);

  ~PhysicalGapfillOperator() override;

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return out_types_;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& input,
                                               DataChunk* output) override;

  [[nodiscard]] Result<OperatorResult> Drain(DataChunk* output) override;

  void Close() noexcept override;

  // Stateful globally-ordered streaming operator: runs strictly serially and
  // expands sparse inputs into synthetic bucket streams.
  [[nodiscard]] bool IsNonExpanding() const noexcept override { return false; }
  [[nodiscard]] bool SupportsParallel() const noexcept override {
    return false;
  }

 private:
  struct ObservedRow {
    int64_t bucket_idx = 0;
    int64_t bucket_val = 0;
    std::vector<Value> passthrough_vals;
    std::vector<Value> fill_input_vals;
    size_t est_bytes = 0;
  };

  struct InterpAnchorState {
    bool has_prev = false;
    int64_t prev_t = 0;
    double prev_v = 0.0;

    bool has_next = false;
    int64_t next_t = 0;
    double next_v = 0.0;
  };

  // Evaluates constant/parameter grid parameters once and validates bounds &
  // `rocksql.max_gapfill_buckets`.
  [[nodiscard]] Status EnsureInitialized();

  // Grid helpers abstracting integer vs temporal domains.
  [[nodiscard]] Result<time_bucket_math::BucketPosition> LocateGridBucket(
      int64_t raw_val) const;
  [[nodiscard]] Result<int64_t> GridBucketStart(int64_t bucket_idx) const;

  // Resets per-group LOCF / interpolation anchor state when opening a group.
  void ResetGroupState();
  void ClearPendingObserved() noexcept;
  void RefreshInterpNextAnchor(size_t fill_idx) noexcept;

  // Returns true iff interpolation lookahead has resolved enough anchors to
  // emit `next_bucket_idx_` safely.
  [[nodiscard]] bool CanEmitInterpolated(bool group_closed) const noexcept;

  // Emits one synthetic missing bucket row (both fast & interpolation paths).
  [[nodiscard]] Status EmitSyntheticBucketRow(DataChunk* output,
                                              size_t out_row_idx,
                                              int64_t bucket_val) const;

  // Emits one observed row in the zero-buffer fast path.
  [[nodiscard]] Status EmitObservedFastPathRow(const DataChunk& input,
                                               size_t in_row, DataChunk* output,
                                               size_t out_row_idx);

  // Emits one observed row popped from `pending_observed_` in the
  // interpolation path.
  [[nodiscard]] Status EmitObservedInterpolatedRow(const ObservedRow& row,
                                                   DataChunk* output,
                                                   size_t out_row_idx);

  // Flushes ready buckets in the interpolation path up to `kStandardVectorSize`.
  [[nodiscard]] Result<size_t> EmitReadyInterpolatedChunk(DataChunk* output,
                                                          size_t out_rows,
                                                          bool group_closed);

  // Immutable configuration & owned expressions (declared BEFORE executors).
  uint32_t bucket_col_idx_ = 0;
  std::vector<uint32_t> group_key_col_indices_;
  std::vector<int32_t> col_to_group_key_pos_;  // -1 if not a group key
  std::unique_ptr<PhysicalExpr> width_expr_;
  std::unique_ptr<PhysicalExpr> start_expr_;
  std::unique_ptr<PhysicalExpr> finish_expr_;
  std::unique_ptr<PhysicalExpr> origin_expr_;
  std::unique_ptr<PhysicalExpr> offset_expr_;
  std::unique_ptr<PhysicalExpr> timezone_expr_;
  bool start_exclusive_ = false;
  bool finish_inclusive_ = false;
  std::vector<PhysicalGapfillFillSpec> fill_specs_;
  std::vector<LogicalType> child_types_;
  std::vector<LogicalType> out_types_;
  const ExecContext* exec_ctx_ = nullptr;
  OperatorMemoryPool mem_pool_;
  bool has_interpolate_ = false;

  // Persistent expression executors for `fill_specs_[f].input_expr`.
  std::vector<ExpressionExecutor> fill_executors_;
  std::vector<Vector> eval_fill_vecs_;
  bool eval_fill_vecs_ready_ = false;

  // Resolved runtime grid state (initialized once in `EnsureInitialized`).
  bool initialized_ = false;
  bool grid_empty_ = false;
  bool is_int_domain_ = false;
  bool is_tz_domain_ = false;
  int64_t int_stride_ = 0;
  int64_t int_offset_ = 0;
  std::shared_ptr<const TimeZoneSpec> tz_holder_;
  time_bucket_math::BucketGridSpec grid_{};
  int64_t start_bucket_idx_ = 0;
  int64_t end_bucket_idx_ = 0;

  // Streaming cursor & active-group state across `HAVE_MORE_OUTPUT` resumes.
  size_t in_cursor_ = 0;
  bool saw_any_input_ = false;
  bool has_active_group_ = false;
  bool flushing_closing_group_ = false;
  std::vector<Value> cur_group_keys_;
  int64_t next_bucket_idx_ = 0;
  std::vector<Value> locf_vals_;
  std::vector<InterpAnchorState> interp_states_;
  std::deque<ObservedRow> pending_observed_;
  size_t pending_tracked_bytes_ = 0;
};

}  // namespace rocksql
