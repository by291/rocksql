// =============================================================================
// execution/operators/nested_loop_join.cpp — Vectorized Nested-Loop Join
// =============================================================================
//
// Implements `PhysicalNestedLoopJoin` (`CROSS`, `INNER`, `LEFT`, `RIGHT`,
// `FULL`, `SEMI`, `ANTI`) for unconditional Cartesian products and non-equi
// predicates with compact `TupleDataCollection` right-side materialization:
//
//   1. `NestedLoopBuildSink` (`children[1]` right side):
//      Materializes all right-side tuples into compact block-allocated
//      `TupleDataCollection` tracked by `OperatorMemoryPool` (preserving exact row
//      cardinality even on 0-column pruned schemas via `RowLayout({})`),
//      allocating tracked `right_matched` flags when `right_outer == true`.
//
//   2. `NestedLoopProbeOp` (inline streaming probe for `CROSS` / `INNER` /
//      `LEFT` / `SEMI` / `ANTI`) and `NestedLoopProbeSink` (`RIGHT` / `FULL`):
//      Pairs incoming `left_input` batches (`<= 1024` rows) against compact
//      `right_tuples` in bounded `kStandardVectorSize` candidate rounds using
//      `OperatorResult::HAVE_MORE_OUTPUT`, writing right columns straight into
//      `output` / `cand_chunk_` via `WriteCompactRowToChunkAt` (zero `Value`
//      boxing).
//
//   3. `NestedLoopUnmatchedSource` (when `right_outer == true`, i.e., `RIGHT`
//      or `FULL`):
//      Drains probe-phase batches followed by every unmatched right-side row
//      NULL-padded on left columns, releasing memory and reporting telemetry
//      deterministically in `Close()` / exhaustion / `~NestedLoopJoinState()`.
// =============================================================================

#include "execution/operators/join_operators.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/spill_telemetry.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = 1024;

[[nodiscard]] bool CanSpillNljContext(const ExecContext* ctx) noexcept {
  if (ctx == nullptr) {
    return false;
  }
  const SpillEngine* engine = SpillEngineForExec(ctx);
  if (engine != nullptr && !engine->spill_dir().empty()) {
    return true;
  }
  return !ctx->config.effective_spill_dir().empty();
}

}  // namespace

// =============================================================================
// NestedLoopJoinState
// =============================================================================

// `NestedLoopBuildSink` materializes the right side in RAM without spilling, so
// `tracker` accounts into `NON_SPILLABLE` (`is_spillable = false`).
// `probe_spill_tracker` accounts `RIGHT`/`FULL` probe output materialization
// lazily so `INNER`/`LEFT`/`SEMI`/`ANTI` joins pay zero spill-group overhead.
NestedLoopJoinState::NestedLoopJoinState(const ExecContext* ctx,
                                         detail::PipelineTelemetryTable* tel,
                                         const PhysicalPlanNode* node)
    : tracker(MakeOperatorPool(ctx, /*work_mem_bytes=*/0,
                               /*is_spillable=*/false)),
      probe_spill_tracker(MakeOperatorPool(
          ctx, CanSpillNljContext(ctx) ? ctx->config.work_mem_bytes : 0u,
          CanSpillNljContext(ctx) && ctx->config.work_mem_bytes > 0u)),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      spill_dir((ctx != nullptr)
                    ? std::string(ctx->config.effective_spill_dir())
                    : std::string{}) {}

NestedLoopJoinState::~NestedLoopJoinState() noexcept {
  Cleanup();
}

void NestedLoopJoinState::ReportTelemetry() noexcept {
  if (telemetry == nullptr || plan_node == nullptr) {
    return;
  }

  const uint64_t peak = tracker.PeakBytes() + probe_spill_tracker.PeakBytes();
  const uint64_t total_spilled = probe_spill_tracker.SpilledBytesDisk();
  const uint32_t total_runs = probe_spill_tracker.SpillCount();
  const uint64_t total_uncompressed = probe_spill_tracker.SpilledBytesRaw();

  const uint64_t spilled_delta = (total_spilled >= reported_spilled_bytes)
                                     ? (total_spilled - reported_spilled_bytes)
                                     : 0;
  const uint32_t runs_delta = (total_runs >= reported_spill_runs)
                                  ? (total_runs - reported_spill_runs)
                                  : 0;
  const uint64_t uncompressed_delta =
      (total_uncompressed >= reported_spilled_uncompressed_bytes)
          ? (total_uncompressed - reported_spilled_uncompressed_bytes)
          : 0;

  if (peak > 0 || spilled_delta > 0 || runs_delta > 0 ||
      uncompressed_delta > 0) {
    telemetry->RecordMemoryStats(plan_node, peak, spilled_delta, runs_delta,
                                 uncompressed_delta);
  }

  reported_spilled_bytes = total_spilled;
  reported_spill_runs = total_runs;
  reported_spilled_uncompressed_bytes = total_uncompressed;
}

bool NestedLoopJoinState::CanSpillProbeOutput() const noexcept {
  return CanSpillNljContext(exec_ctx) &&
         probe_spill_tracker.WorkMemBytes() > 0u;
}

Status NestedLoopJoinState::SpillProbeOutputToDisk() {
  if (probe_spilled) {
    return Status::Ok();
  }

  SpillEngine* engine = SpillEngineForExec(exec_ctx);
  std::string dir = (engine != nullptr && !engine->spill_dir().empty())
                        ? engine->spill_dir()
                        : spill_dir;
  if (dir.empty() && exec_ctx != nullptr) {
    dir = exec_ctx->config.effective_spill_dir();
  }
  if (dir.empty()) {
    return Status::Error(
        SqlState::OUT_OF_MEMORY,
        "NestedLoopJoin probe output exceeded memory limit without spill dir");
  }

  probe_spill_file.Configure(std::move(dir), "nlj_probe",
                             SpillCompressionForExec(exec_ctx), engine,
                             &probe_spill_tracker);

  if (probe_output_tuples != nullptr) {
    const uint64_t n = probe_output_tuples->RowCount();
    for (uint64_t r = 0; r < n; ++r) {
      if ((r % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }
      if (Status st = probe_output_layout.SerializeRow(
              probe_output_tuples->RowPtr(r), &probe_ser_buf);
          !st.ok()) {
        return st;
      }
      if (Status st = probe_spill_file.AppendRecord(probe_ser_buf); !st.ok()) {
        return st;
      }
    }
    probe_output_tuples->Reset();
  }

  probe_spilled = true;
  return Status::Ok();
}

Status NestedLoopJoinState::AppendProbeOutputChunk(const DataChunk& chunk) {
  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return Status::Ok();
  }

  if (!probe_output_layout_init) {
    probe_output_layout = RowLayout(output_types);
    probe_output_tuples = std::make_unique<TupleDataCollection>(
        probe_output_layout, &probe_spill_tracker);
    probe_output_layout_init = true;
  }

  const bool can_spill = CanSpillProbeOutput();
  for (size_t r = 0; r < row_count; ++r) {
    if (probe_spilled) {
      if (Status st =
              probe_output_layout.SerializeChunkRow(chunk, r, &probe_ser_buf);
          !st.ok()) {
        return st;
      }
      if (Status st = probe_spill_file.AppendRecord(probe_ser_buf); !st.ok()) {
        return st;
      }
      ++probe_output_row_count;
      continue;
    }

    Status append_st = probe_output_tuples->TryAppendRow(chunk, r);
    if (!append_st.ok()) {
      if (can_spill && append_st.sql_state() == SqlState::OUT_OF_MEMORY) {
        if (Status spill_st = SpillProbeOutputToDisk(); !spill_st.ok()) {
          return spill_st;
        }
        if (Status st =
                probe_output_layout.SerializeChunkRow(chunk, r, &probe_ser_buf);
            !st.ok()) {
          return st;
        }
        if (Status st = probe_spill_file.AppendRecord(probe_ser_buf);
            !st.ok()) {
          return st;
        }
        ++probe_output_row_count;
        continue;
      }
      return append_st;
    }

    ++probe_output_row_count;
    if (can_spill && probe_spill_tracker.ShouldSpill()) {
      if (Status spill_st = SpillProbeOutputToDisk(); !spill_st.ok()) {
        return spill_st;
      }
    }
  }

  return Status::Ok();
}

void NestedLoopJoinState::Cleanup() noexcept {
  if (right_tuples != nullptr) {
    right_tuples->Reset();
  }

  std::vector<uint8_t>().swap(right_matched);
  if (tracked_matched_bytes > 0) {
    tracker.Release(tracked_matched_bytes);
    tracked_matched_bytes = 0;
  }

  if (probe_output_tuples != nullptr) {
    probe_output_tuples->Reset();
  }
  probe_spill_file.Reset();
  std::string().swap(probe_ser_buf);
  ReportTelemetry();
  closed = true;
}

// =============================================================================
// NestedLoopBuildSink
// =============================================================================

NestedLoopBuildSink::NestedLoopBuildSink(
    std::shared_ptr<NestedLoopJoinState> state, const ExecContext* exec_ctx)
    : state_(std::move(state)), exec_ctx_(exec_ctx) {
  if (state_ == nullptr) {
    return;
  }

  if (state_->exec_ctx == nullptr && exec_ctx_ != nullptr) {
    state_->exec_ctx = exec_ctx_;
  }

  state_->right_layout = RowLayout(state_->right_types);
  state_->right_tuples = std::make_unique<TupleDataCollection>(
      state_->right_layout, &state_->tracker);
}

Result<SinkResult> NestedLoopBuildSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "NestedLoopBuildSink::Consume called with null state");
  }

  if (chunk.column_count() != state_->right_types.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopBuildSink::Consume: chunk column count mismatch");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  if (Status st = state_->right_tuples->TryAppendChunk(chunk); !st.ok()) {
    state_->Cleanup();
    return st;
  }

  if (state_->right_outer) {
    const size_t need_rows =
        static_cast<size_t>(state_->right_tuples->RowCount());
    if (need_rows > state_->right_matched.capacity()) {
      const size_t target_cap =
          std::max(need_rows, state_->right_matched.capacity() == 0
                                  ? size_t{64}
                                  : state_->right_matched.capacity() * 2u);
      const uint64_t want = static_cast<uint64_t>(target_cap);
      if (want > state_->tracked_matched_bytes) {
        const uint64_t delta = want - state_->tracked_matched_bytes;
        if (!state_->tracker.TryReserveNonSpillable(delta)) {
          state_->Cleanup();
          return Status::Errorf(
              SqlState::OUT_OF_MEMORY,
              "NestedLoopJoin build match bitmap exceeded memory cap ({} "
              "bytes)",
              delta);
        }
        state_->tracked_matched_bytes = want;
      }
      state_->right_matched.reserve(target_cap);
      const uint64_t actual =
          static_cast<uint64_t>(state_->right_matched.capacity());
      if (actual > state_->tracked_matched_bytes) {
        state_->tracker.Reserve(actual - state_->tracked_matched_bytes);
        state_->tracked_matched_bytes = actual;
      }
    }
    state_->right_matched.resize(need_rows, 0);
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status NestedLoopBuildSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopBuildSink::Finalize called with null state");
  }

  state_->ReportTelemetry();
  state_->build_finalized = true;
  return Status::Ok();
}

// =============================================================================
// NestedLoopProbeOp
// =============================================================================

NestedLoopProbeOp::NestedLoopProbeOp(
    std::shared_ptr<NestedLoopJoinState> state,
    std::unique_ptr<PhysicalExpr> condition, const ExecContext* exec_ctx,
    std::unique_ptr<PhysicalExpr> mark_test_expr, bool mark_null_aware)
    : state_(std::move(state)),
      condition_(std::move(condition)),
      mark_test_expr_(std::move(mark_test_expr)),
      mark_null_aware_(mark_null_aware),
      exec_ctx_(exec_ctx),
      cond_exec_(exec_ctx),
      mark_exec_(exec_ctx) {
  if (condition_ != nullptr) {
    cond_exec_.AddExpression(*condition_);
  }
  if (mark_test_expr_ != nullptr) {
    mark_exec_.AddExpression(*mark_test_expr_);
  }

  if (state_ != nullptr &&
      (condition_ != nullptr || mark_test_expr_ != nullptr)) {
    if (state_->join_type == JoinType::SEMI ||
        state_->join_type == JoinType::ANTI ||
        state_->join_type == JoinType::MARK) {
      std::vector<LogicalType> cand_types;
      cand_types.reserve(state_->left_types.size() +
                         state_->right_types.size());
      cand_types.insert(cand_types.end(), state_->left_types.begin(),
                        state_->left_types.end());
      cand_types.insert(cand_types.end(), state_->right_types.begin(),
                        state_->right_types.end());
      cand_chunk_.Initialize(cand_types, kStandardVectorSize);
    } else {
      cand_chunk_.Initialize(state_->output_types, kStandardVectorSize);
    }
  }
}

void NestedLoopProbeOp::ResetInputCursor() noexcept {
  has_active_input_ = false;
  left_cursor_ = 0;
  right_cursor_ = 0;
  left_matched_.clear();
}

void NestedLoopProbeOp::Close() noexcept {
  ResetInputCursor();
  // Only release shared state directly when `!right_outer`; for `RIGHT`/`FULL`
  // joins `NestedLoopProbeOp` runs inside `NestedLoopProbeSink`, and
  // `NestedLoopUnmatchedSource` still needs `right_tuples` afterward.
  if (state_ != nullptr && !state_->right_outer) {
    state_->Cleanup();
  }
}

Result<OperatorResult> NestedLoopProbeOp::ExecuteSemiAnti(
    const DataChunk& input, DataChunk* output) {
  const size_t input_count = input.size();
  const bool is_semi = (state_->join_type == JoinType::SEMI);
  const uint64_t right_count =
      (state_->right_tuples != nullptr) ? state_->right_tuples->RowCount() : 0;

  // Empty build side: SEMI emits 0 rows; ANTI emits every left row once.
  if (right_count == 0) {
    if (is_semi) {
      output->SetCardinality(0);
    } else {
      for (size_t r = 0; r < input_count; ++r) {
        CopyChunkRowToChunk(input, r, output, r, 0);
      }
      output->SetCardinality(input_count);
    }
    ResetInputCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  // Unconditional non-empty build side: every left row matches at least once.
  if (condition_ == nullptr) {
    if (is_semi) {
      for (size_t r = 0; r < input_count; ++r) {
        CopyChunkRowToChunk(input, r, output, r, 0);
      }
      output->SetCardinality(input_count);
    } else {
      output->SetCardinality(0);
    }
    ResetInputCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  const size_t left_cols = state_->left_types.size();
  const size_t right_cols = state_->right_types.size();
  std::vector<uint8_t> matched(input_count, 0);
  size_t l_cursor = 0;
  uint64_t r_cursor = 0;

  while (l_cursor < input_count) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        ResetInputCursor();
        return st;
      }
    }

    cand_left_rows_.clear();
    cand_right_indices_.clear();

    while (l_cursor < input_count &&
           cand_left_rows_.size() < kStandardVectorSize) {
      if (matched[l_cursor] != 0) {
        ++l_cursor;
        r_cursor = 0;
        continue;
      }

      const uint64_t avail = right_count - r_cursor;
      const size_t take = static_cast<size_t>(std::min<uint64_t>(
          avail, kStandardVectorSize - cand_left_rows_.size()));
      for (size_t i = 0; i < take; ++i) {
        cand_left_rows_.push_back(l_cursor);
        cand_right_indices_.push_back(r_cursor + i);
      }
      r_cursor += take;

      if (r_cursor == right_count) {
        ++l_cursor;
        r_cursor = 0;
      }
    }

    if (cand_left_rows_.empty()) {
      break;
    }

    cand_chunk_.Reset();
    const size_t cand_count = cand_left_rows_.size();
    for (size_t i = 0; i < cand_count; ++i) {
      CopyChunkRowToChunk(input, cand_left_rows_[i], &cand_chunk_, i, 0);
      if (right_cols > 0) {
        state_->right_layout.WriteCompactRowToChunkAt(
            state_->right_tuples->RowPtr(cand_right_indices_[i]), 0, right_cols,
            &cand_chunk_, i, left_cols);
      }
    }
    cand_chunk_.SetCardinality(cand_count);

    auto sel_res = cond_exec_.Select(cand_chunk_, &cond_sel_);
    if (!sel_res.ok()) {
      ResetInputCursor();
      return sel_res.status();
    }

    const size_t matched_count = sel_res.value();
    for (size_t i = 0; i < matched_count; ++i) {
      matched[cand_left_rows_[cond_sel_.indices[i]]] = 1;
    }
  }

  size_t out_row = 0;
  for (size_t r = 0; r < input_count; ++r) {
    const bool is_match = (matched[r] != 0);
    const bool emit = is_semi ? is_match : !is_match;
    if (emit) {
      CopyChunkRowToChunk(input, r, output, out_row, 0);
      ++out_row;
    }
  }

  output->SetCardinality(out_row);
  ResetInputCursor();
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> NestedLoopProbeOp::ExecuteMark(const DataChunk& input,
                                                      DataChunk* output) {
  const size_t input_count = input.size();
  const size_t left_cols = state_->left_types.size();
  const size_t right_cols = state_->right_types.size();
  const uint64_t right_count =
      (state_->right_tuples != nullptr) ? state_->right_tuples->RowCount() : 0;
  Vector& mark_out = output->data(left_cols);

  // Empty build side: SQL 2VL/3VL `EXISTS` / `IN` / `ANY` is ALWAYS `FALSE`
  // (even if the outer test expression is NULL).
  if (right_count == 0) {
    for (size_t r = 0; r < input_count; ++r) {
      CopyChunkRowToChunk(input, r, output, r, 0);
      mark_out.SetBool(r, false);
    }
    output->SetCardinality(input_count);
    ResetInputCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  // Unconditional 2VL `EXISTS` against non-empty right: always `TRUE`.
  if (condition_ == nullptr &&
      (!mark_null_aware_ || mark_test_expr_ == nullptr)) {
    for (size_t r = 0; r < input_count; ++r) {
      CopyChunkRowToChunk(input, r, output, r, 0);
      mark_out.SetBool(r, true);
    }
    output->SetCardinality(input_count);
    ResetInputCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  // `mark_state[r]`: 0 = FALSE, 1 = NULL, 2 = TRUE.
  std::vector<uint8_t> mark_state(input_count, 0);
  size_t l_cur = 0;
  uint64_t r_cur = 0;

  while (l_cur < input_count) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        ResetInputCursor();
        return st;
      }
    }

    cand_left_rows_.clear();
    cand_right_indices_.clear();
    while (l_cur < input_count &&
           cand_left_rows_.size() < kStandardVectorSize) {
      if (mark_state[l_cur] == 2) {
        ++l_cur;
        r_cur = 0;
        continue;
      }
      const uint64_t avail = right_count - r_cur;
      const size_t take = static_cast<size_t>(std::min<uint64_t>(
          avail, kStandardVectorSize - cand_left_rows_.size()));
      for (size_t i = 0; i < take; ++i) {
        cand_left_rows_.push_back(l_cur);
        cand_right_indices_.push_back(r_cur + i);
      }
      r_cur += take;
      if (r_cur == right_count) {
        ++l_cur;
        r_cur = 0;
      }
    }

    const size_t cand_count = cand_left_rows_.size();
    if (cand_count == 0) {
      break;
    }

    cand_chunk_.Reset();
    for (size_t i = 0; i < cand_count; ++i) {
      CopyChunkRowToChunk(input, cand_left_rows_[i], &cand_chunk_, i, 0);
      if (right_cols > 0) {
        state_->right_layout.WriteCompactRowToChunkAt(
            state_->right_tuples->RowPtr(cand_right_indices_[i]), 0, right_cols,
            &cand_chunk_, i, left_cols);
      }
    }
    cand_chunk_.SetCardinality(cand_count);

    size_t surviving = cand_count;
    if (condition_ != nullptr) {
      auto sel_res = cond_exec_.Select(cand_chunk_, &cond_sel_);
      if (!sel_res.ok()) {
        ResetInputCursor();
        return sel_res.status();
      }
      surviving = sel_res.value();
    } else {
      cond_sel_.indices.clear();
      cond_sel_.reserve(cand_count);
      for (size_t i = 0; i < cand_count; ++i) {
        cond_sel_.indices.push_back(static_cast<uint32_t>(i));
      }
    }

    if (surviving == 0) {
      continue;
    }

    if (!mark_null_aware_ || mark_test_expr_ == nullptr) {
      for (size_t i = 0; i < surviving; ++i) {
        mark_state[cand_left_rows_[cond_sel_.indices[i]]] = 2;
      }
    } else {
      DataChunk test_chunk;
      test_chunk.Reference(cand_chunk_);
      if (surviving < cand_count) {
        test_chunk.Slice(cond_sel_, surviving);
      }

      if (Status st = mark_exec_.EvaluateExpression(0, test_chunk, &mark_vec_);
          !st.ok()) {
        mark_vec_.ReleaseSharedRef();
        ResetInputCursor();
        return st;
      }

      for (size_t i = 0; i < surviving; ++i) {
        const size_t l_row = cand_left_rows_[cond_sel_.indices[i]];
        if (mark_vec_.type().id == TypeId::SQL_NULL || mark_vec_.IsNull(i)) {
          if (mark_state[l_row] == 0) {
            mark_state[l_row] = 1;
          }
        } else if (mark_vec_.GetBool(i)) {
          mark_state[l_row] = 2;
        }
      }
      // Drop any shallow COLUMN_REF / CAST buffer alias before the next
      // candidate batch resets `cand_chunk_`.
      mark_vec_.ReleaseSharedRef();
    }
  }

  for (size_t r = 0; r < input_count; ++r) {
    CopyChunkRowToChunk(input, r, output, r, 0);
    if (mark_state[r] == 2) {
      mark_out.SetBool(r, true);
    } else if (mark_state[r] == 1) {
      mark_out.SetNull(r);
    } else {
      mark_out.SetBool(r, false);
    }
  }

  output->SetCardinality(input_count);
  ResetInputCursor();
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> NestedLoopProbeOp::ExecuteSingle(const DataChunk& input,
                                                        DataChunk* output) {
  const size_t input_count = input.size();
  const size_t left_cols = state_->left_types.size();
  const size_t right_cols = state_->right_types.size();
  const uint64_t right_count =
      (state_->right_tuples != nullptr) ? state_->right_tuples->RowCount() : 0;

  // Empty build side: emit every left row NULL-padded on right columns.
  if (right_count == 0) {
    for (size_t r = 0; r < input_count; ++r) {
      CopyChunkRowToChunk(input, r, output, r, 0);
      if (right_cols > 0) {
        NullPadChunkCols(output, r, left_cols, right_cols);
      }
    }
    output->SetCardinality(input_count);
    ResetInputCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  // Unconditional scalar subquery (`condition_ == nullptr`): `right_count > 1`
  // immediately violates cardinality since `input_count > 0`.
  if (condition_ == nullptr) {
    if (right_count > 1) {
      ResetInputCursor();
      return Status::Error(
          SqlState::CARDINALITY_VIOLATION,
          "more than one row returned by a subquery used as an expression");
    }
    for (size_t r = 0; r < input_count; ++r) {
      CopyChunkRowToChunk(input, r, output, r, 0);
      if (right_cols > 0) {
        state_->right_layout.WriteCompactRowToChunkAt(
            state_->right_tuples->RowPtr(0), 0, right_cols, output, r,
            left_cols);
      }
    }
    output->SetCardinality(input_count);
    ResetInputCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  constexpr uint64_t kNoMatch = std::numeric_limits<uint64_t>::max();
  std::vector<uint64_t> matched_right(input_count, kNoMatch);
  std::vector<uint8_t> match_count(input_count, 0);
  size_t l_cur = 0;
  uint64_t r_cur = 0;

  while (l_cur < input_count) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        ResetInputCursor();
        return st;
      }
    }

    cand_left_rows_.clear();
    cand_right_indices_.clear();
    while (l_cur < input_count &&
           cand_left_rows_.size() < kStandardVectorSize) {
      const uint64_t avail = right_count - r_cur;
      const size_t take = static_cast<size_t>(std::min<uint64_t>(
          avail, kStandardVectorSize - cand_left_rows_.size()));
      for (size_t i = 0; i < take; ++i) {
        cand_left_rows_.push_back(l_cur);
        cand_right_indices_.push_back(r_cur + i);
      }
      r_cur += take;
      if (r_cur == right_count) {
        ++l_cur;
        r_cur = 0;
      }
    }

    const size_t cand_count = cand_left_rows_.size();
    if (cand_count == 0) {
      break;
    }

    cand_chunk_.Reset();
    for (size_t i = 0; i < cand_count; ++i) {
      CopyChunkRowToChunk(input, cand_left_rows_[i], &cand_chunk_, i, 0);
      if (right_cols > 0) {
        state_->right_layout.WriteCompactRowToChunkAt(
            state_->right_tuples->RowPtr(cand_right_indices_[i]), 0, right_cols,
            &cand_chunk_, i, left_cols);
      }
    }
    cand_chunk_.SetCardinality(cand_count);

    auto sel_res = cond_exec_.Select(cand_chunk_, &cond_sel_);
    if (!sel_res.ok()) {
      ResetInputCursor();
      return sel_res.status();
    }

    const size_t surviving = sel_res.value();
    for (size_t i = 0; i < surviving; ++i) {
      const size_t cand_idx = cond_sel_.indices[i];
      const size_t l_row = cand_left_rows_[cand_idx];
      if (++match_count[l_row] > 1) {
        ResetInputCursor();
        return Status::Error(
            SqlState::CARDINALITY_VIOLATION,
            "more than one row returned by a subquery used as an expression");
      }
      matched_right[l_row] = cand_right_indices_[cand_idx];
    }
  }

  for (size_t r = 0; r < input_count; ++r) {
    CopyChunkRowToChunk(input, r, output, r, 0);
    if (right_cols > 0) {
      if (matched_right[r] != kNoMatch) {
        state_->right_layout.WriteCompactRowToChunkAt(
            state_->right_tuples->RowPtr(matched_right[r]), 0, right_cols,
            output, r, left_cols);
      } else {
        NullPadChunkCols(output, r, left_cols, right_cols);
      }
    }
  }

  output->SetCardinality(input_count);
  ResetInputCursor();
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> NestedLoopProbeOp::Execute(const DataChunk& input,
                                                  DataChunk* output) {
  if (output == nullptr || state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopProbeOp::Execute called with null output or state");
  }

  if (!state_->build_finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopProbeOp::Execute called before build phase finalized");
  }

  if (input.column_count() != state_->left_types.size() ||
      output->column_count() != state_->output_types.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopProbeOp::Execute: input/output column count mismatch");
  }

  output->Reset();

  const size_t input_count = input.size();
  if (input_count == 0) {
    ResetInputCursor();
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (state_->join_type == JoinType::SEMI ||
      state_->join_type == JoinType::ANTI) {
    return ExecuteSemiAnti(input, output);
  }
  if (state_->join_type == JoinType::MARK) {
    return ExecuteMark(input, output);
  }
  if (state_->join_type == JoinType::SINGLE) {
    return ExecuteSingle(input, output);
  }

  const size_t left_cols = state_->left_types.size();
  const size_t right_cols = state_->right_types.size();
  const uint64_t right_count =
      (state_->right_tuples != nullptr) ? state_->right_tuples->RowCount() : 0;

  // Fast path when the materialized right side is completely empty:
  //   - `CROSS` / `INNER` / `RIGHT` emit 0 rows for every left batch.
  //   - `LEFT` / `FULL` emit every left row once padded with NULL right cols.
  if (right_count == 0) {
    if (!state_->left_outer) {
      ResetInputCursor();
      output->SetCardinality(0);
      return OperatorResult::NEED_MORE_INPUT;
    }

    for (size_t r = 0; r < input_count; ++r) {
      CopyChunkRowToChunk(input, r, output, r, 0);
      if (right_cols > 0) {
        NullPadChunkCols(output, r, left_cols, right_cols);
      }
    }
    output->SetCardinality(input_count);
    ResetInputCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (!has_active_input_) {
    left_cursor_ = 0;
    right_cursor_ = 0;
    left_matched_.assign(input_count, 0);
    has_active_input_ = true;
  }

  size_t out_row = 0;
  while (left_cursor_ < input_count) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        ResetInputCursor();
        return st;
      }
    }

    cand_left_rows_.clear();
    cand_right_indices_.clear();
    finished_left_rows_.clear();

    while (left_cursor_ < input_count &&
           cand_left_rows_.size() < kStandardVectorSize) {
      const uint64_t avail = right_count - right_cursor_;
      const size_t take = static_cast<size_t>(std::min<uint64_t>(
          avail, kStandardVectorSize - cand_left_rows_.size()));
      for (size_t i = 0; i < take; ++i) {
        cand_left_rows_.push_back(left_cursor_);
        cand_right_indices_.push_back(right_cursor_ + i);
      }
      right_cursor_ += take;

      if (right_cursor_ == right_count) {
        if (state_->left_outer) {
          finished_left_rows_.push_back(left_cursor_);
        }
        ++left_cursor_;
        right_cursor_ = 0;
      }
    }

    out_row = 0;
    const size_t cand_count = cand_left_rows_.size();

    if (condition_ == nullptr) {
      for (size_t i = 0; i < cand_count; ++i) {
        const size_t l_row = cand_left_rows_[i];
        const uint64_t r_idx = cand_right_indices_[i];
        left_matched_[l_row] = 1;
        if (state_->right_outer) {
          state_->right_matched[static_cast<size_t>(r_idx)] = 1;
        }
        CopyChunkRowToChunk(input, l_row, output, out_row, 0);
        if (right_cols > 0) {
          state_->right_layout.WriteCompactRowToChunkAt(
              state_->right_tuples->RowPtr(r_idx), 0, right_cols, output,
              out_row, left_cols);
        }
        ++out_row;
      }
    } else {
      cand_chunk_.Reset();
      for (size_t i = 0; i < cand_count; ++i) {
        CopyChunkRowToChunk(input, cand_left_rows_[i], &cand_chunk_, i, 0);
        if (right_cols > 0) {
          state_->right_layout.WriteCompactRowToChunkAt(
              state_->right_tuples->RowPtr(cand_right_indices_[i]), 0,
              right_cols, &cand_chunk_, i, left_cols);
        }
      }
      cand_chunk_.SetCardinality(cand_count);

      auto sel_res = cond_exec_.Select(cand_chunk_, &cond_sel_);
      if (!sel_res.ok()) {
        ResetInputCursor();
        return sel_res.status();
      }

      const size_t matched_count = sel_res.value();
      for (size_t i = 0; i < matched_count; ++i) {
        const uint32_t cand_idx = cond_sel_.indices[i];
        const size_t l_row = cand_left_rows_[cand_idx];
        const uint64_t r_idx = cand_right_indices_[cand_idx];
        left_matched_[l_row] = 1;
        if (state_->right_outer) {
          state_->right_matched[static_cast<size_t>(r_idx)] = 1;
        }
        CopyChunkRowToChunk(cand_chunk_, cand_idx, output, out_row, 0);
        ++out_row;
      }

      for (size_t l_row : finished_left_rows_) {
        if (left_matched_[l_row] == 0) {
          CopyChunkRowToChunk(input, l_row, output, out_row, 0);
          if (right_cols > 0) {
            NullPadChunkCols(output, out_row, left_cols, right_cols);
          }
          ++out_row;
        }
      }
    }

    output->SetCardinality(out_row);
    if (out_row > 0) {
      break;
    }
  }

  if (left_cursor_ < input_count) {
    return OperatorResult::HAVE_MORE_OUTPUT;
  }

  ResetInputCursor();
  return OperatorResult::NEED_MORE_INPUT;
}

// =============================================================================
// NestedLoopProbeSink
// =============================================================================

NestedLoopProbeSink::NestedLoopProbeSink(
    std::shared_ptr<NestedLoopJoinState> state,
    std::unique_ptr<PhysicalExpr> condition, const ExecContext* exec_ctx)
    : state_(state),
      probe_op_(std::move(state), std::move(condition), exec_ctx),
      exec_ctx_(exec_ctx) {}

Result<SinkResult> NestedLoopProbeSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "NestedLoopProbeSink::Consume called with null state");
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  DataChunk out_chunk;
  out_chunk.Initialize(state_->output_types, kStandardVectorSize);

  while (true) {
    auto res = probe_op_.Execute(chunk, &out_chunk);
    if (!res.ok()) {
      state_->Cleanup();
      return res.status();
    }

    if (out_chunk.size() > 0) {
      if (Status st = state_->AppendProbeOutputChunk(out_chunk); !st.ok()) {
        state_->Cleanup();
        return st;
      }
    }

    if (res.value() != OperatorResult::HAVE_MORE_OUTPUT) {
      break;
    }
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status NestedLoopProbeSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopProbeSink::Finalize called with null state");
  }

  if (state_->probe_spilled) {
    if (Status st = state_->probe_spill_file.Flush(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
    if (state_->probe_spill_file.TotalDiskBytes() > 0 ||
        state_->probe_spill_file.TotalUncompressedBytes() > 0) {
      state_->probe_spill_tracker.RecordSpill(
          state_->probe_spill_file.TotalUncompressedBytes(),
          state_->probe_spill_file.TotalDiskBytes(), /*runs=*/1);
    }
  }

  state_->ReportTelemetry();
  state_->probe_finalized = true;
  return Status::Ok();
}

// =============================================================================
// NestedLoopUnmatchedSource
// =============================================================================

NestedLoopUnmatchedSource::NestedLoopUnmatchedSource(
    std::shared_ptr<NestedLoopJoinState> state,
    std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

NestedLoopUnmatchedSource::~NestedLoopUnmatchedSource() noexcept {
  Close();
}

Result<SourceResult> NestedLoopUnmatchedSource::GetData(DataChunk* chunk) {
  if (chunk == nullptr || state_ == nullptr || !state_->build_finalized ||
      !state_->probe_finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopUnmatchedSource::GetData called with unfinalized state");
  }

  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "NestedLoopUnmatchedSource::GetData: chunk column count mismatch");
  }

  chunk->Reset();
  if (state_->closed) {
    return SourceResult::FINISHED;
  }

  if (state_->exec_ctx != nullptr) {
    if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
      Close();
      return st;
    }
  }

  const size_t ncols = output_types_.size();
  const size_t batch_cap =
      std::min<size_t>(kStandardVectorSize, chunk->capacity());

  if (state_->probe_output_row_count > 0 &&
      probe_row_cursor_ < state_->probe_output_row_count) {
    if (!state_->probe_spilled) {
      if (state_->probe_output_tuples != nullptr &&
          probe_row_cursor_ < state_->probe_output_tuples->RowCount()) {
        const size_t take = static_cast<size_t>(std::min<uint64_t>(
            batch_cap,
            state_->probe_output_tuples->RowCount() - probe_row_cursor_));
        if (take > 0) {
          std::array<uint64_t, kStandardVectorSize> row_ids;
          for (size_t i = 0; i < take; ++i) {
            row_ids[i] = probe_row_cursor_ + static_cast<uint64_t>(i);
          }
          state_->probe_output_tuples->GatherColumns(
              std::span<const uint64_t>(row_ids.data(), take), 0, ncols, chunk,
              0, 0);
          probe_row_cursor_ += static_cast<uint64_t>(take);
          chunk->SetCardinality(take);
          if (probe_row_cursor_ >= state_->probe_output_tuples->RowCount()) {
            state_->probe_output_tuples->Reset();
          }
          return SourceResult::HAVE_MORE_OUTPUT;
        }
      }
    } else {
      if (!probe_spill_reader_.has_value()) {
        probe_spill_reader_.emplace(state_->probe_spill_file.NewReader());
        if (!probe_spill_reader_->status().ok()) {
          Status err = probe_spill_reader_->status();
          Close();
          return err;
        }
      }

      size_t out_idx = 0;
      while (out_idx < batch_cap && probe_spill_reader_->Valid()) {
        if (Status st = state_->probe_output_layout.DeserializeRowToChunk(
                probe_spill_reader_->Payload(), 0, ncols, chunk, out_idx);
            !st.ok()) {
          Close();
          return st;
        }
        ++out_idx;
        ++probe_row_cursor_;
        probe_spill_reader_->Next();
      }
      if (!probe_spill_reader_->status().ok()) {
        Status err = probe_spill_reader_->status();
        Close();
        return err;
      }
      if (out_idx > 0) {
        if (!probe_spill_reader_->Valid()) {
          probe_spill_reader_.reset();
          state_->probe_spill_file.Reset();
        }
        chunk->SetCardinality(out_idx);
        return SourceResult::HAVE_MORE_OUTPUT;
      }
      probe_spill_reader_.reset();
      state_->probe_spill_file.Reset();
    }
  }

  const size_t left_cols = state_->left_types.size();
  const size_t right_cols = state_->right_types.size();
  const uint64_t right_count =
      (state_->right_tuples != nullptr) ? state_->right_tuples->RowCount() : 0;

  size_t out_row = 0;
  while (right_cursor_ < right_count && out_row < kStandardVectorSize) {
    if ((right_cursor_ % kCancelCheckStride) == 0 &&
        state_->exec_ctx != nullptr) {
      if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
        Close();
        return st;
      }
    }
    const uint64_t r_idx = right_cursor_++;
    if (state_->right_matched[static_cast<size_t>(r_idx)] != 0) {
      continue;
    }

    if (left_cols > 0) {
      NullPadChunkCols(chunk, out_row, 0, left_cols);
    }
    if (right_cols > 0) {
      state_->right_layout.WriteCompactRowToChunkAt(
          state_->right_tuples->RowPtr(r_idx), 0, right_cols, chunk, out_row,
          left_cols);
    }
    ++out_row;
  }

  if (out_row == 0) {
    Close();
    return SourceResult::FINISHED;
  }

  chunk->SetCardinality(out_row);
  if (right_cursor_ >= right_count) {
    Close();
  }
  return SourceResult::HAVE_MORE_OUTPUT;
}

void NestedLoopUnmatchedSource::Close() noexcept {
  probe_spill_reader_.reset();
  if (state_ != nullptr) {
    state_->Cleanup();
  }
}

}  // namespace rocksql
