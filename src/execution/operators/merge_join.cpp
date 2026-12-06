// =============================================================================
// execution/operators/merge_join.cpp — Streaming Sort-Merge Join Source
// =============================================================================
//
// Implements `MergeJoinSource`:
//   - Owns two ordered child `Pipeline`s (`left_pipe_`, `right_pipe_`) and
//     pulls `DataChunk` batches lazily via `Pipeline::PullNextChunk()`.
//   - Evaluates join key expressions once per pulled chunk and compares keys
//     zero-copy via `RowLayout::CompareVectorColumns` (PG total order across
//     all 13 scalar types honoring per-key `is_desc` / `nulls_first`).
//   - Supports ALL 6 join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`,
//     `ANTI`) with optional `residual_condition` evaluated over `left || right`.
//   - Handles composite NULL keys safely by testing `CurrentKeyHasNull()`
//     before comparing keys (NULL-containing keys can never match any row).
//   - Buffers duplicate right-side key groups in a `TupleDataCollection`
//     bounded by `MemoryTracker`, spilling seamlessly to `SequentialSpillFile`
//     when `work_mem` is exceeded and unlinking temp files as soon as the group
//     completes or `Close()` runs.
//   - Loops state transitions inside `GetData()` until at least one output row
//     is produced or `State::DONE` is reached (never returning an empty
//     `HAVE_MORE_OUTPUT` chunk even when `residual_condition` rejects 100% of
//     a candidate group).
// =============================================================================

#include "execution/operators/join_operators.hpp"
#include "execution/spill_partition_set.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "common/composite_codec.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = 4096;

// Copies one logical cell from `src[src_row]` to `dst[dst_row]` without
// `Value` boxing across all 13 scalar types.
void CopyVectorCell(const Vector& src, size_t src_row, Vector* dst,
                    size_t dst_row) {
  const TypeId tid = src.type().id;
  if (tid == TypeId::SQL_NULL || src.IsNull(src_row)) {
    dst->SetNull(dst_row);
    return;
  }

  switch (tid) {
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      dst->SetNull(dst_row);
      return;
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      dst->CopySlotFrom(dst_row, src, src_row);
      return;
    case TypeId::BOOLEAN:
      dst->SetBool(dst_row, src.GetBool(src_row));
      return;
    case TypeId::INT4:
      dst->SetInt4(dst_row, src.GetInt4(src_row));
      return;
    case TypeId::INT8:
      dst->SetInt8(dst_row, src.GetInt8(src_row));
      return;
    case TypeId::FLOAT8:
      dst->SetFloat8(dst_row, src.GetFloat8(src_row));
      return;
    case TypeId::TEXT:
      dst->SetText(dst_row, src.GetText(src_row));
      return;
    case TypeId::NUMERIC:
      dst->SetNumeric(dst_row, src.GetNumeric(src_row));
      return;
    case TypeId::DATE:
      dst->SetDate(dst_row, src.GetDate(src_row));
      return;
    case TypeId::TIMESTAMP:
      dst->SetTimestamp(dst_row, src.GetTimestamp(src_row));
      return;
    case TypeId::TIMESTAMPTZ:
      dst->SetTimestampTz(dst_row, src.GetTimestampTz(src_row));
      return;
    case TypeId::INTERVAL:
      dst->SetInterval(dst_row, src.GetInterval(src_row));
      return;
    case TypeId::UUID:
      dst->SetUuid(dst_row, src.GetUuid(src_row));
      return;
    case TypeId::BYTEA:
      dst->SetBytea(dst_row, src.GetBytea(src_row));
      return;
    case TypeId::JSONB:
      dst->SetJsonb(dst_row, src.GetJsonb(src_row));
      return;
  }
}

// Estimates incremental resident bytes for appending one right row into
// `right_group_tuples_` (used for proactive `ShouldSpill()` checks).
uint64_t EstimateRightRowBytes(const RowLayout& layout, const DataChunk& chunk,
                               size_t row_idx) noexcept {
  uint64_t bytes = static_cast<uint64_t>(layout.row_width());
  if (!layout.has_varlen()) {
    return bytes;
  }

  for (size_t c = 0; c < layout.column_count(); ++c) {
    if (!layout.types()[c].UsesCompactSlot() || chunk.data(c).IsNull(row_idx)) {
      continue;
    }
    const TypeId tid = layout.types()[c].id;
    size_t sz = 0;
    if (layout.types()[c].IsComposite()) {
      std::string encoded;
      EncodeCompositeCell(chunk.data(c).GetValue(row_idx), &encoded);
      sz = encoded.size();
    } else {
      const std::string_view sv =
          (tid == TypeId::TEXT)
              ? chunk.data(c).GetText(row_idx)
              : ((tid == TypeId::BYTEA) ? chunk.data(c).GetBytea(row_idx)
                                        : chunk.data(c).GetJsonb(row_idx));
      sz = sv.size();
    }
    if (sz > CompactStringSlot::kInlineMaxBytes) {
      bytes += static_cast<uint64_t>(sz);
    }
  }
  return bytes;
}

}  // namespace

// =============================================================================
// MergeJoinSource::StreamCursor
// =============================================================================

void MergeJoinSource::StreamCursor::InitExecutor(const ExecContext* exec_ctx) {
  key_exec.ClearExpressions();
  key_exec.SetContext(exec_ctx);
  key_exec_valid = true;
  key_vecs.clear();
  key_vecs.reserve(key_exprs.size());

  for (const auto& kexpr : key_exprs) {
    if (kexpr == nullptr) {
      key_exec_valid = false;
      key_exec.ClearExpressions();
      key_vecs.clear();
      return;
    }
    key_exec.AddExpression(*kexpr);
    key_vecs.emplace_back(kexpr->return_type, kStandardVectorSize);
  }
}

void MergeJoinSource::StreamCursor::ReleaseKeyRefs() noexcept {
  for (Vector& kv : key_vecs) {
    kv.ReleaseSharedRef();
  }
}

Status MergeJoinSource::StreamCursor::Advance(const ExecContext* exec_ctx) {
  if (eof) {
    valid = false;
    return Status::Ok();
  }

  if (valid && (row_idx + 1) < data_chunk.size()) {
    ++row_idx;
    return Status::Ok();
  }

  // Current chunk exhausted (or initial pull): release any shallow shared
  // references held by `key_vecs` into `data_chunk` BEFORE pulling the next
  // batch so `data_chunk.Reset()` reuses its buffers in-place without CoW.
  while (true) {
    if (exec_ctx != nullptr) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        ReleaseKeyRefs();
        return st;
      }
    }

    ReleaseKeyRefs();

    auto res = pipe->PullNextChunk(&data_chunk);
    if (!res.ok()) {
      return res.status();
    }
    if (res.value() == SourceResult::FINISHED) {
      eof = true;
      valid = false;
      return Status::Ok();
    }
    if (data_chunk.size() == 0) {
      continue;
    }

    // Evaluate all join key expressions once across the entire pulled chunk
    // using the cursor's persistent stateful `ExpressionExecutor`.
    if (!key_exec_valid || key_exec.expression_count() != key_exprs.size()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "MergeJoinSource: encountered null join key expression");
    }

    for (size_t i = 0; i < key_exprs.size(); ++i) {
      if (Status st = key_exec.EvaluateExpression(i, data_chunk, &key_vecs[i]);
          !st.ok()) {
        ReleaseKeyRefs();
        return st;
      }
    }

    row_idx = 0;
    valid = true;
    return Status::Ok();
  }
}

bool MergeJoinSource::StreamCursor::CurrentKeyHasNull() const noexcept {
  for (const Vector& v : key_vecs) {
    if (v.type().id == TypeId::SQL_NULL || v.IsNull(row_idx)) {
      return true;
    }
  }
  return false;
}

// =============================================================================
// MergeJoinSource Lifecycle & Helpers
// =============================================================================

MergeJoinSource::MergeJoinSource(
    JoinType join_type, std::unique_ptr<Pipeline> left_pipe,
    std::unique_ptr<Pipeline> right_pipe, std::vector<LogicalType> left_types,
    std::vector<LogicalType> right_types,
    std::vector<LogicalType> output_types,
    std::vector<std::unique_ptr<BoundExpr>> left_keys,
    std::vector<std::unique_ptr<BoundExpr>> right_keys,
    std::vector<SortOrderSpec> key_order_specs,
    std::unique_ptr<BoundExpr> residual_condition, const ExecContext* exec_ctx,
    detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* plan_node)
    : tracker_((exec_ctx != nullptr) ? exec_ctx->services.memory_manager : nullptr,
               (exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes
                                     : kDefaultWorkMemBytes,
               ExecMemoryClass(exec_ctx)),
      telemetry_(telemetry),
      plan_node_(plan_node),
      exec_ctx_(exec_ctx),
      spill_dir_((exec_ctx != nullptr) ? exec_ctx->config.spill_dir : std::string{}),
      join_type_(join_type),
      left_types_(std::move(left_types)),
      right_types_(std::move(right_types)),
      output_types_(std::move(output_types)),
      key_order_specs_(std::move(key_order_specs)),
      residual_condition_(std::move(residual_condition)),
      residual_exec_(exec_ctx),
      left_pipe_(std::move(left_pipe)),
      right_pipe_(std::move(right_pipe)),
      eval_out_(LogicalType{TypeId::BOOLEAN}, 1) {
  if (residual_condition_ != nullptr) {
    residual_exec_.AddExpression(*residual_condition_);
  }

  std::vector<LogicalType> key_types;
  key_types.reserve(left_keys.size());
  for (const auto& k : left_keys) {
    key_types.push_back((k != nullptr) ? k->return_type
                                       : LogicalType{TypeId::SQL_NULL});
  }

  key_layout_ = RowLayout(std::move(key_types));
  right_layout_ = RowLayout(right_types_);
  right_group_tuples_ =
      std::make_unique<TupleDataCollection>(right_layout_, &tracker_);

  // Initialize cursor key executors strictly AFTER moving `left_keys` and
  // `right_keys` into `StreamCursor::key_exprs` so `ExpressionState` pointers
  // reference the stable heap `BoundExpr` nodes owned by each cursor.
  left_cursor_.pipe = left_pipe_.get();
  left_cursor_.key_exprs = std::move(left_keys);
  left_cursor_.InitExecutor(exec_ctx_);
  right_cursor_.pipe = right_pipe_.get();
  right_cursor_.key_exprs = std::move(right_keys);
  right_cursor_.InitExecutor(exec_ctx_);
}

MergeJoinSource::~MergeJoinSource() { Close(); }

void MergeJoinSource::ReportTelemetry() noexcept {
  ReportSpillTelemetry(telemetry_, plan_node_, tracker_,
                       &reported_spilled_bytes_, &reported_spill_runs_,
                       &reported_spilled_uncompressed_bytes_);
}

void MergeJoinSource::ClearRightGroup() noexcept {
  // Always destroy active spill reader strictly BEFORE unlinking the file.
  group_spill_reader_.reset();
  group_spill_file_.Reset();

  if (right_group_tuples_ != nullptr) {
    right_group_tuples_->Reset();
  }

  if (matched_flags_tracked_bytes_ > 0) {
    tracker_.Release(matched_flags_tracked_bytes_);
    matched_flags_tracked_bytes_ = 0;
  }
  right_matched_flags_.clear();

  group_key_buf_.Clear();
  spill_right_row_buf_.Clear();
  group_spilled_ = false;
  group_row_count_ = 0;
  group_scan_pos_ = 0;
  left_row_matched_ = false;
}

Status MergeJoinSource::RewindRightGroupReader() {
  group_scan_pos_ = 0;
  if (!group_spilled_) {
    return Status::Ok();
  }

  group_spill_reader_.emplace(group_spill_file_.NewReader());
  if (!group_spill_reader_->status().ok()) {
    return group_spill_reader_->status();
  }
  return Status::Ok();
}

Result<const uint8_t*> MergeJoinSource::ReadNextGroupRightRow() {
  if (!group_spilled_) {
    return right_group_tuples_->RowPtr(group_scan_pos_);
  }

  if (!group_spill_reader_.has_value() || !group_spill_reader_->Valid()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "MergeJoinSource: spilled right group reader exhausted unexpectedly");
  }

  if (Status st = right_layout_.DeserializeRowToBuffer(
          group_spill_reader_->Payload(), &spill_right_row_buf_);
      !st.ok()) {
    return st;
  }

  group_spill_reader_->Next();
  if (!group_spill_reader_->status().ok()) {
    return group_spill_reader_->status();
  }

  return spill_right_row_buf_.Data();
}

Status MergeJoinSource::LoadRightGroup() {
  ClearRightGroup();

  // Capture the matched non-NULL `group_key` into `group_key_buf_` so key
  // equality checks survive right-chunk refills.
  key_layout_.PackVectorTupleToBuffer(right_cursor_.key_vecs,
                                      right_cursor_.row_idx, &group_key_buf_);

  const bool can_spill = !spill_dir_.empty();
  const std::span<const SortOrderSpec> specs(key_order_specs_);
  uint64_t iter_count = 0;

  while (right_cursor_.valid && !right_cursor_.CurrentKeyHasNull() &&
         key_layout_.CompareVectorsToCompactRow(
             right_cursor_.key_vecs, right_cursor_.row_idx,
             group_key_buf_.Data(), specs) == 0) {
    if ((iter_count++ % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    if (!group_spilled_) {
      const uint64_t est_bytes = EstimateRightRowBytes(
          right_layout_, right_cursor_.data_chunk, right_cursor_.row_idx);

      if (can_spill && tracker_.ShouldSpill(est_bytes)) {
        // Spill all currently buffered rows in this group to
        // `group_spill_file_` and reclaim `TupleDataCollection` memory!
        group_spill_file_.Configure(spill_dir_, "merge_join_grp",
                                    SpillCompressionForExec(exec_ctx_),
                                    TempBlockManagerForExec(exec_ctx_));
        spill_rec_buf_.reserve(right_layout_.row_width() + 64);

        const uint64_t buffered = right_group_tuples_->RowCount();
        for (uint64_t i = 0; i < buffered; ++i) {
          if (Status st = right_layout_.SerializeRow(
                  right_group_tuples_->RowPtr(i), &spill_rec_buf_);
              !st.ok()) {
            return st;
          }
          if (Status st = group_spill_file_.AppendRecord(spill_rec_buf_);
              !st.ok()) {
            return st;
          }
        }
        right_group_tuples_->Reset();
        group_spilled_ = true;
      } else {
        (void)right_group_tuples_->AppendRow(right_cursor_.data_chunk,
                                             right_cursor_.row_idx);
      }
    }

    if (group_spilled_) {
      if (Status st = right_layout_.SerializeChunkRow(
              right_cursor_.data_chunk, right_cursor_.row_idx, &spill_rec_buf_);
          !st.ok()) {
        return st;
      }
      if (Status st = group_spill_file_.AppendRecord(spill_rec_buf_);
          !st.ok()) {
        return st;
      }
    }

    ++group_row_count_;

    if (Status st = right_cursor_.Advance(exec_ctx_); !st.ok()) {
      return st;
    }
  }

  if (group_spilled_) {
    if (Status st = group_spill_file_.Flush(); !st.ok()) {
      return st;
    }
    tracker_.RecordSpill(group_spill_file_.TotalDiskBytes(), 1,
                         group_spill_file_.TotalUncompressedBytes());
  }

  // Track per-row match flags for `RIGHT` / `FULL` outer emission.
  if (join_type_ == JoinType::RIGHT || join_type_ == JoinType::FULL) {
    right_matched_flags_.assign(static_cast<size_t>(group_row_count_), 0);
    matched_flags_tracked_bytes_ = group_row_count_;
    if (matched_flags_tracked_bytes_ > 0) {
      tracker_.Reserve(matched_flags_tracked_bytes_);
    }
  }

  return RewindRightGroupReader();
}

Result<bool> MergeJoinSource::EvaluateResidual(const uint8_t* right_row_ptr) {
  if (residual_condition_ == nullptr) {
    return true;
  }

  if (!eval_chunk_init_) {
    std::vector<LogicalType> combined;
    combined.reserve(left_types_.size() + right_types_.size());
    combined.insert(combined.end(), left_types_.begin(), left_types_.end());
    combined.insert(combined.end(), right_types_.begin(), right_types_.end());
    eval_chunk_.Initialize(combined, 1);
    eval_chunk_init_ = true;
  }

  eval_chunk_.Reset();
  for (size_t c = 0; c < left_types_.size(); ++c) {
    CopyVectorCell(left_cursor_.data_chunk.data(c), left_cursor_.row_idx,
                   &eval_chunk_.data(c), 0);
  }
  right_layout_.WriteCompactRowToChunkAt(right_row_ptr, 0, right_types_.size(),
                                         &eval_chunk_, 0, left_types_.size());
  eval_chunk_.SetCardinality(1);

  if (Status st =
          residual_exec_.EvaluateExpression(0, eval_chunk_, &eval_out_);
      !st.ok()) {
    eval_out_.ReleaseSharedRef();
    return st;
  }

  const bool passed = !eval_out_.IsNull(0) && eval_out_.GetBool(0);
  eval_out_.ReleaseSharedRef();
  return passed;
}

void MergeJoinSource::WriteLeftCells(DataChunk* out, size_t out_row) const {
  for (size_t c = 0; c < left_types_.size(); ++c) {
    CopyVectorCell(left_cursor_.data_chunk.data(c), left_cursor_.row_idx,
                   &out->data(c), out_row);
  }
}

void MergeJoinSource::WriteRightCursorCells(DataChunk* out,
                                            size_t out_row) const {
  const size_t offset = left_types_.size();
  for (size_t c = 0; c < right_types_.size(); ++c) {
    CopyVectorCell(right_cursor_.data_chunk.data(c), right_cursor_.row_idx,
                   &out->data(offset + c), out_row);
  }
}

void MergeJoinSource::WriteNullRange(DataChunk* out, size_t start_col,
                                     size_t col_count, size_t out_row) const {
  for (size_t i = 0; i < col_count; ++i) {
    out->data(start_col + i).SetNull(out_row);
  }
}

void MergeJoinSource::Close() noexcept {
  if (closed_) {
    return;
  }

  left_cursor_.ReleaseKeyRefs();
  right_cursor_.ReleaseKeyRefs();
  eval_out_.ReleaseSharedRef();
  ClearRightGroup();
  if (left_pipe_ != nullptr) {
    left_pipe_->CloseStream();
  }
  if (right_pipe_ != nullptr) {
    right_pipe_->CloseStream();
  }

  ReportTelemetry();
  state_ = State::DONE;
  closed_ = true;
}

// =============================================================================
// MergeJoinSource::GetData — Streaming State Machine
// =============================================================================

Result<SourceResult> MergeJoinSource::GetData(DataChunk* chunk) {
  if (chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "MergeJoinSource::GetData called with null chunk");
  }

  chunk->Reset();

  if (state_ == State::DONE) {
    Close();
    return SourceResult::FINISHED;
  }

  if (state_ == State::INIT) {
    if (Status st = left_cursor_.Advance(exec_ctx_); !st.ok()) {
      Close();
      return st;
    }
    if (Status st = right_cursor_.Advance(exec_ctx_); !st.ok()) {
      Close();
      return st;
    }
    state_ = State::MERGE_ADVANCE;
  }

  const bool emit_unmatched_left =
      (join_type_ == JoinType::LEFT || join_type_ == JoinType::FULL ||
       join_type_ == JoinType::ANTI);
  const bool emit_unmatched_right =
      (join_type_ == JoinType::RIGHT || join_type_ == JoinType::FULL);
  const bool is_semi = (join_type_ == JoinType::SEMI);
  const bool is_anti = (join_type_ == JoinType::ANTI);
  const std::span<const SortOrderSpec> specs(key_order_specs_);

  size_t out_row = 0;
  uint64_t step_count = 0;

  // Non-empty `GetData()` invariant: loop state transitions until either a full
  // chunk (`kStandardVectorSize`) is filled or `State::DONE` is reached, so a
  // `residual_condition` rejecting 100% of a candidate group never produces an
  // empty `HAVE_MORE_OUTPUT` batch.
  while (out_row < kStandardVectorSize && state_ != State::DONE) {
    if ((step_count++ % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        Close();
        return st;
      }
    }

    switch (state_) {
      case State::INIT:
      case State::DONE:
        break;

      case State::MERGE_ADVANCE: {
        if (!left_cursor_.valid && !right_cursor_.valid) {
          state_ = State::DONE;
          break;
        }
        if (!left_cursor_.valid) {
          state_ =
              emit_unmatched_right ? State::DRAIN_RIGHT_TAIL : State::DONE;
          break;
        }
        if (!right_cursor_.valid) {
          state_ = emit_unmatched_left ? State::DRAIN_LEFT_TAIL : State::DONE;
          break;
        }

        // Composite NULL safety: check `CurrentKeyHasNull()` strictly BEFORE
        // key comparison because a NULL-containing key can match NO row on the
        // opposite side regardless of `NULLS FIRST` vs `NULLS LAST` ordering!
        if (left_cursor_.CurrentKeyHasNull()) {
          if (emit_unmatched_left) {
            WriteLeftCells(chunk, out_row);
            if (!is_anti) {
              WriteNullRange(chunk, left_types_.size(), right_types_.size(),
                             out_row);
            }
            ++out_row;
          }
          if (Status st = left_cursor_.Advance(exec_ctx_); !st.ok()) {
            Close();
            return st;
          }
          break;
        }

        if (right_cursor_.CurrentKeyHasNull()) {
          if (emit_unmatched_right) {
            WriteNullRange(chunk, 0, left_types_.size(), out_row);
            WriteRightCursorCells(chunk, out_row);
            ++out_row;
          }
          if (Status st = right_cursor_.Advance(exec_ctx_); !st.ok()) {
            Close();
            return st;
          }
          break;
        }

        // Compare non-NULL left and right key tuples zero-copy.
        int cmp = 0;
        for (size_t k = 0; k < specs.size(); ++k) {
          cmp = RowLayout::CompareVectorColumns(
              left_cursor_.key_vecs[k], left_cursor_.row_idx,
              right_cursor_.key_vecs[k], right_cursor_.row_idx,
              specs[k].is_desc, specs[k].nulls_first);
          if (cmp != 0) {
            break;
          }
        }

        if (cmp < 0) {
          if (emit_unmatched_left) {
            WriteLeftCells(chunk, out_row);
            if (!is_anti) {
              WriteNullRange(chunk, left_types_.size(), right_types_.size(),
                             out_row);
            }
            ++out_row;
          }
          if (Status st = left_cursor_.Advance(exec_ctx_); !st.ok()) {
            Close();
            return st;
          }
        } else if (cmp > 0) {
          if (emit_unmatched_right) {
            WriteNullRange(chunk, 0, left_types_.size(), out_row);
            WriteRightCursorCells(chunk, out_row);
            ++out_row;
          }
          if (Status st = right_cursor_.Advance(exec_ctx_); !st.ok()) {
            Close();
            return st;
          }
        } else {
          // Keys match: load all consecutive right rows with this key into
          // `RightGroupBuffer` (spilling to disk if exceeding `work_mem`).
          if (Status st = LoadRightGroup(); !st.ok()) {
            Close();
            return st;
          }
          left_row_matched_ = false;
          state_ = State::EMIT_GROUP_MATCHES;
        }
        break;
      }

      case State::EMIT_GROUP_MATCHES: {
        bool left_row_finished = false;

        if (group_scan_pos_ < group_row_count_) {
          auto right_ptr_res = ReadNextGroupRightRow();
          if (!right_ptr_res.ok()) {
            Close();
            return right_ptr_res.status();
          }
          const uint8_t* right_ptr = right_ptr_res.value();
          const uint64_t cur_pos = group_scan_pos_++;

          auto pass_res = EvaluateResidual(right_ptr);
          if (!pass_res.ok()) {
            Close();
            return pass_res.status();
          }

          if (pass_res.value()) {
            left_row_matched_ = true;
            if (emit_unmatched_right) {
              right_matched_flags_[static_cast<size_t>(cur_pos)] = 1;
            }

            if (is_semi) {
              // Emit left row once and short-circuit remaining right group!
              WriteLeftCells(chunk, out_row);
              ++out_row;
              left_row_finished = true;
            } else if (is_anti) {
              // Suppress left row and short-circuit remaining right group!
              left_row_finished = true;
            } else {
              WriteLeftCells(chunk, out_row);
              right_layout_.WriteCompactRowToChunkAt(
                  right_ptr, 0, right_types_.size(), chunk, out_row,
                  left_types_.size());
              ++out_row;
            }
          }
        } else {
          // Exhausted entire right group for this left row.
          if (!left_row_matched_ && emit_unmatched_left) {
            WriteLeftCells(chunk, out_row);
            if (!is_anti) {
              WriteNullRange(chunk, left_types_.size(), right_types_.size(),
                             out_row);
            }
            ++out_row;
          }
          left_row_finished = true;
        }

        if (left_row_finished) {
          if (Status st = left_cursor_.Advance(exec_ctx_); !st.ok()) {
            Close();
            return st;
          }

          // If the next left row carries the EXACT same `group_key`, rewind
          // `RightGroupBuffer` and reuse it for the M x N cross-product!
          if (left_cursor_.valid && !left_cursor_.CurrentKeyHasNull() &&
              key_layout_.CompareVectorsToCompactRow(
                  left_cursor_.key_vecs, left_cursor_.row_idx,
                  group_key_buf_.Data(), specs) == 0) {
            left_row_matched_ = false;
            if (Status st = RewindRightGroupReader(); !st.ok()) {
              Close();
              return st;
            }
          } else if (emit_unmatched_right) {
            if (Status st = RewindRightGroupReader(); !st.ok()) {
              Close();
              return st;
            }
            state_ = State::EMIT_UNMATCHED_RIGHT_GROUP;
          } else {
            ClearRightGroup();
            state_ = State::MERGE_ADVANCE;
          }
        }
        break;
      }

      case State::EMIT_UNMATCHED_RIGHT_GROUP: {
        if (group_scan_pos_ < group_row_count_) {
          auto right_ptr_res = ReadNextGroupRightRow();
          if (!right_ptr_res.ok()) {
            Close();
            return right_ptr_res.status();
          }
          const uint64_t cur_pos = group_scan_pos_++;
          if (right_matched_flags_[static_cast<size_t>(cur_pos)] == 0) {
            WriteNullRange(chunk, 0, left_types_.size(), out_row);
            right_layout_.WriteCompactRowToChunkAt(
                right_ptr_res.value(), 0, right_types_.size(), chunk, out_row,
                left_types_.size());
            ++out_row;
          }
        } else {
          ClearRightGroup();
          state_ = State::MERGE_ADVANCE;
        }
        break;
      }

      case State::DRAIN_LEFT_TAIL: {
        if (!left_cursor_.valid) {
          state_ = State::DONE;
          break;
        }
        WriteLeftCells(chunk, out_row);
        if (!is_anti) {
          WriteNullRange(chunk, left_types_.size(), right_types_.size(),
                         out_row);
        }
        ++out_row;
        if (Status st = left_cursor_.Advance(exec_ctx_); !st.ok()) {
          Close();
          return st;
        }
        break;
      }

      case State::DRAIN_RIGHT_TAIL: {
        if (!right_cursor_.valid) {
          state_ = State::DONE;
          break;
        }
        WriteNullRange(chunk, 0, left_types_.size(), out_row);
        WriteRightCursorCells(chunk, out_row);
        ++out_row;
        if (Status st = right_cursor_.Advance(exec_ctx_); !st.ok()) {
          Close();
          return st;
        }
        break;
      }
    }
  }

  if (out_row > 0) {
    chunk->SetCardinality(out_row);
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  Close();
  return SourceResult::FINISHED;
}

}  // namespace rocksql
