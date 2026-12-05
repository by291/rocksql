// =============================================================================
// execution/operators/asof_join.cpp — Streaming O(1)-RAM As-Of Join Source
// =============================================================================
//
// Implements `PhysicalAsOfJoinSource` lowered from canonical PostgreSQL
// `INNER` / `LEFT JOIN LATERAL (... WHERE [equi] AND r.ts <=|<|>=|> l.ts
// ORDER BY r.ts DESC|ASC [, tie_breakers...] LIMIT 1) ON true` queries:
//
//   - Pulls ordered chunks lazily from `left_pipe_` and `right_pipe_` via
//     `Pipeline::PullNextChunk()`.
//   - Holds at most ONE winning right row (`best_row_buf_`) in RAM (`O(1)`
//     operator memory; external spill safety is handled by upstream
//     `PhysicalSortNode`s).
//   - Preserves exact PostgreSQL `FLOAT8 NaN` total ordering (`-Inf < finite <
//     +Inf < NaN`, `NaN == NaN`) via `RowLayout::CompareVectorColumns` and
//     `RowLayout::CompareVectorsToCompactRow` (zero `Value` boxing).
//   - Preserves exact secondary `ORDER BY` tie-breaker winner semantics: within
//     any equal `(r_equi, r_asof)` group, only the FIRST right row seen updates
//     `best_row_buf_`; subsequent equal-`r_asof` rows never overwrite it.
// =============================================================================

#include "execution/operators/join_operators.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = 4096;

// Zero-boxing single-cell copy across all scalar and composite types.
void CopyAsOfVectorCell(const Vector& src, size_t src_row, Vector* dst,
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

}  // namespace

// =============================================================================
// PhysicalAsOfJoinSource::StreamCursor
// =============================================================================

void PhysicalAsOfJoinSource::StreamCursor::InitExecutor(
    const ExecContext* exec_ctx) {
  key_exec.SetContext(exec_ctx);
  key_exec.ClearExpressions();
  key_vecs.clear();
  key_vecs.reserve(key_exprs.size());
  for (const auto& e : key_exprs) {
    key_exec.AddExpression(*e);
    key_vecs.emplace_back(e->return_type);
  }
}

void PhysicalAsOfJoinSource::StreamCursor::ReleaseKeyRefs() noexcept {
  for (Vector& v : key_vecs) {
    v.ReleaseSharedRef();
  }
}

Status PhysicalAsOfJoinSource::StreamCursor::Advance(
    const ExecContext* exec_ctx) {
  if (eof) {
    valid = false;
    return Status::Ok();
  }

  if (valid && (row_idx + 1u) < data_chunk.size()) {
    ++row_idx;
    return Status::Ok();
  }

  ReleaseKeyRefs();
  valid = false;

  while (true) {
    if (exec_ctx != nullptr) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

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

    for (size_t k = 0; k < key_exprs.size(); ++k) {
      if (Status st = key_exec.EvaluateExpression(k, data_chunk, &key_vecs[k]);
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

bool PhysicalAsOfJoinSource::StreamCursor::CurrentKeyHasNull() const noexcept {
  if (!valid) {
    return true;
  }
  for (const Vector& v : key_vecs) {
    if (v.IsNull(row_idx)) {
      return true;
    }
  }
  return false;
}

// =============================================================================
// PhysicalAsOfJoinSource
// =============================================================================

PhysicalAsOfJoinSource::PhysicalAsOfJoinSource(
    JoinType join_type, BinaryOp asof_op, std::unique_ptr<Pipeline> left_pipe,
    std::unique_ptr<Pipeline> right_pipe,
    std::vector<std::unique_ptr<BoundExpr>> left_equi_keys,
    std::vector<std::unique_ptr<BoundExpr>> right_equi_keys,
    std::unique_ptr<BoundExpr> left_asof_key,
    std::unique_ptr<BoundExpr> right_asof_key,
    std::vector<LogicalType> left_types, std::vector<LogicalType> right_types,
    std::vector<LogicalType> output_types, const ExecContext* exec_ctx)
    : exec_ctx_(exec_ctx),
      join_type_(join_type),
      asof_op_(asof_op),
      left_types_(std::move(left_types)),
      right_types_(std::move(right_types)),
      output_types_(std::move(output_types)),
      n_equi_(left_equi_keys.size()),
      left_pipe_(std::move(left_pipe)),
      right_pipe_(std::move(right_pipe)) {
  left_cursor_.pipe = left_pipe_.get();
  right_cursor_.pipe = right_pipe_.get();

  // Pack `[equi_keys..., asof_key]` into each cursor's `key_exprs`.
  left_cursor_.key_exprs = std::move(left_equi_keys);
  left_cursor_.key_exprs.push_back(std::move(left_asof_key));
  right_cursor_.key_exprs = std::move(right_equi_keys);
  right_cursor_.key_exprs.push_back(std::move(right_asof_key));

  left_cursor_.InitExecutor(exec_ctx_);
  right_cursor_.InitExecutor(exec_ctx_);

  equi_order_specs_.assign(
      n_equi_, SortOrderSpec{/*is_desc=*/false, /*nulls_first=*/false});

  // Construct single-row `best_row_buf_` layout:
  //   `[equi_keys..., asof_key, right_payload...]`
  std::vector<LogicalType> best_types;
  best_types.reserve(n_equi_ + 1u + right_types_.size());
  for (size_t i = 0; i < n_equi_; ++i) {
    best_types.push_back(right_cursor_.key_exprs[i]->return_type);
  }
  best_asof_col_ = n_equi_;
  best_types.push_back(right_cursor_.key_exprs[n_equi_]->return_type);
  best_payload_offset_ = n_equi_ + 1u;
  for (const LogicalType& t : right_types_) {
    best_types.push_back(t);
  }

  best_pack_vecs_.reserve(best_types.size());
  for (const LogicalType& t : best_types) {
    best_pack_vecs_.emplace_back(t);
  }
  best_layout_ = RowLayout(std::move(best_types));
}

PhysicalAsOfJoinSource::~PhysicalAsOfJoinSource() noexcept { Close(); }

void PhysicalAsOfJoinSource::Close() noexcept {
  if (closed_) {
    return;
  }
  left_cursor_.ReleaseKeyRefs();
  right_cursor_.ReleaseKeyRefs();
  for (Vector& v : best_pack_vecs_) {
    v.ReleaseSharedRef();
  }
  best_row_buf_.Clear();
  has_best_ = false;
  if (left_pipe_ != nullptr) {
    left_pipe_->CloseStream();
  }
  if (right_pipe_ != nullptr) {
    right_pipe_->CloseStream();
  }
  closed_ = true;
}

Status PhysicalAsOfJoinSource::AdvanceRightSkipNulls() {
  while (true) {
    if (Status st = right_cursor_.Advance(exec_ctx_); !st.ok()) {
      return st;
    }
    if (!right_cursor_.valid || !right_cursor_.CurrentKeyHasNull()) {
      return Status::Ok();
    }
  }
}

int PhysicalAsOfJoinSource::CompareCursorEquiKeys() const {
  for (size_t i = 0; i < n_equi_; ++i) {
    const int c = RowLayout::CompareVectorColumns(
        right_cursor_.key_vecs[i], right_cursor_.row_idx,
        left_cursor_.key_vecs[i], left_cursor_.row_idx, /*is_desc=*/false,
        /*nulls_first=*/false);
    if (c != 0) {
      return c;
    }
  }
  return 0;
}

bool PhysicalAsOfJoinSource::RightSatisfiesAsOf() const {
  // Compare non-NULL `r_asof` vs `l_asof` under exact PG total ordering
  // (`FLOAT8 NaN` preserved: `-Inf < finite < +Inf < NaN`, `NaN == NaN`).
  const int cmp = RowLayout::CompareVectorColumns(
      right_cursor_.key_vecs[n_equi_], right_cursor_.row_idx,
      left_cursor_.key_vecs[n_equi_], left_cursor_.row_idx, /*is_desc=*/false,
      /*nulls_first=*/false);
  switch (asof_op_) {
    case BinaryOp::LTE:
      return cmp <= 0;
    case BinaryOp::LT:
      return cmp < 0;
    case BinaryOp::GTE:
      return cmp >= 0;
    case BinaryOp::GT:
      return cmp > 0;
    default:
      return false;
  }
}

void PhysicalAsOfJoinSource::CaptureBestRightRow() {
  for (size_t k = 0; k < n_equi_ + 1u; ++k) {
    best_pack_vecs_[k].Reference(right_cursor_.key_vecs[k]);
  }
  for (size_t c = 0; c < right_types_.size(); ++c) {
    best_pack_vecs_[best_payload_offset_ + c].Reference(
        right_cursor_.data_chunk.data(c));
  }

  best_layout_.PackVectorTupleToBuffer(best_pack_vecs_, right_cursor_.row_idx,
                                       &best_row_buf_);
  has_best_ = true;

  for (Vector& v : best_pack_vecs_) {
    v.ReleaseSharedRef();
  }
}

void PhysicalAsOfJoinSource::WriteLeftCells(DataChunk* out,
                                            size_t out_row) const {
  const size_t n = left_types_.size();
  for (size_t c = 0; c < n; ++c) {
    CopyAsOfVectorCell(left_cursor_.data_chunk.data(c), left_cursor_.row_idx,
                       &out->data(c), out_row);
  }
}

void PhysicalAsOfJoinSource::WriteNullRange(DataChunk* out, size_t start_col,
                                            size_t col_count,
                                            size_t out_row) const {
  for (size_t c = 0; c < col_count; ++c) {
    out->data(start_col + c).SetNull(out_row);
  }
}

Result<SourceResult> PhysicalAsOfJoinSource::GetData(DataChunk* chunk) {
  if (chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalAsOfJoinSource::GetData called with null");
  }

  if (closed_) {
    chunk->Reset();
    chunk->SetCardinality(0);
    return SourceResult::FINISHED;
  }

  if (!initialized_) {
    initialized_ = true;
    if (Status st = left_cursor_.Advance(exec_ctx_); !st.ok()) {
      Close();
      return st;
    }

    // PostgreSQL `LATERAL` semantics: when the left side produces 0 rows,
    // never pull or evaluate the right subtree (avoiding spurious RHS filter
    // faults such as `1 / 0 = 1` on empty outer inputs).
    if (!left_cursor_.valid) {
      chunk->Reset();
      chunk->SetCardinality(0);
      Close();
      return SourceResult::FINISHED;
    }

    if (Status st = AdvanceRightSkipNulls(); !st.ok()) {
      Close();
      return st;
    }
  }

  chunk->Reset();
  size_t out_row = 0;
  size_t cancel_ticks = 0;

  const SortOrderSpec asc_one{/*is_desc=*/false, /*nulls_first=*/false};
  const std::span<const SortOrderSpec> one_spec(&asc_one, 1u);

  while (left_cursor_.valid && out_row < kStandardVectorSize) {
    if (exec_ctx_ != nullptr && (++cancel_ticks % kCancelCheckStride) == 0) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        Close();
        return st;
      }
    }

    // 1. SQL 3VL NULL isolation: a left row with any NULL equi or asof key can
    //    never match any right row (`LEFT` emits NULL-padded right columns;
    //    `INNER` skips it without disturbing `best_row_buf_`).
    if (left_cursor_.CurrentKeyHasNull()) {
      if (join_type_ == JoinType::LEFT) {
        WriteLeftCells(chunk, out_row);
        WriteNullRange(chunk, left_types_.size(), right_types_.size(), out_row);
        ++out_row;
      }
      if (Status st = left_cursor_.Advance(exec_ctx_); !st.ok()) {
        Close();
        return st;
      }
      continue;
    }

    // 2. If `left` advanced to a new equi group, discard the previous group's
    //    cached `best_row_buf_`.
    if (has_best_ && n_equi_ > 0) {
      const std::span<const Vector> l_equi(left_cursor_.key_vecs.data(),
                                           n_equi_);
      const int grp_cmp = best_layout_.CompareVectorsToCompactRow(
          l_equi, left_cursor_.row_idx, best_row_buf_.Data(), equi_order_specs_,
          0);
      if (grp_cmp != 0) {
        has_best_ = false;
        best_row_buf_.Clear();
      }
    }

    // 3. Monotonically advance `right_cursor_` to catch up to `(l_equi, l_asof)`:
    //    - Skip right rows whose `r_equi < l_equi`.
    //    - Stop as soon as `r_equi > l_equi` or `!RightSatisfiesAsOf()`.
    //    - Within an equal `(r_equi, r_asof)` tie group, NEVER overwrite
    //      `best_row_buf_` so the first row (sorted by `right_tie_breakers`)
    //      wins `LIMIT 1`.
    while (right_cursor_.valid) {
      if (n_equi_ > 0) {
        const int eq_cmp = CompareCursorEquiKeys();
        if (eq_cmp < 0) {
          if (Status st = AdvanceRightSkipNulls(); !st.ok()) {
            Close();
            return st;
          }
          continue;
        }
        if (eq_cmp > 0) {
          break;
        }
      }

      if (!RightSatisfiesAsOf()) {
        break;
      }

      bool should_capture = !has_best_;
      if (!should_capture) {
        const std::span<const Vector> r_asof(&right_cursor_.key_vecs[n_equi_],
                                             1u);
        const int asof_cmp = best_layout_.CompareVectorsToCompactRow(
            r_asof, right_cursor_.row_idx, best_row_buf_.Data(), one_spec,
            best_asof_col_);
        should_capture = (asof_cmp != 0);
      }

      if (should_capture) {
        CaptureBestRightRow();
      }

      if (Status st = AdvanceRightSkipNulls(); !st.ok()) {
        Close();
        return st;
      }
    }

    // 4. Emit matched or NULL-padded row for current `left_cursor_`.
    if (has_best_) {
      WriteLeftCells(chunk, out_row);
      best_layout_.WriteCompactRowToChunkAt(
          best_row_buf_.Data(), best_payload_offset_, right_types_.size(),
          chunk, out_row, left_types_.size());
      ++out_row;
    } else if (join_type_ == JoinType::LEFT) {
      WriteLeftCells(chunk, out_row);
      WriteNullRange(chunk, left_types_.size(), right_types_.size(), out_row);
      ++out_row;
    }

    if (Status st = left_cursor_.Advance(exec_ctx_); !st.ok()) {
      Close();
      return st;
    }
  }

  chunk->SetCardinality(out_row);
  if (out_row > 0) {
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  Close();
  return SourceResult::FINISHED;
}

}  // namespace rocksql
