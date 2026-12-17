// =============================================================================
// execution/operators/values.cpp — Vectorized Inline Tuple Source
// =============================================================================
//
// Evaluates inline `VALUES (...)` tuples directly from the borrowed
// `PhysicalValuesNode::rows` matrix without deep-cloning AST expressions:
//   - Accounts the inline constant payload footprint against
//     `OperatorMemoryPool` via `TryReserveNonSpillable()` on the first
//     `GetData()` call so huge `VALUES` tables honor `max_query_memory_bytes`
//     (`53200 out_of_memory`).
//   - Allocates per-column 1-row `eval_vecs_` lazily only when a non-`CONSTANT`
//     cell is encountered, avoiding per-batch heap churn on pure-constant rows.
//   - Checks cooperative cancellation (`ExecContext::CheckCancelled()`) per
//     batch and periodically across wide rows.
// =============================================================================

#include "execution/operators/scan_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "execution/expression_executor.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckCellStride = 1024;

// Estimates the in-memory payload footprint of a constant `Value` (including
// variable-length buffers and nested `ARRAY`/`STRUCT` elements) for
// `OperatorMemoryPool` admission accounting.
uint64_t EstimateValuePayloadBytes(const Value& val) noexcept {
  uint64_t bytes = sizeof(Value);
  if (val.IsNull()) {
    return bytes;
  }

  switch (val.Type().id) {
    case TypeId::TEXT:
      bytes += static_cast<uint64_t>(val.GetText().size());
      break;
    case TypeId::BYTEA:
      bytes += static_cast<uint64_t>(val.GetBytea().size());
      break;
    case TypeId::JSONB:
      bytes += static_cast<uint64_t>(val.GetJsonb().size());
      break;
    case TypeId::JSONPATH:
      bytes += static_cast<uint64_t>(val.GetJsonpath().size());
      break;
    case TypeId::VECTOR:
      bytes += static_cast<uint64_t>(val.GetVectorBytes().size());
      break;
    case TypeId::GEOMETRY:
      bytes += static_cast<uint64_t>(val.GetGeometryBytes().size());
      break;
    case TypeId::ARRAY:
      for (const Value& elem : val.GetArray()) {
        bytes += EstimateValuePayloadBytes(elem);
      }
      break;
    case TypeId::STRUCT:
      for (const Value& field : val.GetStruct()) {
        bytes += EstimateValuePayloadBytes(field);
      }
      break;
    default:
      break;
  }

  return bytes;
}

}  // namespace

PhysicalValues::PhysicalValues(
    std::vector<LogicalType> output_types,
    const std::vector<std::vector<std::unique_ptr<PhysicalExpr>>>* rows,
    const ExecContext* exec_ctx)
    : tracker_(MakeOperatorPool(exec_ctx, /*work_mem_bytes=*/0,
                                /*is_spillable=*/false)),
      output_types_(std::move(output_types)),
      rows_ref_(rows),
      exec_ctx_(exec_ctx) {
  // Single-row zero-column dummy chunk used by `ExpressionExecutor::Evaluate`
  // when evaluating non-constant expressions inside `INSERT VALUES` tuples
  // (e.g., `1 / 0` or checked casts left unfolded by Planner).
  one_row_dummy_.Initialize(std::vector<LogicalType>{}, 1);
  one_row_dummy_.SetCardinality(1);
}

PhysicalValues::~PhysicalValues() noexcept {
  Close();
}

void PhysicalValues::Close() noexcept {
  eval_vecs_.clear();
  if (reserved_bytes_ > 0) {
    tracker_.Release(reserved_bytes_);
    reserved_bytes_ = 0;
  }
}

Status PhysicalValues::AccountMemoryOnce() {
  if (memory_accounted_) {
    return Status::Ok();
  }
  memory_accounted_ = true;

  if (rows_ref_ == nullptr || rows_ref_->empty()) {
    return Status::Ok();
  }

  uint64_t total_bytes = 0;
  size_t cells_seen = 0;

  for (const auto& row_exprs : *rows_ref_) {
    for (const std::unique_ptr<PhysicalExpr>& cell : row_exprs) {
      if ((cells_seen++ % kCancelCheckCellStride) == 0 &&
          exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      if (cell != nullptr && cell->kind == PhysicalExprKind::CONSTANT) {
        total_bytes += EstimateValuePayloadBytes(
            static_cast<const PhysicalConstantExpr&>(*cell).value);
      } else {
        total_bytes += sizeof(Value);
      }
    }
  }

  if (total_bytes > 0) {
    if (!tracker_.TryReserveNonSpillable(total_bytes)) {
      return Status::Error(
          SqlState::OUT_OF_MEMORY,
          "VALUES expression payload exceeds configured query memory limit");
    }
    reserved_bytes_ = total_bytes;
  }

  return Status::Ok();
}

Result<SourceResult> PhysicalValues::GetData(DataChunk* chunk) {
  if (chunk == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PhysicalValues::GetData called with null chunk");
  }

  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "PhysicalValues::GetData: chunk column count mismatch");
  }

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      Close();
      return st;
    }
  }

  chunk->Reset();

  if (rows_ref_ == nullptr || row_cursor_ >= rows_ref_->size()) {
    Close();
    return SourceResult::FINISHED;
  }

  if (Status st = AccountMemoryOnce(); !st.ok()) {
    Close();
    return st;
  }

  size_t batch_cap = kStandardVectorSize;
  if (chunk->capacity() > 0) {
    batch_cap = std::min(batch_cap, chunk->capacity());
  }

  const size_t remaining = rows_ref_->size() - row_cursor_;
  const size_t batch_size = std::min(remaining, batch_cap);
  const size_t ncols = output_types_.size();
  size_t cells_eval = 0;

  for (size_t out_row = 0; out_row < batch_size; ++out_row) {
    const auto& row_exprs = (*rows_ref_)[row_cursor_ + out_row];
    if (row_exprs.size() != ncols) {
      Close();
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "PhysicalValues::GetData: row expression arity mismatch");
    }

    for (size_t c = 0; c < ncols; ++c) {
      if ((cells_eval++ % kCancelCheckCellStride) == 0 &&
          exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          Close();
          return st;
        }
      }

      const std::unique_ptr<PhysicalExpr>& cell = row_exprs[c];
      if (cell == nullptr) {
        Close();
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "PhysicalValues::GetData encountered null cell expression");
      }

      if (cell->kind == PhysicalExprKind::CONSTANT) {
        const Value& val =
            static_cast<const PhysicalConstantExpr&>(*cell).value;
        chunk->data(c).SetValue(out_row, val);
      } else {
        // Lazily initialize reusable 1-row evaluation vectors on the first
        // non-constant cell so pure-constant `VALUES` allocate nothing here.
        if (eval_vecs_.empty()) {
          eval_vecs_.reserve(ncols);
          for (const LogicalType& t : output_types_) {
            eval_vecs_.emplace_back(t, 1);
          }
        }

        eval_vecs_[c].Reset(1);
        if (Status st = ExpressionExecutor::Evaluate(*cell, one_row_dummy_,
                                                     &eval_vecs_[c], exec_ctx_);
            !st.ok()) {
          Close();
          return st;
        }
        chunk->data(c).SetValue(out_row, eval_vecs_[c].GetValue(0));
      }
    }
  }

  row_cursor_ += batch_size;
  chunk->SetCardinality(batch_size);
  if (exec_ctx_ != nullptr && exec_ctx_->state.workload_budget != nullptr) {
    exec_ctx_->state.workload_budget->OnBatchCheckpoint(
        batch_size, /*spilled_now=*/false, &budget_last_clock_ns_,
        &budget_chunk_counter_);
  }
  return SourceResult::HAVE_MORE_OUTPUT;
}

}  // namespace rocksql
