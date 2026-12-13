// =============================================================================
// execution/operators/index_nested_loop_join.cpp — Streaming INLJ Probe Op
// =============================================================================
//
// Implements `IndexNestedLoopProbeOp`:
//   - Vectorized per-chunk evaluation of inner `PhysicalIndexScanSpec::ranges`
//     expressions referencing the outer input `DataChunk`.
//   - Per-outer-row probing against a single pre-initialized
//     `PhysicalIndexScan` via `ResetForResolvedRanges()` (zero inner
//     materialization, zero per-row schema setup overhead).
//   - Full support for `INNER`, `LEFT`, `SEMI` (first-match short-circuit),
//     `ANTI` (first-match short-circuit), `output_outer_first` orientation
//     (flipped `INNER` / flipped `RIGHT -> LEFT`), `inner_residual_filter`,
//     `residual_condition`, `HAVE_MORE_OUTPUT` fan-out pagination, cooperative
//     cancellation checks, live `EXPLAIN ANALYZE` `loops` telemetry, and
//     deterministic `Close()` iterator cleanup.
// =============================================================================

#include "execution/operators/join_operators.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"

namespace rocksql {

IndexNestedLoopProbeOp::IndexNestedLoopProbeOp(
    JoinType join_type, bool output_outer_first,
    std::vector<LogicalType> outer_types, std::vector<LogicalType> inner_types,
    std::vector<LogicalType> output_types,
    std::shared_ptr<const TableCatalogEntry> inner_table,
    PhysicalIndexScanSpec inner_spec,
    std::vector<uint32_t> inner_projected_cols,
    std::unique_ptr<PhysicalExpr> inner_residual_filter,
    std::unique_ptr<PhysicalExpr> residual_condition, const Transaction* txn,
    const ExecContext* exec_ctx, detail::PipelineTelemetryTable* telemetry,
    const PhysicalPlanNode* inner_plan_node,
    std::optional<ScanReadOptions> inner_read_opts_override,
    std::vector<RuntimeFilterProbeSpec> inner_rf_probes)
    : join_type_(join_type),
      output_outer_first_(output_outer_first),
      outer_types_(std::move(outer_types)),
      inner_types_(std::move(inner_types)),
      output_types_(std::move(output_types)),
      lookup_spec_(inner_spec.Clone()),
      inner_residual_filter_(std::move(inner_residual_filter)),
      residual_condition_(std::move(residual_condition)),
      inner_scan_(std::move(inner_table), std::move(inner_spec),
                  std::move(inner_projected_cols), txn, exec_ctx,
                  std::move(inner_rf_probes), telemetry, inner_plan_node,
                  /*max_batch_rows=*/0, /*preserve_order=*/false,
                  inner_read_opts_override),
      exec_ctx_(exec_ctx),
      telemetry_(telemetry),
      inner_plan_node_(inner_plan_node),
      range_exec_(exec_ctx),
      inner_filter_exec_(exec_ctx),
      residual_exec_(exec_ctx) {
  inner_chunk_.Initialize(inner_scan_.OutputTypes(), kStandardVectorSize);

  // Pre-size `chunk_range_vecs_` and register all range-bound expressions into
  // `range_exec_` ONCE (after `lookup_spec_` is initialized) so expression
  // states and output `Vector` buffers persist across all outer chunks.
  chunk_range_vecs_.reserve(lookup_spec_.ranges.size());
  for (const PhysicalIndexScanRange& rng : lookup_spec_.ranges) {
    EvaluatedRangeVectors ev;
    ev.is_point_lookup = rng.is_point_lookup;
    ev.eq_vecs.reserve(rng.eq_prefix_exprs.size());
    ev.eq_expr_indices.reserve(rng.eq_prefix_exprs.size());

    for (const auto& eq_expr : rng.eq_prefix_exprs) {
      if (eq_expr == nullptr) {
        range_exec_valid_ = false;
        break;
      }
      ev.eq_expr_indices.push_back(range_exec_.expression_count());
      range_exec_.AddExpression(*eq_expr);
      ev.eq_vecs.emplace_back(eq_expr->return_type, kStandardVectorSize);
    }

    if (range_exec_valid_ && rng.range_low.has_value()) {
      if (rng.range_low->expr == nullptr) {
        range_exec_valid_ = false;
      } else {
        ev.low_expr_idx = range_exec_.expression_count();
        range_exec_.AddExpression(*rng.range_low->expr);
        ev.low_vec.emplace(rng.range_low->expr->return_type,
                           kStandardVectorSize);
        ev.low_inclusive = rng.range_low->inclusive;
      }
    }

    if (range_exec_valid_ && rng.range_high.has_value()) {
      if (rng.range_high->expr == nullptr) {
        range_exec_valid_ = false;
      } else {
        ev.high_expr_idx = range_exec_.expression_count();
        range_exec_.AddExpression(*rng.range_high->expr);
        ev.high_vec.emplace(rng.range_high->expr->return_type,
                            kStandardVectorSize);
        ev.high_inclusive = rng.range_high->inclusive;
      }
    }

    chunk_range_vecs_.push_back(std::move(ev));
  }

  if (inner_residual_filter_ != nullptr) {
    inner_filter_exec_.AddExpression(*inner_residual_filter_);
  }

  if (residual_condition_ != nullptr) {
    residual_exec_.AddExpression(*residual_condition_);

    // `residual_condition_` always evaluates against `outer || inner`
    // uniformly across `INNER`, `LEFT`, `SEMI`, `ANTI` regardless of
    // `output_outer_first_`.
    std::vector<LogicalType> combined_types;
    combined_types.reserve(outer_types_.size() + inner_types_.size());
    combined_types.insert(combined_types.end(), outer_types_.begin(),
                          outer_types_.end());
    combined_types.insert(combined_types.end(), inner_types_.begin(),
                          inner_types_.end());
    residual_cand_chunk_.Initialize(combined_types, 1);
  }
}

IndexNestedLoopProbeOp::~IndexNestedLoopProbeOp() {
  Close();
}

void IndexNestedLoopProbeOp::ReleaseChunkRangeRefs() noexcept {
  for (EvaluatedRangeVectors& ev : chunk_range_vecs_) {
    for (Vector& v : ev.eq_vecs) {
      v.ReleaseSharedRef();
    }
    if (ev.low_vec.has_value()) {
      ev.low_vec->ReleaseSharedRef();
    }
    if (ev.high_vec.has_value()) {
      ev.high_vec->ReleaseSharedRef();
    }
  }
}

void IndexNestedLoopProbeOp::Close() noexcept {
  ReleaseChunkRangeRefs();
  inner_filter_vec_.ReleaseSharedRef();
  residual_out_.ReleaseSharedRef();
  inner_scan_.Close();
  has_active_input_ = false;
  probe_active_ = false;
  inner_scan_exhausted_ = false;
  outer_matched_ = false;
  inner_row_cursor_ = 0;
  bka_outer_to_inner_.clear();
  inner_chunk_.Reset();
}

Status IndexNestedLoopProbeOp::EvaluateChunkRanges(const DataChunk& input) {
  if (!range_exec_valid_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "IndexNestedLoopProbeOp: null range expression in lookup_spec");
  }

  for (EvaluatedRangeVectors& ev : chunk_range_vecs_) {
    for (size_t i = 0; i < ev.eq_vecs.size(); ++i) {
      if (Status st = range_exec_.EvaluateExpression(ev.eq_expr_indices[i],
                                                     input, &ev.eq_vecs[i]);
          !st.ok()) {
        ReleaseChunkRangeRefs();
        return st;
      }
    }

    if (ev.low_expr_idx.has_value() && ev.low_vec.has_value()) {
      if (Status st = range_exec_.EvaluateExpression(*ev.low_expr_idx, input,
                                                     &*ev.low_vec);
          !st.ok()) {
        ReleaseChunkRangeRefs();
        return st;
      }
    }

    if (ev.high_expr_idx.has_value() && ev.high_vec.has_value()) {
      if (Status st = range_exec_.EvaluateExpression(*ev.high_expr_idx, input,
                                                     &*ev.high_vec);
          !st.ok()) {
        ReleaseChunkRangeRefs();
        return st;
      }
    }
  }

  return Status::Ok();
}

std::vector<PhysicalIndexScan::ResolvedRange>
IndexNestedLoopProbeOp::SliceRowRanges(size_t outer_row) const {
  std::vector<PhysicalIndexScan::ResolvedRange> out;
  out.reserve(chunk_range_vecs_.size());

  for (const EvaluatedRangeVectors& ev : chunk_range_vecs_) {
    PhysicalIndexScan::ResolvedRange rr;
    rr.is_point_lookup = ev.is_point_lookup;
    rr.eq_prefix.reserve(ev.eq_vecs.size());

    bool has_null = false;
    for (const Vector& v : ev.eq_vecs) {
      Value val = v.GetValue(outer_row);
      if (val.IsNull()) {
        has_null = true;
        break;
      }
      rr.eq_prefix.push_back(std::move(val));
    }
    if (has_null) {
      continue;
    }

    if (ev.low_vec.has_value()) {
      Value val = ev.low_vec->GetValue(outer_row);
      if (val.IsNull()) {
        continue;
      }
      rr.range_low = PhysicalIndexScan::ResolvedRangeBound{std::move(val),
                                                           ev.low_inclusive};
    }

    if (ev.high_vec.has_value()) {
      Value val = ev.high_vec->GetValue(outer_row);
      if (val.IsNull()) {
        continue;
      }
      rr.range_high = PhysicalIndexScan::ResolvedRangeBound{std::move(val),
                                                            ev.high_inclusive};
    }

    out.push_back(std::move(rr));
  }

  return out;
}

Status IndexNestedLoopProbeOp::EvaluateInnerFilter() {
  const size_t n = inner_chunk_.size();
  inner_filter_passed_.assign(n, 1u);
  if (inner_residual_filter_ == nullptr || n == 0) {
    return Status::Ok();
  }

  if (Status st = inner_filter_exec_.EvaluateExpression(0, inner_chunk_,
                                                        &inner_filter_vec_);
      !st.ok()) {
    inner_filter_vec_.ReleaseSharedRef();
    return st;
  }

  for (size_t i = 0; i < n; ++i) {
    const Value v = inner_filter_vec_.GetValue(i);
    inner_filter_passed_[i] =
        (!v.IsNull() && v.Type().id == TypeId::BOOLEAN && v.GetBool()) ? 1u
                                                                       : 0u;
  }
  inner_filter_vec_.ReleaseSharedRef();
  return Status::Ok();
}

Result<bool> IndexNestedLoopProbeOp::EvaluateJoinResidual(
    const DataChunk& outer_chunk, size_t outer_row, size_t inner_row) {
  if (residual_condition_ == nullptr) {
    return true;
  }

  residual_cand_chunk_.Reset();
  const size_t outer_cols = outer_types_.size();
  for (size_t c = 0; c < outer_cols; ++c) {
    residual_cand_chunk_.data(c).SetValue(
        0, outer_chunk.data(c).GetValue(outer_row));
  }
  for (size_t c = 0; c < inner_types_.size(); ++c) {
    residual_cand_chunk_.data(outer_cols + c)
        .SetValue(0, inner_chunk_.data(c).GetValue(inner_row));
  }
  residual_cand_chunk_.SetCardinality(1);

  if (Status st = residual_exec_.EvaluateExpression(0, residual_cand_chunk_,
                                                    &residual_out_);
      !st.ok()) {
    residual_out_.ReleaseSharedRef();
    return st;
  }

  const Value v = residual_out_.GetValue(0);
  residual_out_.ReleaseSharedRef();
  return !v.IsNull() && v.Type().id == TypeId::BOOLEAN && v.GetBool();
}

void IndexNestedLoopProbeOp::AppendMatchedRow(const DataChunk& outer_chunk,
                                              size_t outer_row,
                                              size_t inner_row,
                                              DataChunk* output,
                                              size_t out_row) const {
  const size_t outer_cols = outer_types_.size();
  if (join_type_ == JoinType::SEMI || join_type_ == JoinType::ANTI) {
    for (size_t c = 0; c < outer_cols; ++c) {
      output->data(c).SetValue(out_row,
                               outer_chunk.data(c).GetValue(outer_row));
    }
    return;
  }

  const size_t inner_cols = inner_types_.size();
  if (output_outer_first_) {
    for (size_t c = 0; c < outer_cols; ++c) {
      output->data(c).SetValue(out_row,
                               outer_chunk.data(c).GetValue(outer_row));
    }
    for (size_t c = 0; c < inner_cols; ++c) {
      output->data(outer_cols + c)
          .SetValue(out_row, inner_chunk_.data(c).GetValue(inner_row));
    }
  } else {
    for (size_t c = 0; c < inner_cols; ++c) {
      output->data(c).SetValue(out_row,
                               inner_chunk_.data(c).GetValue(inner_row));
    }
    for (size_t c = 0; c < outer_cols; ++c) {
      output->data(inner_cols + c)
          .SetValue(out_row, outer_chunk.data(c).GetValue(outer_row));
    }
  }
}

void IndexNestedLoopProbeOp::AppendUnmatchedOuterRow(
    const DataChunk& outer_chunk, size_t outer_row, DataChunk* output,
    size_t out_row) const {
  const size_t outer_cols = outer_types_.size();
  if (join_type_ == JoinType::ANTI) {
    for (size_t c = 0; c < outer_cols; ++c) {
      output->data(c).SetValue(out_row,
                               outer_chunk.data(c).GetValue(outer_row));
    }
    return;
  }

  const size_t inner_cols = inner_types_.size();
  if (output_outer_first_) {
    for (size_t c = 0; c < outer_cols; ++c) {
      output->data(c).SetValue(out_row,
                               outer_chunk.data(c).GetValue(outer_row));
    }
    for (size_t c = 0; c < inner_cols; ++c) {
      output->data(outer_cols + c).SetNull(out_row);
    }
  } else {
    for (size_t c = 0; c < inner_cols; ++c) {
      output->data(c).SetNull(out_row);
    }
    for (size_t c = 0; c < outer_cols; ++c) {
      output->data(inner_cols + c)
          .SetValue(out_row, outer_chunk.data(c).GetValue(outer_row));
    }
  }
}

Result<OperatorResult> IndexNestedLoopProbeOp::Execute(const DataChunk& input,
                                                       DataChunk* output) {
  if (output == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "IndexNestedLoopProbeOp::Execute called with null output chunk");
  }

  output->Reset();
  if (input.size() == 0) {
    return OperatorResult::NEED_MORE_INPUT;
  }

  // ---------------------------------------------------------------------------
  // Chunk-Level Batched Key Access (`BKA-INLJ`) Fast Path
  // ---------------------------------------------------------------------------
  // When the inner lookup is a single-range full-key unique point lookup (PK
  // without hidden `_rowid`, or unique secondary index), batch all outer probe
  // keys in `input` through ONE `PhysicalIndexScan::BatchPointLookup()` call
  // (deduplicated + sorted MVCC `MultiGet`) and ONE vectorized
  // `EvaluateInnerFilter()` pass, preserving exact `EXPLAIN ANALYZE` `loops`
  // and `actual_rows` parity and clean `HAVE_MORE_OUTPUT` re-entry when
  // `output->capacity() < input.size()`.
  if (inner_scan_.IsSinglePointLookupSpec() &&
      input.size() <= inner_chunk_.capacity()) {
    if (!has_active_input_) {
      if (Status st = EvaluateChunkRanges(input); !st.ok()) {
        return st;
      }

      if (exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          Close();
          return st;
        }
      }

      uint64_t total_hits = 0;
      Status lookup_st = Status::Ok();
      if (telemetry_ != nullptr && inner_plan_node_ != nullptr) {
        telemetry_->IncrementLoops(inner_plan_node_,
                                   static_cast<uint64_t>(input.size()));
        const auto t0 = std::chrono::steady_clock::now();
        lookup_st = inner_scan_.BatchPointLookup(
            chunk_range_vecs_[0].eq_vecs, input.size(), &inner_chunk_,
            &bka_outer_to_inner_, &total_hits);
        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        telemetry_->AddStats(inner_plan_node_, lookup_st.ok() ? total_hits : 0,
                             ms);
      } else {
        lookup_st = inner_scan_.BatchPointLookup(
            chunk_range_vecs_[0].eq_vecs, input.size(), &inner_chunk_,
            &bka_outer_to_inner_, &total_hits);
      }

      if (!lookup_st.ok()) {
        Close();
        return lookup_st;
      }

      if (Status st = EvaluateInnerFilter(); !st.ok()) {
        Close();
        return st;
      }

      has_active_input_ = true;
      outer_cursor_ = 0;
    }

    const size_t out_cap = std::min(output->capacity(), kStandardVectorSize);
    size_t out_count = 0;

    while (outer_cursor_ < input.size() && out_count < out_cap) {
      const uint32_t ir = bka_outer_to_inner_[outer_cursor_];
      bool matched =
          (ir != PhysicalIndexScan::kNoMatch) &&
          (ir >= inner_filter_passed_.size() || inner_filter_passed_[ir] != 0);

      if (matched && residual_condition_ != nullptr) {
        auto res_ok = EvaluateJoinResidual(input, outer_cursor_, ir);
        if (!res_ok.ok()) {
          Close();
          return res_ok.status();
        }
        matched = res_ok.value();
      }

      switch (join_type_) {
        case JoinType::INNER:
          if (matched) {
            AppendMatchedRow(input, outer_cursor_, ir, output, out_count++);
          }
          break;
        case JoinType::LEFT:
          if (matched) {
            AppendMatchedRow(input, outer_cursor_, ir, output, out_count++);
          } else {
            AppendUnmatchedOuterRow(input, outer_cursor_, output, out_count++);
          }
          break;
        case JoinType::SEMI:
          if (matched) {
            AppendMatchedRow(input, outer_cursor_, ir, output, out_count++);
          }
          break;
        case JoinType::ANTI:
          if (!matched) {
            AppendUnmatchedOuterRow(input, outer_cursor_, output, out_count++);
          }
          break;
        default:
          Close();
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "IndexNestedLoopProbeOp: unsupported join type in BKA path");
      }

      ++outer_cursor_;
    }

    output->SetCardinality(out_count);
    if (outer_cursor_ < input.size()) {
      return OperatorResult::HAVE_MORE_OUTPUT;
    }

    // Outer chunk completed: drop any shallow shared references into `input`
    // so upstream `source_chunk.Reset()` reuses its buffers without CoW copy.
    ReleaseChunkRangeRefs();
    has_active_input_ = false;
    return OperatorResult::NEED_MORE_INPUT;
  }

  // ---------------------------------------------------------------------------
  // General Per-Outer-Row Probe Path (Range / Non-Unique / Multi-Range INLJ)
  // ---------------------------------------------------------------------------
  if (!has_active_input_) {
    if (Status st = EvaluateChunkRanges(input); !st.ok()) {
      return st;
    }
    has_active_input_ = true;
    outer_cursor_ = 0;
    probe_active_ = false;
    inner_scan_exhausted_ = false;
    outer_matched_ = false;
    inner_row_cursor_ = 0;
    inner_chunk_.Reset();
  }

  size_t out_count = 0;
  while (outer_cursor_ < input.size() && out_count < kStandardVectorSize) {
    if (!probe_active_) {
      // Cooperative cancellation check every 64 outer probes so long OLTP
      // INLJ loops respect `statement_timeout` and `pg_cancel_backend`.
      if (exec_ctx_ != nullptr && (outer_cursor_ & 63u) == 0u) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          Close();
          return st;
        }
      }

      if (telemetry_ != nullptr && inner_plan_node_ != nullptr) {
        telemetry_->IncrementLoops(inner_plan_node_);
      }

      std::vector<PhysicalIndexScan::ResolvedRange> row_ranges =
          SliceRowRanges(outer_cursor_);
      inner_scan_.ResetForResolvedRanges(std::move(row_ranges));
      probe_active_ = true;
      inner_scan_exhausted_ = false;
      outer_matched_ = false;
      inner_row_cursor_ = 0;
      inner_chunk_.Reset();
    }

    // Drain matching inner rows for `outer_cursor_` until either the output
    // batch fills (`kStandardVectorSize`), the inner probe short-circuits
    // (`SEMI`/`ANTI`), or `inner_scan_` exhausts.
    while (probe_active_ && out_count < kStandardVectorSize) {
      if (inner_row_cursor_ >= inner_chunk_.size()) {
        if (inner_scan_exhausted_) {
          break;
        }

        inner_chunk_.Reset();
        Result<SourceResult> scan_res = SourceResult::FINISHED;
        if (telemetry_ != nullptr && inner_plan_node_ != nullptr) {
          const auto t0 = std::chrono::steady_clock::now();
          scan_res = inner_scan_.GetData(&inner_chunk_);
          const auto t1 = std::chrono::steady_clock::now();
          const double ms =
              std::chrono::duration<double, std::milli>(t1 - t0).count();
          const uint64_t rows =
              scan_res.ok() ? static_cast<uint64_t>(inner_chunk_.size()) : 0;
          telemetry_->AddStats(inner_plan_node_, rows, ms);
        } else {
          scan_res = inner_scan_.GetData(&inner_chunk_);
        }

        if (!scan_res.ok()) {
          Close();
          return scan_res.status();
        }

        if (scan_res.value() == SourceResult::FINISHED) {
          inner_scan_exhausted_ = true;
          if (inner_chunk_.size() == 0) {
            break;
          }
        }

        if (Status st = EvaluateInnerFilter(); !st.ok()) {
          Close();
          return st;
        }
        inner_row_cursor_ = 0;
      }

      while (inner_row_cursor_ < inner_chunk_.size() &&
             out_count < kStandardVectorSize) {
        const size_t ir = inner_row_cursor_++;
        if (ir < inner_filter_passed_.size() && inner_filter_passed_[ir] == 0) {
          continue;
        }

        if (residual_condition_ != nullptr) {
          auto res_ok = EvaluateJoinResidual(input, outer_cursor_, ir);
          if (!res_ok.ok()) {
            Close();
            return res_ok.status();
          }
          if (!res_ok.value()) {
            continue;
          }
        }

        outer_matched_ = true;
        if (join_type_ == JoinType::SEMI) {
          AppendMatchedRow(input, outer_cursor_, ir, output, out_count++);
          inner_scan_.Close();
          probe_active_ = false;
          ++outer_cursor_;
          break;
        }
        if (join_type_ == JoinType::ANTI) {
          inner_scan_.Close();
          probe_active_ = false;
          ++outer_cursor_;
          break;
        }

        AppendMatchedRow(input, outer_cursor_, ir, output, out_count++);
      }
    }

    // If this outer row finished probing without short-circuiting, emit its
    // unmatched tuple for `LEFT`/`ANTI` (preserving cursor if output is full).
    if (probe_active_ && inner_scan_exhausted_ &&
        inner_row_cursor_ >= inner_chunk_.size()) {
      const bool needs_unmatched_emit =
          !outer_matched_ &&
          (join_type_ == JoinType::LEFT || join_type_ == JoinType::ANTI);
      if (needs_unmatched_emit && out_count >= kStandardVectorSize) {
        break;
      }

      if (needs_unmatched_emit) {
        AppendUnmatchedOuterRow(input, outer_cursor_, output, out_count++);
      }

      inner_scan_.Close();
      probe_active_ = false;
      ++outer_cursor_;
    }
  }

  output->SetCardinality(out_count);

  if (outer_cursor_ < input.size() || probe_active_) {
    return OperatorResult::HAVE_MORE_OUTPUT;
  }

  // Outer chunk completed: drop any shallow shared references into `input`
  // before returning `NEED_MORE_INPUT`.
  ReleaseChunkRangeRefs();
  has_active_input_ = false;
  inner_scan_.Close();
  return OperatorResult::NEED_MORE_INPUT;
}

}  // namespace rocksql
