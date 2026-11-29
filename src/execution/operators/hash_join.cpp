// =============================================================================
// execution/operators/hash_join.cpp — Vectorized Hash Join Operators
// =============================================================================
//
// Implements `PhysicalHashJoin` via cooperating push-pipeline components over
// shared `HashJoinState`:
//
//   1. `HashJoinBuildSink` (`children[0]` Build pipeline):
//      Evaluates `build_keys`, skips rows with any NULL key from entering
//      `buckets` (since SQL `NULL = NULL` evaluates to UNKNOWN, never TRUE),
//      retaining them in `build_rows` only when `build_outer == true` so they
//      still emit NULL-padded on the unmatched outer pass.
//
//   2. `HashJoinProbeOp` (inline streaming probe for `INNER` / `RIGHT` in
//      `(Build, Probe)` orientation) and `HashJoinProbeSink` (probe collector
//      when `build_outer == true`):
//      Evaluates `probe_keys`, probes `buckets`, optionally evaluates
//      `residual_condition` against candidate pairs in `PhysicalHashJoinNode::
//      schema` order (`build || probe` when `output_build_first == true`,
//      `probe || build` when `false`), marks matched build/probe flags ONLY for
//      pairs passing BOTH equi-keys and `residual_condition`, and streams
//      batches up to `kStandardVectorSize` using `OperatorResult::HAVE_MORE_OUTPUT`.
//
//   3. `HashJoinUnmatchedSource` (when `build_outer == true`):
//      Drains probe-phase output chunks first, then streams every build row
//      whose `build_matched` flag remained 0 padded with NULL probe columns so
//      downstream operators (`Projection`, `Filter`, `HashAgg`, `Sort`,
//      `Limit`, `Distinct`, or parent joins) process one unified stream.
// =============================================================================

#include "execution/analytics_operators.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {
namespace {

Status EvaluateKeyExpressions(
    const std::vector<std::unique_ptr<BoundExpr>>& keys, const DataChunk& chunk,
    std::vector<Vector>* out_vecs, const ExecContext* ctx) {
  out_vecs->clear();
  out_vecs->reserve(keys.size());
  const size_t row_count = chunk.size();

  for (const auto& key_expr : keys) {
    if (key_expr == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "HashJoin encountered null join key expression");
    }
    out_vecs->emplace_back(key_expr->return_type, row_count);
    if (Status st = ExpressionExecutor::Evaluate(*key_expr, chunk,
                                                 &out_vecs->back(), ctx);
        !st.ok()) {
      return st;
    }
  }
  return Status::Ok();
}

bool RowHasNullKey(const std::vector<Vector>& key_vecs,
                   size_t row_idx) noexcept {
  for (const Vector& kv : key_vecs) {
    if (kv.IsNull(row_idx)) {
      return true;
    }
  }
  return false;
}

}  // namespace

// -----------------------------------------------------------------------------
// HashJoinBuildSink
// -----------------------------------------------------------------------------

HashJoinBuildSink::HashJoinBuildSink(
    std::shared_ptr<HashJoinState> state,
    std::vector<std::unique_ptr<BoundExpr>> build_keys,
    const ExecContext* exec_ctx)
    : state_(std::move(state)),
      build_keys_(std::move(build_keys)),
      exec_ctx_(exec_ctx) {}

Result<SinkResult> HashJoinBuildSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashJoinBuildSink::Consume called with null state");
  }

  if (chunk.column_count() != state_->build_types.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashJoinBuildSink::Consume: chunk column count mismatch");
  }

  const size_t row_count = chunk.size();
  if (row_count == 0) {
    return SinkResult::NEED_MORE_INPUT;
  }

  std::vector<Vector> key_vecs;
  if (Status st = EvaluateKeyExpressions(build_keys_, chunk, &key_vecs,
                                         exec_ctx_);
      !st.ok()) {
    return st;
  }

  std::string key_buf;
  for (size_t r = 0; r < row_count; ++r) {
    const bool has_null = RowHasNullKey(key_vecs, r);

    if (has_null) {
      // NULL join keys never match any probe row under SQL equi-join rules.
      // Retain them ONLY when the build side itself is outer-preserved.
      if (state_->build_outer) {
        state_->build_rows.push_back(
            ExtractChunkRow(chunk, r, state_->build_types));
        state_->build_matched.push_back(0);
      }
      continue;
    }

    const size_t row_idx = state_->build_rows.size();
    state_->build_rows.push_back(
        ExtractChunkRow(chunk, r, state_->build_types));
    if (state_->build_outer) {
      state_->build_matched.push_back(0);
    }

    EncodeVectorTupleKey(key_vecs, r, &key_buf);
    state_->buckets[key_buf].push_back(row_idx);
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status HashJoinBuildSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashJoinBuildSink::Finalize called with null state");
  }

  state_->build_finalized = true;
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// HashJoinProbeOp
// -----------------------------------------------------------------------------

HashJoinProbeOp::HashJoinProbeOp(
    std::shared_ptr<HashJoinState> state,
    std::vector<std::unique_ptr<BoundExpr>> probe_keys,
    std::unique_ptr<BoundExpr> residual_condition,
    const ExecContext* exec_ctx)
    : state_(std::move(state)),
      probe_keys_(std::move(probe_keys)),
      residual_condition_(std::move(residual_condition)),
      exec_ctx_(exec_ctx) {
  if (state_ != nullptr && residual_condition_ != nullptr) {
    if (state_->join_type == JoinType::SEMI ||
        state_->join_type == JoinType::ANTI) {
      // SEMI/ANTI `output_types` holds `probe_types` ONLY, whereas
      // `residual_condition_` evaluates against `[probe_cols..., build_cols...]`.
      std::vector<LogicalType> cand_types;
      cand_types.reserve(state_->probe_types.size() +
                         state_->build_types.size());
      cand_types.insert(cand_types.end(), state_->probe_types.begin(),
                        state_->probe_types.end());
      cand_types.insert(cand_types.end(), state_->build_types.begin(),
                        state_->build_types.end());
      cand_chunk_.Initialize(cand_types, kStandardVectorSize);
    } else {
      cand_chunk_.Initialize(state_->output_types, kStandardVectorSize);
    }
  }
}

void HashJoinProbeOp::ResetInputCursor() noexcept {
  has_active_input_ = false;
  probe_cursor_ = 0;
  bucket_pos_ = 0;
  probe_buckets_.clear();
  probe_matched_.clear();
}

Result<OperatorResult> HashJoinProbeOp::ExecuteSemiAnti(const DataChunk& input,
                                                        DataChunk* output) {
  const size_t input_count = input.size();
  const bool is_semi = (state_->join_type == JoinType::SEMI);

  std::vector<Vector> key_vecs;
  if (Status st =
          EvaluateKeyExpressions(probe_keys_, input, &key_vecs, exec_ctx_);
      !st.ok()) {
    return st;
  }

  // Fast path without residual predicate: O(1) bucket presence check per probe
  // row, emitting each qualifying probe row at most once (ignoring build
  // duplicates). NULL probe keys never match (`SEMI` skips; `ANTI` emits).
  if (residual_condition_ == nullptr) {
    std::string key_buf;
    size_t out_row = 0;

    for (size_t r = 0; r < input_count; ++r) {
      bool has_match = false;
      if (!RowHasNullKey(key_vecs, r) && !state_->buckets.empty()) {
        EncodeVectorTupleKey(key_vecs, r, &key_buf);
        auto it = state_->buckets.find(key_buf);
        has_match = (it != state_->buckets.end() && !it->second.empty());
      }

      const bool emit = is_semi ? has_match : !has_match;
      if (emit) {
        CopyChunkRowToChunk(input, r, output, out_row, 0);
        ++out_row;
      }
    }

    output->SetCardinality(out_row);
    ResetInputCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  // Residual-filter path: resolve each probe row's candidate build bucket,
  // then evaluate `(probe_row, build_row)` candidates in bounded
  // `kStandardVectorSize` rounds against `cand_chunk_` (`probe || build`)
  // until each probe row finds a qualifying match or exhausts its bucket.
  const size_t probe_cols = state_->probe_types.size();
  std::vector<const std::vector<size_t>*> buckets(input_count, nullptr);
  if (!state_->buckets.empty()) {
    std::string key_buf;
    for (size_t r = 0; r < input_count; ++r) {
      if (RowHasNullKey(key_vecs, r)) {
        continue;
      }
      EncodeVectorTupleKey(key_vecs, r, &key_buf);
      auto it = state_->buckets.find(key_buf);
      if (it != state_->buckets.end()) {
        buckets[r] = &it->second;
      }
    }
  }

  std::vector<uint8_t> matched(input_count, 0);
  size_t p_cursor = 0;
  size_t b_pos = 0;

  while (p_cursor < input_count) {
    cand_build_indices_.clear();
    cand_probe_rows_.clear();

    while (p_cursor < input_count &&
           cand_build_indices_.size() < kStandardVectorSize) {
      if (matched[p_cursor] != 0 || buckets[p_cursor] == nullptr ||
          buckets[p_cursor]->empty()) {
        ++p_cursor;
        b_pos = 0;
        continue;
      }

      const std::vector<size_t>& bucket = *buckets[p_cursor];
      const size_t avail = bucket.size() - b_pos;
      const size_t take =
          std::min(avail, kStandardVectorSize - cand_build_indices_.size());
      for (size_t i = 0; i < take; ++i) {
        cand_build_indices_.push_back(bucket[b_pos + i]);
        cand_probe_rows_.push_back(p_cursor);
      }
      b_pos += take;

      if (b_pos == bucket.size()) {
        ++p_cursor;
        b_pos = 0;
      }
    }

    if (cand_build_indices_.empty()) {
      break;
    }

    cand_chunk_.Reset();
    const size_t cand_count = cand_build_indices_.size();
    for (size_t i = 0; i < cand_count; ++i) {
      CopyChunkRowToChunk(input, cand_probe_rows_[i], &cand_chunk_, i, 0);
      WriteRowValuesToChunk(state_->build_rows[cand_build_indices_[i]],
                            &cand_chunk_, i, probe_cols);
    }
    cand_chunk_.SetCardinality(cand_count);

    SelectionVector sel;
    auto sel_res = ExpressionExecutor::Select(*residual_condition_, cand_chunk_,
                                              &sel, exec_ctx_);
    if (!sel_res.ok()) {
      ResetInputCursor();
      return sel_res.status();
    }

    const size_t matched_count = sel_res.value();
    for (size_t i = 0; i < matched_count; ++i) {
      matched[cand_probe_rows_[sel.indices[i]]] = 1;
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

Result<OperatorResult> HashJoinProbeOp::Execute(const DataChunk& input,
                                                DataChunk* output) {
  if (output == nullptr || state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashJoinProbeOp::Execute called with null output or state");
  }

  if (!state_->build_finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashJoinProbeOp::Execute called before build phase finalized");
  }

  if (input.column_count() != state_->probe_types.size() ||
      output->column_count() != state_->output_types.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashJoinProbeOp::Execute: input/output column count mismatch");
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

  const size_t build_cols = state_->build_types.size();
  const size_t probe_cols = state_->probe_types.size();
  const size_t build_offset = state_->output_build_first ? 0 : probe_cols;
  const size_t probe_offset = state_->output_build_first ? build_cols : 0;

  // On the first invocation for a new incoming probe batch, evaluate all probe
  // join keys once and resolve each row's matching build bucket pointer.
  if (!has_active_input_) {
    std::vector<Vector> key_vecs;
    if (Status st = EvaluateKeyExpressions(probe_keys_, input, &key_vecs,
                                           exec_ctx_);
        !st.ok()) {
      return st;
    }

    probe_buckets_.assign(input_count, nullptr);
    probe_matched_.assign(input_count, 0);

    if (!state_->buckets.empty()) {
      std::string key_buf;
      for (size_t r = 0; r < input_count; ++r) {
        if (RowHasNullKey(key_vecs, r)) {
          continue;
        }
        EncodeVectorTupleKey(key_vecs, r, &key_buf);
        auto it = state_->buckets.find(key_buf);
        if (it != state_->buckets.end()) {
          probe_buckets_[r] = &it->second;
        }
      }
    }

    probe_cursor_ = 0;
    bucket_pos_ = 0;
    has_active_input_ = true;
  }

  // Pump candidate batches of at most `kStandardVectorSize` rows until either we
  // produce >= 1 output row or the entire `input` batch is exhausted. Note that
  // each round satisfies `matched_rows + unmatched_rows <= kStandardVectorSize`
  // because every probe row in `finished_cand_probes_` consumed at least 1
  // candidate slot in the same round.
  size_t out_row = 0;
  while (probe_cursor_ < input_count) {
    cand_build_indices_.clear();
    cand_probe_rows_.clear();
    direct_unmatched_probes_.clear();
    finished_cand_probes_.clear();

    size_t budget_used = 0;
    while (probe_cursor_ < input_count && budget_used < kStandardVectorSize) {
      const std::vector<size_t>* bucket = probe_buckets_[probe_cursor_];
      if (bucket == nullptr || bucket->empty()) {
        if (state_->probe_outer) {
          direct_unmatched_probes_.push_back(probe_cursor_);
          ++budget_used;
        }
        ++probe_cursor_;
        bucket_pos_ = 0;
        continue;
      }

      const size_t avail = bucket->size() - bucket_pos_;
      const size_t take = std::min(avail, kStandardVectorSize - budget_used);
      for (size_t i = 0; i < take; ++i) {
        cand_build_indices_.push_back((*bucket)[bucket_pos_ + i]);
        cand_probe_rows_.push_back(probe_cursor_);
      }
      bucket_pos_ += take;
      budget_used += take;

      if (bucket_pos_ == bucket->size()) {
        if (state_->probe_outer) {
          finished_cand_probes_.push_back(probe_cursor_);
        }
        ++probe_cursor_;
        bucket_pos_ = 0;
      }
    }

    out_row = 0;

    if (residual_condition_ == nullptr) {
      for (size_t i = 0; i < cand_build_indices_.size(); ++i) {
        const size_t b_idx = cand_build_indices_[i];
        const size_t p_row = cand_probe_rows_[i];
        if (state_->build_outer) {
          state_->build_matched[b_idx] = 1;
        }
        WriteRowValuesToChunk(state_->build_rows[b_idx], output, out_row,
                              build_offset);
        CopyChunkRowToChunk(input, p_row, output, out_row, probe_offset);
        ++out_row;
      }

      for (size_t p_row : direct_unmatched_probes_) {
        NullPadChunkCols(output, out_row, build_offset, build_cols);
        CopyChunkRowToChunk(input, p_row, output, out_row, probe_offset);
        ++out_row;
      }
    } else {
      if (!cand_build_indices_.empty()) {
        cand_chunk_.Reset();
        const size_t cand_count = cand_build_indices_.size();
        for (size_t i = 0; i < cand_count; ++i) {
          WriteRowValuesToChunk(state_->build_rows[cand_build_indices_[i]],
                                &cand_chunk_, i, build_offset);
          CopyChunkRowToChunk(input, cand_probe_rows_[i], &cand_chunk_, i,
                              probe_offset);
        }
        cand_chunk_.SetCardinality(cand_count);

        SelectionVector sel;
        auto sel_res = ExpressionExecutor::Select(*residual_condition_,
                                                  cand_chunk_, &sel, exec_ctx_);
        if (!sel_res.ok()) {
          ResetInputCursor();
          return sel_res.status();
        }

        // Only pairs that satisfy BOTH equi-keys and `residual_condition`
        // mark `probe_matched_` and `build_matched` as true matches.
        const size_t matched_count = sel_res.value();
        for (size_t i = 0; i < matched_count; ++i) {
          const uint32_t cand_idx = sel.indices[i];
          const size_t b_idx = cand_build_indices_[cand_idx];
          const size_t p_row = cand_probe_rows_[cand_idx];
          probe_matched_[p_row] = 1;
          if (state_->build_outer) {
            state_->build_matched[b_idx] = 1;
          }
          CopyChunkRowToChunk(cand_chunk_, cand_idx, output, out_row, 0);
          ++out_row;
        }
      }

      for (size_t p_row : finished_cand_probes_) {
        if (probe_matched_[p_row] == 0) {
          NullPadChunkCols(output, out_row, build_offset, build_cols);
          CopyChunkRowToChunk(input, p_row, output, out_row, probe_offset);
          ++out_row;
        }
      }

      for (size_t p_row : direct_unmatched_probes_) {
        NullPadChunkCols(output, out_row, build_offset, build_cols);
        CopyChunkRowToChunk(input, p_row, output, out_row, probe_offset);
        ++out_row;
      }
    }

    output->SetCardinality(out_row);
    if (out_row > 0) {
      break;
    }
  }

  if (probe_cursor_ < input_count) {
    return OperatorResult::HAVE_MORE_OUTPUT;
  }

  ResetInputCursor();
  return OperatorResult::NEED_MORE_INPUT;
}

// -----------------------------------------------------------------------------
// HashJoinProbeSink
// -----------------------------------------------------------------------------

HashJoinProbeSink::HashJoinProbeSink(
    std::shared_ptr<HashJoinState> state,
    std::vector<std::unique_ptr<BoundExpr>> probe_keys,
    std::unique_ptr<BoundExpr> residual_condition,
    const ExecContext* exec_ctx)
    : state_(state),
      probe_op_(std::move(state), std::move(probe_keys),
                std::move(residual_condition), exec_ctx) {}

Result<SinkResult> HashJoinProbeSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashJoinProbeSink::Consume called with null state");
  }

  if (Status st = CollectProbeOperatorChunks(
          &probe_op_, chunk, state_->output_types, &state_->probe_output_chunks);
      !st.ok()) {
    return st;
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status HashJoinProbeSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashJoinProbeSink::Finalize called with null state");
  }

  // Release hash bucket index memory before the unmatched build scan begins.
  std::unordered_map<std::string, std::vector<size_t>>{}.swap(state_->buckets);
  state_->probe_finalized = true;
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// HashJoinUnmatchedSource
// -----------------------------------------------------------------------------

HashJoinUnmatchedSource::HashJoinUnmatchedSource(
    std::shared_ptr<HashJoinState> state, std::vector<LogicalType> output_types)
    : state_(std::move(state)), output_types_(std::move(output_types)) {}

Result<SourceResult> HashJoinUnmatchedSource::GetData(DataChunk* chunk) {
  if (chunk == nullptr || state_ == nullptr || !state_->build_finalized ||
      !state_->probe_finalized) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashJoinUnmatchedSource::GetData called with unfinalized state");
  }

  if (chunk->column_count() != output_types_.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashJoinUnmatchedSource::GetData: chunk column count mismatch");
  }

  chunk->Reset();

  // Phase 1: stream all probe-phase output chunks via zero-copy vector
  // references, releasing each chunk from `state_` as it drains.
  if (DrainBufferedDataChunk(&state_->probe_output_chunks, &probe_chunk_cursor_,
                             chunk)) {
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  // Phase 2: emit every build row not matched during probing (including
  // NULL-key build rows), padded with NULLs on all probe output columns.
  const size_t build_cols = state_->build_types.size();
  const size_t probe_cols = state_->probe_types.size();
  const size_t build_offset = state_->output_build_first ? 0 : probe_cols;
  const size_t probe_offset = state_->output_build_first ? build_cols : 0;

  size_t out_row = 0;
  while (build_cursor_ < state_->build_rows.size() &&
         out_row < kStandardVectorSize) {
    const size_t b_idx = build_cursor_++;
    if (state_->build_matched[b_idx] != 0) {
      continue;
    }

    WriteRowValuesToChunk(state_->build_rows[b_idx], chunk, out_row,
                          build_offset);
    NullPadChunkCols(chunk, out_row, probe_offset, probe_cols);
    ++out_row;
  }

  if (out_row == 0) {
    return SourceResult::FINISHED;
  }

  chunk->SetCardinality(out_row);
  return SourceResult::HAVE_MORE_OUTPUT;
}

}  // namespace rocksql
