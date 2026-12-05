// =============================================================================
// execution/operators/hash_join.cpp — Compact & Grace-Hash Spillable Hash Join
// =============================================================================
//
// Implements `PhysicalHashJoin` across all 6 join types (`INNER`, `LEFT`,
// `RIGHT`, `FULL`, `SEMI`, `ANTI`), both `output_build_first` orientations,
// and optional `residual_condition` predicates over shared `HashJoinState`:
//
//   1. In-Memory Fast Path:
//      - `HashJoinBuildSink` stores `[build_keys..., build_cols...]` in a
//        block-allocated `TupleDataCollection` indexed by `LinearProbingHashTable`
//        with flat FIFO `KeyBucket{head, tail}` + `next_in_chain` duplicate-key
//        chaining (zero `std::unordered_map<std::string, std::vector<size_t>>`
//        or `std::vector<Value>` allocations).
//      - `!build_outer` (`INNER`/`RIGHT`/`SEMI`/`ANTI`): streams directly
//        inline through `HashJoinProbeOp::Execute` with zero output buffering.
//      - `build_outer` (`LEFT`/`FULL`): probes in `HashJoinProbeSink` and
//        drains matched + unmatched build rows in `HashJoinUnmatchedSource`.
//
//   2. Spilled Grace Hash Join Path (`work_mem` / `max_query_memory_bytes`):
//      - `HashJoinBuildSink` transitions to 16 lazy build partitions (plus
//        `null_key_build_file` when `build_outer`) and frees all build RAM.
//      - `HashJoinProbeOp::Execute` partitions incoming probe tuples into 16
//        matching probe partitions (immediately emitting or spilling
//        guaranteed-unmatched NULL-key / empty-build-partition rows for
//        `RIGHT` / `FULL` / `ANTI` without redundant I/O).
//      - `HashJoinProbeOp::Drain()` (for `!build_outer`) and
//        `HashJoinUnmatchedSource::GetData()` (for `build_outer`) drive the
//        shared `HashJoinState::NextSpilledOutputChunk()` state machine one
//        partition pair at a time, with recursive skew splitting (`depth < 4`,
//        `build_ht.Size() > 1`), O(1)-RAM direct streaming for empty-probe /
//        empty-build partitions, immediate partition unlinking, and
//        deterministic `Close()` / destructor cleanup.
// =============================================================================

#include "execution/operators/join_operators.hpp"
#include "execution/spill_partition_set.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "execution/expression_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "storage/row_codec.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = kSpillCancelCheckStride;

[[nodiscard]] constexpr uint64_t HashSeedForDepth(uint32_t depth) noexcept {
  return SpillHashSeedForDepth(depth);
}

[[nodiscard]] constexpr size_t PartitionOfHash(uint64_t hash) noexcept {
  return SpillPartitionOfHash(hash, HashJoinState::kNumPartitions);
}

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

// Returns true iff any key column `i` is NULL and NOT null-safe (`=`),
// disqualifying the row from hash matching. Null-safe keys (`IS NOT DISTINCT
// FROM`) participate in hashing and equality via `RowLayout` PG distinctness.
bool RowHasDisqualifiedNullKey(std::span<const Vector> key_vecs, size_t row_idx,
                               const std::vector<bool>& null_safe_keys) noexcept {
  for (size_t i = 0; i < key_vecs.size(); ++i) {
    if (i < null_safe_keys.size() && null_safe_keys[i]) {
      continue;
    }
    const Vector& kv = key_vecs[i];
    if (kv.type().id == TypeId::SQL_NULL || kv.IsNull(row_idx)) {
      return true;
    }
  }
  return false;
}

// Copies a single logical row from a span of source `Vector`s (`FLAT`,
// `CONSTANT`, or `DICTIONARY`) directly into `dst` starting at `dst_col_offset`
// with zero `Value` boxing.
void CopyVectorSpanRowToChunk(std::span<const Vector> src_vecs, size_t src_row,
                              DataChunk* dst, size_t dst_row,
                              size_t dst_col_offset) {
  for (size_t c = 0; c < src_vecs.size(); ++c) {
    const Vector& src = src_vecs[c];
    Vector& out = dst->data(dst_col_offset + c);
    if (src.type().id == TypeId::SQL_NULL || src.IsNull(src_row)) {
      out.SetNull(dst_row);
      continue;
    }

    switch (src.type().id) {
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        out.SetNull(dst_row);
        break;
      case TypeId::ARRAY:
      case TypeId::STRUCT:
        out.CopySlotFrom(dst_row, src, src_row);
        break;
      case TypeId::BOOLEAN:
        out.SetBool(dst_row, src.GetBool(src_row));
        break;
      case TypeId::INT4:
        out.SetInt4(dst_row, src.GetInt4(src_row));
        break;
      case TypeId::DATE:
        out.SetDate(dst_row, src.GetDate(src_row));
        break;
      case TypeId::INT8:
        out.SetInt8(dst_row, src.GetInt8(src_row));
        break;
      case TypeId::TIMESTAMP:
        out.SetTimestamp(dst_row, src.GetTimestamp(src_row));
        break;
      case TypeId::TIMESTAMPTZ:
        out.SetTimestampTz(dst_row, src.GetTimestampTz(src_row));
        break;
      case TypeId::FLOAT8:
        out.SetFloat8(dst_row, src.GetFloat8(src_row));
        break;
      case TypeId::NUMERIC:
        out.SetNumeric(dst_row, src.GetNumeric(src_row));
        break;
      case TypeId::INTERVAL:
        out.SetInterval(dst_row, src.GetInterval(src_row));
        break;
      case TypeId::UUID:
        out.SetUuid(dst_row, src.GetUuid(src_row));
        break;
      case TypeId::TEXT:
        out.SetText(dst_row, src.GetText(src_row));
        break;
      case TypeId::BYTEA:
        out.SetBytea(dst_row, src.GetBytea(src_row));
        break;
      case TypeId::JSONB:
        out.SetJsonb(dst_row, src.GetJsonb(src_row));
        break;
    }
  }
}

// Appends `row_id` into `state->build_ht` + `state->key_buckets` +
// `state->next_in_chain` in FIFO order for duplicate keys.
void LinkBuildRowInHt(HashJoinState* state, uint64_t row_id, uint64_t hash,
                      const uint8_t* row_ptr) {
  const size_t k = state->key_types.size();
  const RowLayout& build_layout = state->build_layout;

  uint64_t* bucket_idx_ptr = state->build_ht.Find(hash, [&](uint64_t b_idx) {
    const uint64_t head_id = state->key_buckets[static_cast<size_t>(b_idx)].head;
    return build_layout.EqualCompactRowRanges(
        state->build_tuples->RowPtr(head_id), row_ptr, 0, k);
  });

  if (bucket_idx_ptr != nullptr) {
    HashJoinState::KeyBucket& bucket =
        state->key_buckets[static_cast<size_t>(*bucket_idx_ptr)];
    state->next_in_chain[static_cast<size_t>(bucket.tail)] = row_id;
    bucket.tail = row_id;
  } else {
    const uint64_t new_bucket_idx =
        static_cast<uint64_t>(state->key_buckets.size());
    state->key_buckets.push_back(HashJoinState::KeyBucket{row_id, row_id});
    (void)state->build_ht.InsertUnique(hash, new_bucket_idx);
  }
}

// Checks whether a spilled build row has any disqualified NULL join key in
// `[0 .. num_keys)` (skipping `null_safe_keys[i] == true` columns).
bool CompactBuildRowHasDisqualifiedNullKey(
    const RowLayout& layout, const uint8_t* row_ptr, size_t num_keys,
    const std::vector<bool>& null_safe_keys) noexcept {
  for (size_t i = 0; i < num_keys; ++i) {
    if (i < null_safe_keys.size() && null_safe_keys[i]) {
      continue;
    }
    if (layout.types()[i].id == TypeId::SQL_NULL ||
        RowLayout::IsNull(row_ptr, i)) {
      return true;
    }
  }
  return false;
}

}  // namespace

// =============================================================================
// HashJoinState
// =============================================================================

HashJoinState::HashJoinState(const ExecContext* ctx,
                             detail::PipelineTelemetryTable* tel,
                             const PhysicalPlanNode* node)
    : tracker((ctx != nullptr) ? ctx->memory_manager : nullptr,
              (ctx != nullptr) ? ctx->work_mem_bytes : kDefaultWorkMemBytes),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      spill_dir((ctx != nullptr) ? ctx->spill_dir : std::string{}),
      build_ht(&tracker) {}

HashJoinState::~HashJoinState() noexcept { Cleanup(); }

void HashJoinState::InitLayouts(std::vector<LogicalType> key_col_types) {
  if (layouts_initialized) {
    return;
  }

  key_types = std::move(key_col_types);
  key_layout = RowLayout(key_types);

  std::vector<LogicalType> b_types;
  b_types.reserve(key_types.size() + build_types.size());
  b_types.insert(b_types.end(), key_types.begin(), key_types.end());
  b_types.insert(b_types.end(), build_types.begin(), build_types.end());
  build_layout = RowLayout(std::move(b_types));

  std::vector<LogicalType> p_types;
  p_types.reserve(key_types.size() + probe_types.size());
  p_types.insert(p_types.end(), key_types.begin(), key_types.end());
  p_types.insert(p_types.end(), probe_types.begin(), probe_types.end());
  probe_layout = RowLayout(std::move(p_types));

  build_tuples = std::make_unique<TupleDataCollection>(build_layout, &tracker);
  layouts_initialized = true;
}

void HashJoinState::InitResidualChunkFor(DataChunk* target_cand_chunk) const {
  if (target_cand_chunk == nullptr ||
      (residual_condition == nullptr && mark_test_expr == nullptr) ||
      target_cand_chunk->capacity() > 0) {
    return;
  }

  if (join_type == JoinType::SEMI || join_type == JoinType::ANTI ||
      join_type == JoinType::MARK) {
    // SEMI/ANTI/MARK `output_types` does not contain `build_types`, whereas
    // `residual_condition` and `mark_test_expr` evaluate against
    // `[probe_cols..., build_cols...]`.
    std::vector<LogicalType> cand_types;
    cand_types.reserve(probe_types.size() + build_types.size());
    cand_types.insert(cand_types.end(), probe_types.begin(), probe_types.end());
    cand_types.insert(cand_types.end(), build_types.begin(), build_types.end());
    target_cand_chunk->Initialize(cand_types, kStandardVectorSize);
  } else {
    target_cand_chunk->Initialize(output_types, kStandardVectorSize);
  }
}

void HashJoinState::InitResidualChunk() {
  InitResidualChunkFor(&spilled_probe_local.cand_chunk);
}

void HashJoinState::SyncAuxTrackedBytes() noexcept {
  const uint64_t new_bytes =
      static_cast<uint64_t>(key_buckets.capacity()) * sizeof(KeyBucket) +
      static_cast<uint64_t>(next_in_chain.capacity()) * sizeof(uint64_t) +
      static_cast<uint64_t>(build_matched.capacity()) * sizeof(uint8_t);

  if (new_bytes > tracked_aux_bytes) {
    tracker.Reserve(new_bytes - tracked_aux_bytes);
  } else if (new_bytes < tracked_aux_bytes) {
    tracker.Release(tracked_aux_bytes - new_bytes);
  }
  tracked_aux_bytes = new_bytes;
}

void HashJoinState::ReleaseInMemoryBuild() noexcept {
  build_ht.Reset();
  std::vector<KeyBucket>().swap(key_buckets);
  std::vector<uint64_t>().swap(next_in_chain);
  std::vector<uint8_t>().swap(build_matched);
  SyncAuxTrackedBytes();

  if (build_tuples != nullptr) {
    build_tuples->Reset();
  }
}

void HashJoinState::ReportTelemetry() noexcept {
  ReportSpillTelemetry(telemetry, plan_node, tracker, &reported_spilled_bytes,
                       &reported_spill_runs,
                       &reported_spilled_uncompressed_bytes);
}

void HashJoinState::Cleanup() noexcept {
  // Always destroy all open `SequentialSpillFile::Reader`s strictly BEFORE
  // resetting/unlinking any backing `SequentialSpillFile`s.
  active_build_reader = SequentialSpillFile::Reader{};
  active_probe_reader = SequentialSpillFile::Reader{};
  null_key_build_reader = SequentialSpillFile::Reader{};
  unmatched_probe_reader = SequentialSpillFile::Reader{};

  active_build_file.Reset();
  active_probe_file.Reset();
  null_key_build_file.Reset();
  unmatched_probe_file.Reset();

  for (SequentialSpillFile& part : build_partitions) {
    part.Reset();
  }
  build_partitions.clear();

  for (SequentialSpillFile& part : probe_partitions) {
    part.Reset();
  }
  probe_partitions.clear();

  for (PendingPair& pair : pending_pairs) {
    pair.build_file.Reset();
    pair.probe_file.Reset();
  }
  pending_pairs.clear();
  spilled_rf_states.clear();

  ReleaseInMemoryBuild();
  probe_output_chunks.clear();
  ResetActiveProbeCursor();
  spilled_probe_batch_active = false;
  spill_phase = SpillPhase::DONE;

  ReportTelemetry();
  closed = true;
}

Status HashJoinState::PrepareSpilledPairs() {
  if (pairs_prepared) {
    return Status::Ok();
  }

  if (unmatched_probe_file.RecordCount() > 0) {
    if (Status st = unmatched_probe_file.Flush(); !st.ok()) {
      return st;
    }
    tracker.RecordSpill(unmatched_probe_file.TotalDiskBytes(), 1,
                        unmatched_probe_file.TotalUncompressedBytes());
  }

  for (size_t p = 0; p < probe_partitions.size(); ++p) {
    if (probe_partitions[p].RecordCount() > 0) {
      if (Status st = probe_partitions[p].Flush(); !st.ok()) {
        return st;
      }
      tracker.RecordSpill(probe_partitions[p].TotalDiskBytes(), 1,
                          probe_partitions[p].TotalUncompressedBytes());
    }
  }

  const size_t part_count = build_partitions.size();
  for (size_t p = 0; p < part_count; ++p) {
    SequentialSpillFile& bf = build_partitions[p];
    SequentialSpillFile pf;
    if (p < probe_partitions.size()) {
      pf = std::move(probe_partitions[p]);
    }

    const bool has_build = (bf.RecordCount() > 0);
    const bool has_probe = (pf.RecordCount() > 0);

    if (!has_build && !(has_probe && PreservesUnmatchedProbe())) {
      bf.Reset();
      pf.Reset();
      continue;
    }

    if (!has_probe && !build_outer) {
      bf.Reset();
      pf.Reset();
      continue;
    }

    pending_pairs.push_back(PendingPair{std::move(bf), std::move(pf),
                                        /*depth=*/0});
  }

  build_partitions.clear();
  probe_partitions.clear();

  if (spilled_probe_chunk.capacity() == 0 && layouts_initialized) {
    spilled_probe_chunk.Initialize(probe_layout.types(), kStandardVectorSize);
  }
  InitResidualChunk();

  pairs_prepared = true;
  if (unmatched_probe_file.RecordCount() > 0) {
    unmatched_probe_reader = unmatched_probe_file.NewReader();
    if (!unmatched_probe_reader.status().ok()) {
      return unmatched_probe_reader.status();
    }
    spill_phase = SpillPhase::STREAM_UNMATCHED_PROBES;
  } else {
    spill_phase = SpillPhase::LOAD_NEXT_PAIR;
  }

  ReportTelemetry();
  return Status::Ok();
}

Result<OperatorResult> HashJoinState::ProbeSemiAntiBatch(
    std::span<const Vector> key_vecs,
    std::span<const Vector> probe_payload_vecs, size_t input_count,
    DataChunk* output, uint64_t hash_seed,
    HashJoinProbeLocalState* local) const {
  const bool is_semi = (join_type == JoinType::SEMI);
  const size_t k = key_types.size();
  const size_t probe_cols = probe_types.size();
  const size_t build_cols = build_types.size();
  std::string jsonb_scratch;

  // Fast path without residual predicate: O(1) hash lookup per probe row,
  // emitting each qualifying probe row at most once.
  if (residual_condition == nullptr) {
    size_t out_row = 0;

    for (size_t r = 0; r < input_count; ++r) {
      bool has_match = false;
      if (!RowHasDisqualifiedNullKey(key_vecs, r, null_safe_keys) &&
          !build_ht.Empty()) {
        const uint64_t h =
            key_layout.HashVectorTuple(key_vecs, r, hash_seed, &jsonb_scratch);
        const uint64_t* bucket_idx = build_ht.Find(h, [&](uint64_t b_idx) {
          const uint64_t head_id =
              key_buckets[static_cast<size_t>(b_idx)].head;
          return build_layout.EqualCompactRowRangeToVectors(
              build_tuples->RowPtr(head_id), 0, key_vecs, r);
        });
        has_match = (bucket_idx != nullptr);
      }

      const bool emit = is_semi ? has_match : !has_match;
      if (emit) {
        CopyVectorSpanRowToChunk(probe_payload_vecs, r, output, out_row, 0);
        ++out_row;
      }
    }

    output->SetCardinality(out_row);
    local->ResetCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  // Residual-filter path: resolve each probe row's build chain head, then
  // evaluate `(probe_row, build_row)` candidates in bounded
  // `kStandardVectorSize` rounds against `local->cand_chunk` (`probe || build`).
  std::vector<uint64_t> heads(input_count, kNoNext);
  if (!build_ht.Empty()) {
    for (size_t r = 0; r < input_count; ++r) {
      if (RowHasDisqualifiedNullKey(key_vecs, r, null_safe_keys)) {
        continue;
      }
      const uint64_t h =
          key_layout.HashVectorTuple(key_vecs, r, hash_seed, &jsonb_scratch);
      const uint64_t* bucket_idx = build_ht.Find(h, [&](uint64_t b_idx) {
        const uint64_t head_id = key_buckets[static_cast<size_t>(b_idx)].head;
        return build_layout.EqualCompactRowRangeToVectors(
            build_tuples->RowPtr(head_id), 0, key_vecs, r);
      });
      if (bucket_idx != nullptr) {
        heads[r] = key_buckets[static_cast<size_t>(*bucket_idx)].head;
      }
    }
  }

  std::vector<uint8_t> matched(input_count, 0);
  size_t p_cursor = 0;
  uint64_t cur_node = kNoNext;
  bool cur_init = false;

  while (p_cursor < input_count) {
    if (exec_ctx != nullptr) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        local->ResetCursor();
        return st;
      }
    }

    local->cand_build_indices.clear();
    local->cand_probe_rows.clear();

    while (p_cursor < input_count &&
           local->cand_build_indices.size() < kStandardVectorSize) {
      if (matched[p_cursor] != 0 || heads[p_cursor] == kNoNext) {
        ++p_cursor;
        cur_init = false;
        continue;
      }

      if (!cur_init) {
        cur_node = heads[p_cursor];
        cur_init = true;
      }

      while (cur_node != kNoNext &&
             local->cand_build_indices.size() < kStandardVectorSize) {
        local->cand_build_indices.push_back(cur_node);
        local->cand_probe_rows.push_back(p_cursor);
        cur_node = next_in_chain[static_cast<size_t>(cur_node)];
      }

      if (cur_node == kNoNext) {
        ++p_cursor;
        cur_init = false;
      }
    }

    if (local->cand_build_indices.empty()) {
      break;
    }

    local->cand_chunk.Reset();
    const size_t cand_count = local->cand_build_indices.size();
    for (size_t i = 0; i < cand_count; ++i) {
      CopyVectorSpanRowToChunk(probe_payload_vecs, local->cand_probe_rows[i],
                               &local->cand_chunk, i, 0);
      if (build_cols > 0) {
        build_layout.WriteCompactRowToChunkAt(
            build_tuples->RowPtr(local->cand_build_indices[i]), k, build_cols,
            &local->cand_chunk, i, probe_cols);
      }
    }
    local->cand_chunk.SetCardinality(cand_count);

    SelectionVector sel;
    auto sel_res = ExpressionExecutor::Select(
        *residual_condition, local->cand_chunk, &sel, exec_ctx);
    if (!sel_res.ok()) {
      local->ResetCursor();
      return sel_res.status();
    }

    const size_t matched_count = sel_res.value();
    for (size_t i = 0; i < matched_count; ++i) {
      matched[local->cand_probe_rows[sel.indices[i]]] = 1;
    }
  }

  size_t out_row = 0;
  for (size_t r = 0; r < input_count; ++r) {
    const bool is_match = (matched[r] != 0);
    const bool emit = is_semi ? is_match : !is_match;
    if (emit) {
      CopyVectorSpanRowToChunk(probe_payload_vecs, r, output, out_row, 0);
      ++out_row;
    }
  }

  output->SetCardinality(out_row);
  local->ResetCursor();
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> HashJoinState::ProbeMarkBatch(
    std::span<const Vector> key_vecs,
    std::span<const Vector> probe_payload_vecs, size_t input_count,
    DataChunk* output, uint64_t hash_seed,
    HashJoinProbeLocalState* local) const {
  const size_t k = key_types.size();
  const size_t probe_cols = probe_types.size();
  const size_t build_cols = build_types.size();
  Vector& mark_out = output->data(probe_cols);
  std::string jsonb_scratch;

  // Fast path: uncorrelated `x IN (SELECT y)` / `x = ANY (SELECT y)` hashed
  // directly on `(x = y)` with global `total_build_rows` / `build_has_null_key`
  // tracking for exact SQL 3VL (`TRUE` / `FALSE` / `NULL`).
  if (mark_uncorrelated_equi) {
    for (size_t r = 0; r < input_count; ++r) {
      CopyVectorSpanRowToChunk(probe_payload_vecs, r, output, r, 0);
      if (total_build_rows == 0) {
        mark_out.SetBool(r, false);
        continue;
      }
      if (RowHasDisqualifiedNullKey(key_vecs, r, null_safe_keys)) {
        mark_out.SetNull(r);
        continue;
      }
      bool found = false;
      if (!build_ht.Empty()) {
        const uint64_t h =
            key_layout.HashVectorTuple(key_vecs, r, hash_seed, &jsonb_scratch);
        const uint64_t* bucket_idx = build_ht.Find(h, [&](uint64_t b_idx) {
          const uint64_t head_id =
              key_buckets[static_cast<size_t>(b_idx)].head;
          return build_layout.EqualCompactRowRangeToVectors(
              build_tuples->RowPtr(head_id), 0, key_vecs, r);
        });
        found = (bucket_idx != nullptr);
      }
      if (found) {
        mark_out.SetBool(r, true);
      } else if (build_has_null_key) {
        mark_out.SetNull(r);
      } else {
        mark_out.SetBool(r, false);
      }
    }

    output->SetCardinality(input_count);
    local->ResetCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  // Correlated `MARK` (2VL `EXISTS` or 3VL `IN`/`ANY` hashed on correlation
  // keys): resolve each probe row's hash bucket head first.
  std::vector<uint64_t> heads(input_count, kNoNext);
  if (!build_ht.Empty()) {
    for (size_t r = 0; r < input_count; ++r) {
      if (RowHasDisqualifiedNullKey(key_vecs, r, null_safe_keys)) {
        continue;
      }
      const uint64_t h =
          key_layout.HashVectorTuple(key_vecs, r, hash_seed, &jsonb_scratch);
      const uint64_t* bucket_idx = build_ht.Find(h, [&](uint64_t b_idx) {
        const uint64_t head_id = key_buckets[static_cast<size_t>(b_idx)].head;
        return build_layout.EqualCompactRowRangeToVectors(
            build_tuples->RowPtr(head_id), 0, key_vecs, r);
      });
      if (bucket_idx != nullptr) {
        heads[r] = key_buckets[static_cast<size_t>(*bucket_idx)].head;
      }
    }
  }

  // Fast 2VL `EXISTS` path with no residual filter and no `mark_test_expr`.
  if (residual_condition == nullptr && !mark_null_aware) {
    for (size_t r = 0; r < input_count; ++r) {
      CopyVectorSpanRowToChunk(probe_payload_vecs, r, output, r, 0);
      mark_out.SetBool(r, heads[r] != kNoNext);
    }
    output->SetCardinality(input_count);
    local->ResetCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  // General bucket-scan path: `mark_state[r]`: 0 = FALSE, 1 = NULL, 2 = TRUE.
  std::vector<uint8_t> mark_state(input_count, 0);
  size_t p_cursor = 0;
  uint64_t cur_node = kNoNext;
  bool cur_init = false;

  while (p_cursor < input_count) {
    if (exec_ctx != nullptr) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        local->ResetCursor();
        return st;
      }
    }

    local->cand_build_indices.clear();
    local->cand_probe_rows.clear();

    while (p_cursor < input_count &&
           local->cand_build_indices.size() < kStandardVectorSize) {
      if (mark_state[p_cursor] == 2 || heads[p_cursor] == kNoNext) {
        ++p_cursor;
        cur_init = false;
        continue;
      }
      if (!cur_init) {
        cur_node = heads[p_cursor];
        cur_init = true;
      }
      while (cur_node != kNoNext &&
             local->cand_build_indices.size() < kStandardVectorSize) {
        local->cand_build_indices.push_back(cur_node);
        local->cand_probe_rows.push_back(p_cursor);
        cur_node = next_in_chain[static_cast<size_t>(cur_node)];
      }
      if (cur_node == kNoNext) {
        ++p_cursor;
        cur_init = false;
      }
    }

    if (local->cand_build_indices.empty()) {
      break;
    }

    local->cand_chunk.Reset();
    const size_t cand_count = local->cand_build_indices.size();
    for (size_t i = 0; i < cand_count; ++i) {
      CopyVectorSpanRowToChunk(probe_payload_vecs, local->cand_probe_rows[i],
                               &local->cand_chunk, i, 0);
      if (build_cols > 0) {
        build_layout.WriteCompactRowToChunkAt(
            build_tuples->RowPtr(local->cand_build_indices[i]), k, build_cols,
            &local->cand_chunk, i, probe_cols);
      }
    }
    local->cand_chunk.SetCardinality(cand_count);

    SelectionVector sel;
    size_t surviving_count = cand_count;
    if (residual_condition != nullptr) {
      auto sel_res = ExpressionExecutor::Select(
          *residual_condition, local->cand_chunk, &sel, exec_ctx);
      if (!sel_res.ok()) {
        local->ResetCursor();
        return sel_res.status();
      }
      surviving_count = sel_res.value();
    } else {
      sel.reserve(cand_count);
      for (size_t i = 0; i < cand_count; ++i) {
        sel.indices.push_back(static_cast<uint32_t>(i));
      }
    }

    if (surviving_count == 0) {
      continue;
    }

    if (!mark_null_aware || mark_test_expr == nullptr) {
      for (size_t i = 0; i < surviving_count; ++i) {
        mark_state[local->cand_probe_rows[sel.indices[i]]] = 2;
      }
    } else {
      DataChunk test_chunk;
      test_chunk.Reference(local->cand_chunk);
      if (surviving_count < cand_count) {
        test_chunk.Slice(sel, surviving_count);
      }
      Vector test_vec(LogicalType{TypeId::BOOLEAN}, surviving_count);
      if (Status st = ExpressionExecutor::Evaluate(*mark_test_expr, test_chunk,
                                                   &test_vec, exec_ctx);
          !st.ok()) {
        local->ResetCursor();
        return st;
      }
      for (size_t i = 0; i < surviving_count; ++i) {
        const size_t p_row = local->cand_probe_rows[sel.indices[i]];
        if (test_vec.type().id == TypeId::SQL_NULL || test_vec.IsNull(i)) {
          if (mark_state[p_row] == 0) {
            mark_state[p_row] = 1;
          }
        } else if (test_vec.GetBool(i)) {
          mark_state[p_row] = 2;
        }
      }
    }
  }

  for (size_t r = 0; r < input_count; ++r) {
    CopyVectorSpanRowToChunk(probe_payload_vecs, r, output, r, 0);
    if (mark_state[r] == 2) {
      mark_out.SetBool(r, true);
    } else if (mark_state[r] == 1) {
      mark_out.SetNull(r);
    } else {
      mark_out.SetBool(r, false);
    }
  }

  output->SetCardinality(input_count);
  local->ResetCursor();
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> HashJoinState::ProbeSingleBatch(
    std::span<const Vector> key_vecs,
    std::span<const Vector> probe_payload_vecs, size_t input_count,
    DataChunk* output, uint64_t hash_seed,
    HashJoinProbeLocalState* local) const {
  const size_t k = key_types.size();
  const size_t probe_cols = probe_types.size();
  const size_t build_cols = build_types.size();
  std::string jsonb_scratch;

  std::vector<uint64_t> heads(input_count, kNoNext);
  if (!build_ht.Empty()) {
    for (size_t r = 0; r < input_count; ++r) {
      if (RowHasDisqualifiedNullKey(key_vecs, r, null_safe_keys)) {
        continue;
      }
      const uint64_t h =
          key_layout.HashVectorTuple(key_vecs, r, hash_seed, &jsonb_scratch);
      const uint64_t* bucket_idx = build_ht.Find(h, [&](uint64_t b_idx) {
        const uint64_t head_id = key_buckets[static_cast<size_t>(b_idx)].head;
        return build_layout.EqualCompactRowRangeToVectors(
            build_tuples->RowPtr(head_id), 0, key_vecs, r);
      });
      if (bucket_idx != nullptr) {
        heads[r] = key_buckets[static_cast<size_t>(*bucket_idx)].head;
      }
    }
  }

  std::vector<uint64_t> matched_build(input_count, kNoNext);

  if (residual_condition == nullptr) {
    for (size_t r = 0; r < input_count; ++r) {
      if (heads[r] == kNoNext) {
        continue;
      }
      if (next_in_chain[static_cast<size_t>(heads[r])] != kNoNext) {
        local->ResetCursor();
        return Status::Error(
            SqlState::CARDINALITY_VIOLATION,
            "more than one row returned by a subquery used as an expression");
      }
      matched_build[r] = heads[r];
    }
  } else {
    std::vector<uint8_t> match_count(input_count, 0);
    size_t p_cursor = 0;
    uint64_t cur_node = kNoNext;
    bool cur_init = false;

    while (p_cursor < input_count) {
      if (exec_ctx != nullptr) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          local->ResetCursor();
          return st;
        }
      }

      local->cand_build_indices.clear();
      local->cand_probe_rows.clear();

      while (p_cursor < input_count &&
             local->cand_build_indices.size() < kStandardVectorSize) {
        if (heads[p_cursor] == kNoNext) {
          ++p_cursor;
          cur_init = false;
          continue;
        }
        if (!cur_init) {
          cur_node = heads[p_cursor];
          cur_init = true;
        }
        while (cur_node != kNoNext &&
               local->cand_build_indices.size() < kStandardVectorSize) {
          local->cand_build_indices.push_back(cur_node);
          local->cand_probe_rows.push_back(p_cursor);
          cur_node = next_in_chain[static_cast<size_t>(cur_node)];
        }
        if (cur_node == kNoNext) {
          ++p_cursor;
          cur_init = false;
        }
      }

      if (local->cand_build_indices.empty()) {
        break;
      }

      local->cand_chunk.Reset();
      const size_t cand_count = local->cand_build_indices.size();
      for (size_t i = 0; i < cand_count; ++i) {
        CopyVectorSpanRowToChunk(probe_payload_vecs, local->cand_probe_rows[i],
                                 &local->cand_chunk, i, 0);
        if (build_cols > 0) {
          build_layout.WriteCompactRowToChunkAt(
              build_tuples->RowPtr(local->cand_build_indices[i]), k, build_cols,
              &local->cand_chunk, i, probe_cols);
        }
      }
      local->cand_chunk.SetCardinality(cand_count);

      SelectionVector sel;
      auto sel_res = ExpressionExecutor::Select(
          *residual_condition, local->cand_chunk, &sel, exec_ctx);
      if (!sel_res.ok()) {
        local->ResetCursor();
        return sel_res.status();
      }
      const size_t surviving = sel_res.value();
      for (size_t i = 0; i < surviving; ++i) {
        const size_t cand_idx = sel.indices[i];
        const size_t p_row = local->cand_probe_rows[cand_idx];
        if (++match_count[p_row] > 1) {
          local->ResetCursor();
          return Status::Error(
              SqlState::CARDINALITY_VIOLATION,
              "more than one row returned by a subquery used as an expression");
        }
        matched_build[p_row] = local->cand_build_indices[cand_idx];
      }
    }
  }

  for (size_t r = 0; r < input_count; ++r) {
    CopyVectorSpanRowToChunk(probe_payload_vecs, r, output, r, 0);
    if (build_cols > 0) {
      if (matched_build[r] != kNoNext) {
        build_layout.WriteCompactRowToChunkAt(
            build_tuples->RowPtr(matched_build[r]), k, build_cols, output, r,
            probe_cols);
      } else {
        NullPadChunkCols(output, r, probe_cols, build_cols);
      }
    }
  }

  output->SetCardinality(input_count);
  local->ResetCursor();
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> HashJoinState::ProbeBatch(
    std::span<const Vector> key_vecs,
    std::span<const Vector> probe_payload_vecs, size_t input_count,
    DataChunk* output, uint64_t hash_seed, HashJoinProbeLocalState* local,
    std::vector<uint8_t>* build_matched_out) const {
  output->Reset();
  if (input_count == 0) {
    local->ResetCursor();
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (join_type == JoinType::SEMI || join_type == JoinType::ANTI) {
    return ProbeSemiAntiBatch(key_vecs, probe_payload_vecs, input_count, output,
                              hash_seed, local);
  }
  if (join_type == JoinType::MARK) {
    return ProbeMarkBatch(key_vecs, probe_payload_vecs, input_count, output,
                          hash_seed, local);
  }
  if (join_type == JoinType::SINGLE) {
    return ProbeSingleBatch(key_vecs, probe_payload_vecs, input_count, output,
                            hash_seed, local);
  }

  const size_t k = key_types.size();
  const size_t build_cols = build_types.size();
  const size_t probe_cols = probe_types.size();
  const size_t build_offset = output_build_first ? 0 : probe_cols;
  const size_t probe_offset = output_build_first ? build_cols : 0;

  if (!local->has_active_probe_input) {
    local->probe_heads.assign(input_count, kNoNext);
    local->probe_matched.assign(input_count, 0);

    if (!build_ht.Empty()) {
      std::string jsonb_scratch;
      for (size_t r = 0; r < input_count; ++r) {
        if (RowHasDisqualifiedNullKey(key_vecs, r, null_safe_keys)) {
          continue;
        }
        const uint64_t h =
            key_layout.HashVectorTuple(key_vecs, r, hash_seed, &jsonb_scratch);
        const uint64_t* bucket_idx = build_ht.Find(h, [&](uint64_t b_idx) {
          const uint64_t head_id =
              key_buckets[static_cast<size_t>(b_idx)].head;
          return build_layout.EqualCompactRowRangeToVectors(
              build_tuples->RowPtr(head_id), 0, key_vecs, r);
        });
        if (bucket_idx != nullptr) {
          local->probe_heads[r] =
              key_buckets[static_cast<size_t>(*bucket_idx)].head;
        }
      }
    }

    local->probe_cursor = 0;
    local->chain_cursor = kNoNext;
    local->has_active_probe_input = true;
  }

  size_t out_row = 0;
  while (local->probe_cursor < input_count) {
    if (exec_ctx != nullptr) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        local->ResetCursor();
        return st;
      }
    }

    local->cand_build_indices.clear();
    local->cand_probe_rows.clear();
    local->direct_unmatched_probes.clear();
    local->finished_cand_probes.clear();

    size_t budget_used = 0;
    while (local->probe_cursor < input_count &&
           budget_used < kStandardVectorSize) {
      if (local->chain_cursor == kNoNext) {
        const uint64_t head = local->probe_heads[local->probe_cursor];
        if (head == kNoNext) {
          if (probe_outer) {
            local->direct_unmatched_probes.push_back(local->probe_cursor);
            ++budget_used;
          }
          ++local->probe_cursor;
          continue;
        }
        local->chain_cursor = head;
      }

      while (local->chain_cursor != kNoNext &&
             budget_used < kStandardVectorSize) {
        local->cand_build_indices.push_back(local->chain_cursor);
        local->cand_probe_rows.push_back(local->probe_cursor);
        local->chain_cursor =
            next_in_chain[static_cast<size_t>(local->chain_cursor)];
        ++budget_used;
      }

      if (local->chain_cursor == kNoNext) {
        if (probe_outer) {
          local->finished_cand_probes.push_back(local->probe_cursor);
        }
        ++local->probe_cursor;
      }
    }

    out_row = 0;
    if (residual_condition == nullptr) {
      for (size_t i = 0; i < local->cand_build_indices.size(); ++i) {
        const uint64_t b_idx = local->cand_build_indices[i];
        const size_t p_row = local->cand_probe_rows[i];
        if (build_outer && build_matched_out != nullptr) {
          (*build_matched_out)[static_cast<size_t>(b_idx)] = 1;
        }
        if (build_cols > 0) {
          build_layout.WriteCompactRowToChunkAt(
              build_tuples->RowPtr(b_idx), k, build_cols, output, out_row,
              build_offset);
        }
        CopyVectorSpanRowToChunk(probe_payload_vecs, p_row, output, out_row,
                                 probe_offset);
        ++out_row;
      }

      for (size_t p_row : local->direct_unmatched_probes) {
        if (build_cols > 0) {
          NullPadChunkCols(output, out_row, build_offset, build_cols);
        }
        CopyVectorSpanRowToChunk(probe_payload_vecs, p_row, output, out_row,
                                 probe_offset);
        ++out_row;
      }
    } else {
      if (!local->cand_build_indices.empty()) {
        local->cand_chunk.Reset();
        const size_t cand_count = local->cand_build_indices.size();
        for (size_t i = 0; i < cand_count; ++i) {
          if (build_cols > 0) {
            build_layout.WriteCompactRowToChunkAt(
                build_tuples->RowPtr(local->cand_build_indices[i]), k,
                build_cols, &local->cand_chunk, i, build_offset);
          }
          CopyVectorSpanRowToChunk(probe_payload_vecs,
                                   local->cand_probe_rows[i],
                                   &local->cand_chunk, i, probe_offset);
        }
        local->cand_chunk.SetCardinality(cand_count);

        SelectionVector sel;
        auto sel_res = ExpressionExecutor::Select(
            *residual_condition, local->cand_chunk, &sel, exec_ctx);
        if (!sel_res.ok()) {
          local->ResetCursor();
          return sel_res.status();
        }

        const size_t matched_count = sel_res.value();
        for (size_t i = 0; i < matched_count; ++i) {
          const uint32_t cand_idx = sel.indices[i];
          const uint64_t b_idx = local->cand_build_indices[cand_idx];
          const size_t p_row = local->cand_probe_rows[cand_idx];
          local->probe_matched[p_row] = 1;
          if (build_outer && build_matched_out != nullptr) {
            (*build_matched_out)[static_cast<size_t>(b_idx)] = 1;
          }
          CopyChunkRowToChunk(local->cand_chunk, cand_idx, output, out_row, 0);
          ++out_row;
        }
      }

      for (size_t p_row : local->finished_cand_probes) {
        if (local->probe_matched[p_row] == 0) {
          if (build_cols > 0) {
            NullPadChunkCols(output, out_row, build_offset, build_cols);
          }
          CopyVectorSpanRowToChunk(probe_payload_vecs, p_row, output, out_row,
                                   probe_offset);
          ++out_row;
        }
      }

      for (size_t p_row : local->direct_unmatched_probes) {
        if (build_cols > 0) {
          NullPadChunkCols(output, out_row, build_offset, build_cols);
        }
        CopyVectorSpanRowToChunk(probe_payload_vecs, p_row, output, out_row,
                                 probe_offset);
        ++out_row;
      }
    }

    output->SetCardinality(out_row);
    if (out_row > 0) {
      break;
    }
  }

  if (local->probe_cursor < input_count) {
    return OperatorResult::HAVE_MORE_OUTPUT;
  }

  local->ResetCursor();
  return OperatorResult::NEED_MORE_INPUT;
}

Result<SourceResult> HashJoinState::NextSpilledOutputChunk(DataChunk* output) {
  output->Reset();
  if (closed || spill_phase == SpillPhase::DONE) {
    return SourceResult::FINISHED;
  }

  if (!pairs_prepared) {
    if (Status st = PrepareSpilledPairs(); !st.ok()) {
      Cleanup();
      return st;
    }
  }

  const size_t k = key_types.size();
  const size_t build_cols = build_types.size();
  const size_t probe_cols = probe_types.size();
  const size_t build_offset = output_build_first ? 0 : probe_cols;
  const size_t probe_offset = output_build_first ? build_cols : 0;
  std::string jsonb_scratch;
  std::string spill_buf;

  while (true) {
    if (exec_ctx != nullptr) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        Cleanup();
        return st;
      }
    }

    switch (spill_phase) {
      case SpillPhase::UNINITIALIZED:
        spill_phase = SpillPhase::LOAD_NEXT_PAIR;
        break;

      case SpillPhase::STREAM_UNMATCHED_PROBES: {
        // Spilled `FULL JOIN` guaranteed-unmatched probe rows (NULL key or
        // empty build partition) streamed straight from disk in O(1) RAM.
        output->Reset();
        size_t out_row = 0;
        while (unmatched_probe_reader.Valid() &&
               out_row < kStandardVectorSize) {
          if (build_cols > 0) {
            NullPadChunkCols(output, out_row, build_offset, build_cols);
          }
          if (Status st = probe_layout.DeserializeRowToChunkAt(
                  unmatched_probe_reader.Payload(), k, probe_cols, output,
                  out_row, probe_offset);
              !st.ok()) {
            Cleanup();
            return st;
          }
          ++out_row;
          unmatched_probe_reader.Next();
        }
        if (!unmatched_probe_reader.status().ok()) {
          Status err = unmatched_probe_reader.status();
          Cleanup();
          return err;
        }
        if (out_row > 0) {
          output->SetCardinality(out_row);
          return SourceResult::HAVE_MORE_OUTPUT;
        }

        unmatched_probe_reader = SequentialSpillFile::Reader{};
        unmatched_probe_file.Reset();
        spill_phase = SpillPhase::LOAD_NEXT_PAIR;
        break;
      }

      case SpillPhase::LOAD_NEXT_PAIR: {
        active_build_reader = SequentialSpillFile::Reader{};
        active_probe_reader = SequentialSpillFile::Reader{};
        active_build_file.Reset();
        active_probe_file.Reset();
        ReleaseInMemoryBuild();
        ResetActiveProbeCursor();
        spilled_probe_batch_active = false;

        if (pending_pairs.empty()) {
          if (build_outer && null_key_build_file.RecordCount() > 0) {
            null_key_build_reader = null_key_build_file.NewReader();
            if (!null_key_build_reader.status().ok()) {
              Status err = null_key_build_reader.status();
              Cleanup();
              return err;
            }
            spill_phase = SpillPhase::STREAM_NULL_KEY_BUILD;
            break;
          }
          Cleanup();
          return SourceResult::FINISHED;
        }

        PendingPair pair = std::move(pending_pairs.back());
        pending_pairs.pop_back();
        active_build_file = std::move(pair.build_file);
        active_probe_file = std::move(pair.probe_file);
        active_pair_depth = pair.depth;
        active_pair_seed = HashSeedForDepth(active_pair_depth + 1);

        // O(1)-RAM fast paths for empty-probe (`build_outer`) or empty-build
        // (`probe_outer` / `ANTI`) child partitions.
        if (active_probe_file.RecordCount() == 0) {
          active_probe_file.Reset();
          if (!build_outer) {
            active_build_file.Reset();
            break;
          }
          active_build_reader = active_build_file.NewReader();
          if (!active_build_reader.status().ok()) {
            Status err = active_build_reader.status();
            Cleanup();
            return err;
          }
          spill_phase = SpillPhase::STREAM_EMPTY_PROBE_BUILD;
          break;
        }

        if (active_build_file.RecordCount() == 0) {
          active_build_file.Reset();
          if (!PreservesUnmatchedProbe()) {
            active_probe_file.Reset();
            break;
          }
          active_probe_reader = active_probe_file.NewReader();
          if (!active_probe_reader.status().ok()) {
            Status err = active_probe_reader.status();
            Cleanup();
            return err;
          }
          spill_phase = SpillPhase::STREAM_EMPTY_BUILD_PROBE;
          break;
        }

        // Load `active_build_file` into `build_tuples` + `build_ht`, triggering
        // recursive Grace-Hash re-partitioning if `build_ht.Size() > 1` and
        // `work_mem` is exceeded (`depth < kMaxPartitionDepth`).
        bool split_triggered = false;
        {
          SequentialSpillFile::Reader b_reader = active_build_file.NewReader();
          if (!b_reader.status().ok()) {
            Status err = b_reader.status();
            Cleanup();
            return err;
          }

          size_t loaded_rows = 0;
          while (b_reader.Valid()) {
            if ((loaded_rows % kCancelCheckStride) == 0 &&
                exec_ctx != nullptr) {
              if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
                Cleanup();
                return st;
              }
            }
            ++loaded_rows;

            if (build_ht.Size() > 1 &&
                active_pair_depth < kMaxPartitionDepth &&
                tracker.ShouldSpill(build_ht.NextGrowthBytes() + 32)) {
              std::vector<SequentialSpillFile> child_builds;
              std::vector<SequentialSpillFile> child_probes;
              child_builds.reserve(kNumPartitions);
              child_probes.reserve(kNumPartitions);
              const bool compress = SpillCompressionEnabled(exec_ctx);
              for (size_t c = 0; c < kNumPartitions; ++c) {
                child_builds.emplace_back(
                    spill_dir,
                    fmt::format("hj_b_d{}_p{}", active_pair_depth + 1, c),
                    compress);
                child_probes.emplace_back(
                    spill_dir,
                    fmt::format("hj_p_d{}_p{}", active_pair_depth + 1, c),
                    compress);
              }

              // 1. Re-partition already-loaded build rows.
              for (uint64_t r_id = 0; r_id < build_tuples->RowCount(); ++r_id) {
                if ((r_id % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
                  if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
                    Cleanup();
                    return st;
                  }
                }
                const uint8_t* ptr = build_tuples->RowPtr(r_id);
                const uint64_t h = build_layout.HashCompactRowRange(
                    ptr, 0, k, active_pair_seed, &jsonb_scratch);
                if (Status st = build_layout.SerializeRow(ptr, &spill_buf);
                    !st.ok()) {
                  Cleanup();
                  return st;
                }
                if (Status st =
                        child_builds[PartitionOfHash(h)].AppendRecord(spill_buf);
                    !st.ok()) {
                  Cleanup();
                  return st;
                }
              }

              // 2. Re-partition remaining unread build records directly.
              RowLayout::RowBuffer tmp_buf;
              size_t b_rem = 0;
              while (b_reader.Valid()) {
                if ((b_rem % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
                  if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
                    Cleanup();
                    return st;
                  }
                }
                ++b_rem;
                const std::string_view raw = b_reader.Payload();
                if (Status st =
                        build_layout.DeserializeRowToBuffer(raw, &tmp_buf);
                    !st.ok()) {
                  Cleanup();
                  return st;
                }
                const uint64_t h = build_layout.HashCompactRowRange(
                    tmp_buf.Data(), 0, k, active_pair_seed, &jsonb_scratch);
                if (Status st =
                        child_builds[PartitionOfHash(h)].AppendRecord(raw);
                    !st.ok()) {
                  Cleanup();
                  return st;
                }
                b_reader.Next();
              }
              if (!b_reader.status().ok()) {
                Status err = b_reader.status();
                Cleanup();
                return err;
              }

              // 3. Re-partition the entire matching `active_probe_file` with
              //    the exact same `active_pair_seed`.
              {
                SequentialSpillFile::Reader p_reader =
                    active_probe_file.NewReader();
                if (!p_reader.status().ok()) {
                  Status err = p_reader.status();
                  Cleanup();
                  return err;
                }
                RowLayout::RowBuffer p_buf;
                size_t p_rem = 0;
                while (p_reader.Valid()) {
                  if ((p_rem % kCancelCheckStride) == 0 &&
                      exec_ctx != nullptr) {
                    if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
                      Cleanup();
                      return st;
                    }
                  }
                  ++p_rem;
                  const std::string_view raw = p_reader.Payload();
                  if (Status st =
                          probe_layout.DeserializeRowToBuffer(raw, &p_buf);
                      !st.ok()) {
                    Cleanup();
                    return st;
                  }
                  const uint64_t h = probe_layout.HashCompactRowRange(
                      p_buf.Data(), 0, k, active_pair_seed, &jsonb_scratch);
                  if (Status st =
                          child_probes[PartitionOfHash(h)].AppendRecord(raw);
                      !st.ok()) {
                    Cleanup();
                    return st;
                  }
                  p_reader.Next();
                }
                if (!p_reader.status().ok()) {
                  Status err = p_reader.status();
                  Cleanup();
                  return err;
                }
              }

              ReleaseInMemoryBuild();

              for (size_t c = 0; c < kNumPartitions; ++c) {
                const bool has_cb = (child_builds[c].RecordCount() > 0);
                const bool has_cp = (child_probes[c].RecordCount() > 0);
                const bool keep =
                    (has_cb && (has_cp || build_outer)) ||
                    (has_cp && PreservesUnmatchedProbe());
                if (!keep) {
                  child_builds[c].Reset();
                  child_probes[c].Reset();
                  continue;
                }

                if (has_cb) {
                  if (Status st = child_builds[c].Flush(); !st.ok()) {
                    Cleanup();
                    return st;
                  }
                  tracker.RecordSpill(child_builds[c].TotalDiskBytes(), 1,
                                      child_builds[c].TotalUncompressedBytes());
                }
                if (has_cp) {
                  if (Status st = child_probes[c].Flush(); !st.ok()) {
                    Cleanup();
                    return st;
                  }
                  tracker.RecordSpill(child_probes[c].TotalDiskBytes(), 1,
                                      child_probes[c].TotalUncompressedBytes());
                }

                pending_pairs.push_back(PendingPair{std::move(child_builds[c]),
                                                    std::move(child_probes[c]),
                                                    active_pair_depth + 1});
              }

              split_triggered = true;
              break;
            }

            auto id_res = build_tuples->AppendSerializedRow(b_reader.Payload());
            if (!id_res.ok()) {
              Cleanup();
              return id_res.status();
            }
            const uint64_t row_id = id_res.value();
            next_in_chain.push_back(kNoNext);
            if (build_outer) {
              build_matched.push_back(0);
            }

            const uint8_t* row_ptr = build_tuples->RowPtr(row_id);
            const uint64_t h = build_layout.HashCompactRowRange(
                row_ptr, 0, k, active_pair_seed, &jsonb_scratch);
            LinkBuildRowInHt(this, row_id, h, row_ptr);
            SyncAuxTrackedBytes();

            b_reader.Next();
          }

          if (!split_triggered && !b_reader.status().ok()) {
            Status err = b_reader.status();
            Cleanup();
            return err;
          }
        }

        // Both build & probe local readers have exited scope cleanly.
        active_build_file.Reset();
        if (split_triggered) {
          active_probe_file.Reset();
          ReportTelemetry();
          break;
        }

        active_probe_reader = active_probe_file.NewReader();
        if (!active_probe_reader.status().ok()) {
          Status err = active_probe_reader.status();
          Cleanup();
          return err;
        }
        spilled_probe_batch_active = false;
        ReportTelemetry();
        spill_phase = SpillPhase::PROBE_ACTIVE_PAIR;
        break;
      }

      case SpillPhase::STREAM_EMPTY_PROBE_BUILD: {
        output->Reset();
        size_t out_row = 0;
        while (active_build_reader.Valid() && out_row < kStandardVectorSize) {
          if (build_cols > 0) {
            if (Status st = build_layout.DeserializeRowToChunkAt(
                    active_build_reader.Payload(), k, build_cols, output,
                    out_row, build_offset);
                !st.ok()) {
              Cleanup();
              return st;
            }
          }
          if (probe_cols > 0) {
            NullPadChunkCols(output, out_row, probe_offset, probe_cols);
          }
          ++out_row;
          active_build_reader.Next();
        }
        if (!active_build_reader.status().ok()) {
          Status err = active_build_reader.status();
          Cleanup();
          return err;
        }
        if (out_row > 0) {
          output->SetCardinality(out_row);
          return SourceResult::HAVE_MORE_OUTPUT;
        }

        active_build_reader = SequentialSpillFile::Reader{};
        active_build_file.Reset();
        spill_phase = SpillPhase::LOAD_NEXT_PAIR;
        break;
      }

      case SpillPhase::STREAM_EMPTY_BUILD_PROBE: {
        output->Reset();
        size_t out_row = 0;
        const bool is_anti = (join_type == JoinType::ANTI);
        const bool is_mark = (join_type == JoinType::MARK);
        const bool is_single = (join_type == JoinType::SINGLE);
        while (active_probe_reader.Valid() && out_row < kStandardVectorSize) {
          if (is_mark) {
            if (Status st = probe_layout.DeserializeRowToChunkAt(
                    active_probe_reader.Payload(), k, probe_cols, output,
                    out_row, 0);
                !st.ok()) {
              Cleanup();
              return st;
            }
            Vector& mark_out = output->data(probe_cols);
            if (mark_uncorrelated_equi && total_build_rows > 0 &&
                build_has_null_key) {
              mark_out.SetNull(out_row);
            } else {
              mark_out.SetBool(out_row, false);
            }
          } else if (is_single) {
            if (Status st = probe_layout.DeserializeRowToChunkAt(
                    active_probe_reader.Payload(), k, probe_cols, output,
                    out_row, 0);
                !st.ok()) {
              Cleanup();
              return st;
            }
            if (build_cols > 0) {
              NullPadChunkCols(output, out_row, probe_cols, build_cols);
            }
          } else {
            if (!is_anti && build_cols > 0) {
              NullPadChunkCols(output, out_row, build_offset, build_cols);
            }
            if (Status st = probe_layout.DeserializeRowToChunkAt(
                    active_probe_reader.Payload(), k, probe_cols, output,
                    out_row, is_anti ? 0 : probe_offset);
                !st.ok()) {
              Cleanup();
              return st;
            }
          }
          ++out_row;
          active_probe_reader.Next();
        }
        if (!active_probe_reader.status().ok()) {
          Status err = active_probe_reader.status();
          Cleanup();
          return err;
        }
        if (out_row > 0) {
          output->SetCardinality(out_row);
          return SourceResult::HAVE_MORE_OUTPUT;
        }

        active_probe_reader = SequentialSpillFile::Reader{};
        active_probe_file.Reset();
        spill_phase = SpillPhase::LOAD_NEXT_PAIR;
        break;
      }

      case SpillPhase::PROBE_ACTIVE_PAIR: {
        if (!spilled_probe_batch_active) {
          spilled_probe_chunk.Reset();
          size_t p_rows = 0;
          while (active_probe_reader.Valid() && p_rows < kStandardVectorSize) {
            if (Status st = probe_layout.DeserializeRowToChunkAt(
                    active_probe_reader.Payload(), 0,
                    probe_layout.column_count(), &spilled_probe_chunk, p_rows,
                    0);
                !st.ok()) {
              Cleanup();
              return st;
            }
            ++p_rows;
            active_probe_reader.Next();
          }
          if (!active_probe_reader.status().ok()) {
            Status err = active_probe_reader.status();
            Cleanup();
            return err;
          }

          if (p_rows == 0) {
            active_probe_reader = SequentialSpillFile::Reader{};
            active_probe_file.Reset();

            // Release hash index immediately; retain `build_tuples` +
            // `build_matched` only when `build_outer` needs unmatched emission.
            build_ht.Reset();
            std::vector<KeyBucket>().swap(key_buckets);
            std::vector<uint64_t>().swap(next_in_chain);
            SyncAuxTrackedBytes();

            if (build_outer) {
              active_unmatched_build_cursor = 0;
              spill_phase = SpillPhase::EMIT_UNMATCHED_BUILD;
            } else {
              ReleaseInMemoryBuild();
              spill_phase = SpillPhase::LOAD_NEXT_PAIR;
            }
            break;
          }

          spilled_probe_chunk.SetCardinality(p_rows);
          spilled_probe_batch_active = true;
        }

        const std::span<const Vector> key_span =
            spilled_probe_chunk.columns().subspan(0, k);
        const std::span<const Vector> payload_span =
            spilled_probe_chunk.columns().subspan(k, probe_cols);

        auto probe_res = ProbeBatch(
            key_span, payload_span, spilled_probe_chunk.size(), output,
            active_pair_seed, &spilled_probe_local,
            build_outer ? &build_matched : nullptr);
        if (!probe_res.ok()) {
          Cleanup();
          return probe_res.status();
        }
        if (probe_res.value() != OperatorResult::HAVE_MORE_OUTPUT) {
          spilled_probe_batch_active = false;
        }
        if (output->size() > 0) {
          return SourceResult::HAVE_MORE_OUTPUT;
        }
        break;
      }

      case SpillPhase::EMIT_UNMATCHED_BUILD: {
        output->Reset();
        size_t out_row = 0;
        const uint64_t b_count =
            (build_tuples != nullptr) ? build_tuples->RowCount() : 0;

        while (active_unmatched_build_cursor < b_count &&
               out_row < kStandardVectorSize) {
          if ((active_unmatched_build_cursor % kCancelCheckStride) == 0 &&
              exec_ctx != nullptr) {
            if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
              Cleanup();
              return st;
            }
          }
          const uint64_t b_idx = active_unmatched_build_cursor++;
          if (build_matched[static_cast<size_t>(b_idx)] != 0) {
            continue;
          }
          if (build_cols > 0) {
            build_layout.WriteCompactRowToChunkAt(
                build_tuples->RowPtr(b_idx), k, build_cols, output, out_row,
                build_offset);
          }
          if (probe_cols > 0) {
            NullPadChunkCols(output, out_row, probe_offset, probe_cols);
          }
          ++out_row;
        }

        if (out_row > 0) {
          output->SetCardinality(out_row);
          return SourceResult::HAVE_MORE_OUTPUT;
        }

        ReleaseInMemoryBuild();
        spill_phase = SpillPhase::LOAD_NEXT_PAIR;
        break;
      }

      case SpillPhase::STREAM_NULL_KEY_BUILD: {
        output->Reset();
        size_t out_row = 0;
        while (null_key_build_reader.Valid() && out_row < kStandardVectorSize) {
          if (build_cols > 0) {
            if (Status st = build_layout.DeserializeRowToChunkAt(
                    null_key_build_reader.Payload(), k, build_cols, output,
                    out_row, build_offset);
                !st.ok()) {
              Cleanup();
              return st;
            }
          }
          if (probe_cols > 0) {
            NullPadChunkCols(output, out_row, probe_offset, probe_cols);
          }
          ++out_row;
          null_key_build_reader.Next();
        }
        if (!null_key_build_reader.status().ok()) {
          Status err = null_key_build_reader.status();
          Cleanup();
          return err;
        }
        if (out_row > 0) {
          output->SetCardinality(out_row);
          return SourceResult::HAVE_MORE_OUTPUT;
        }

        null_key_build_reader = SequentialSpillFile::Reader{};
        null_key_build_file.Reset();
        Cleanup();
        return SourceResult::FINISHED;
      }

      case SpillPhase::DONE:
        Cleanup();
        return SourceResult::FINISHED;
    }
  }
}

// =============================================================================
// HashJoinBuildSink
// =============================================================================

HashJoinBuildSink::HashJoinBuildSink(
    std::shared_ptr<HashJoinState> state,
    std::vector<std::unique_ptr<BoundExpr>> build_keys,
    const ExecContext* exec_ctx)
    : state_(std::move(state)),
      build_keys_(std::move(build_keys)),
      exec_ctx_(exec_ctx) {
  if (state_ == nullptr) {
    return;
  }

  if (state_->exec_ctx == nullptr && exec_ctx_ != nullptr) {
    state_->exec_ctx = exec_ctx_;
  }

  std::vector<LogicalType> k_types;
  k_types.reserve(build_keys_.size());
  for (const auto& ke : build_keys_) {
    k_types.push_back((ke != nullptr) ? ke->return_type
                                      : LogicalType{TypeId::SQL_NULL});
  }
  state_->InitLayouts(std::move(k_types));
}

Status HashJoinBuildSink::TransitionBuildToSpill(std::string* jsonb_scratch,
                                                 std::string* spill_buf) {
  state_->build_partitions.clear();
  state_->build_partitions.reserve(HashJoinState::kNumPartitions);
  const bool compress = SpillCompressionEnabled(exec_ctx_);
  for (size_t p = 0; p < HashJoinState::kNumPartitions; ++p) {
    state_->build_partitions.emplace_back(
        state_->spill_dir, fmt::format("hj_b_d0_p{}", p), compress);
  }
  if (state_->build_outer) {
    state_->null_key_build_file.Configure(state_->spill_dir, "hj_b_null",
                                          compress);
  }

  const RowLayout& build_layout = state_->build_layout;
  const TupleDataCollection& tuples = *state_->build_tuples;
  const size_t k = state_->key_types.size();
  const uint64_t seed0 = HashSeedForDepth(0);

  // When Runtime Filters are enabled on this join, initialize incremental
  // Min/Max + saturation-guarded Bloom filters before discarding `build_tuples`
  // so rows already buffered in RAM are captured alongside subsequent spilled
  // batches.
  const bool track_spilled_rf =
      (exec_ctx_ != nullptr && exec_ctx_->enable_runtime_filter &&
       exec_ctx_->runtime_filters != nullptr && !state_->rf_builds.empty());
  if (track_spilled_rf && state_->spilled_rf_states.empty()) {
    state_->spilled_rf_states.reserve(state_->rf_builds.size());
    for (const RuntimeFilterBuildSpec& spec : state_->rf_builds) {
      auto rf = std::make_shared<RuntimeFilterState>(
          spec.filter_id, state_->key_types[spec.build_key_idx],
          exec_ctx_->memory_manager, state_->tracker.work_mem_bytes());
      rf->BeginIncrementalSpilled(state_->tracker.work_mem_bytes());
      state_->spilled_rf_states.push_back(std::move(rf));
    }
  }

  auto read_compact_key = [&](const uint8_t* ptr, size_t col) -> Value {
    const LogicalType t = build_layout.types()[col];
    switch (t.id) {
      case TypeId::BOOLEAN:
        return Value::MakeBool(build_layout.GetBool(ptr, col));
      case TypeId::INT4:
        return Value::MakeInt4(build_layout.GetInt4(ptr, col));
      case TypeId::INT8:
        return Value::MakeInt8(build_layout.GetInt8(ptr, col));
      case TypeId::FLOAT8:
        return Value::MakeFloat8(build_layout.GetFloat8(ptr, col));
      case TypeId::NUMERIC:
        return Value::MakeNumeric(build_layout.GetNumeric(ptr, col),
                                  t.precision, t.scale);
      case TypeId::DATE:
        return Value::MakeDate(build_layout.GetDate(ptr, col));
      case TypeId::TIMESTAMP:
        return Value::MakeTimestamp(build_layout.GetTimestamp(ptr, col));
      case TypeId::TIMESTAMPTZ:
        return Value::MakeTimestampTz(build_layout.GetTimestampTz(ptr, col));
      case TypeId::INTERVAL:
        return Value::MakeInterval(build_layout.GetInterval(ptr, col));
      case TypeId::UUID:
        return Value::MakeUuid(build_layout.GetUuid(ptr, col));
      case TypeId::TEXT:
        return Value::MakeText(std::string(build_layout.GetStringView(ptr, col)));
      case TypeId::BYTEA:
        return Value::MakeBytea(
            std::string(build_layout.GetStringView(ptr, col)));
      case TypeId::JSONB:
        return Value::MakeJsonb(
            std::string(build_layout.GetStringView(ptr, col)));
      case TypeId::ARRAY:
      case TypeId::STRUCT: {
        auto res = RowCodec::DecodeCompositeCell(
            t, build_layout.GetStringView(ptr, col));
        return res.ok() ? std::move(res).value() : Value::Null(t);
      }
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        return Value::Null();
    }
    return Value::Null();
  };

  for (uint64_t row_id = 0; row_id < tuples.RowCount(); ++row_id) {
    if ((row_id % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const uint8_t* ptr = tuples.RowPtr(row_id);
    if (Status st = build_layout.SerializeRow(ptr, spill_buf); !st.ok()) {
      return st;
    }

    if (CompactBuildRowHasDisqualifiedNullKey(build_layout, ptr, k,
                                              state_->null_safe_keys)) {
      if (state_->build_outer) {
        if (Status st = state_->null_key_build_file.AppendRecord(*spill_buf);
            !st.ok()) {
          return st;
        }
      }
      continue;
    }

    if (!state_->spilled_rf_states.empty()) {
      for (size_t idx = 0; idx < state_->rf_builds.size(); ++idx) {
        const size_t kcol = state_->rf_builds[idx].build_key_idx;
        if (!RowLayout::IsNull(ptr, kcol)) {
          const uint64_t kh = build_layout.HashCompactRowRange(
              ptr, kcol, 1, /*seed=*/0, jsonb_scratch);
          state_->spilled_rf_states[idx]->AddIncrementalKey(
              read_compact_key(ptr, kcol), kh);
        }
      }
    }

    const uint64_t h =
        build_layout.HashCompactRowRange(ptr, 0, k, seed0, jsonb_scratch);
    if (Status st =
            state_->build_partitions[PartitionOfHash(h)].AppendRecord(
                *spill_buf);
        !st.ok()) {
      return st;
    }
  }

  state_->ReleaseInMemoryBuild();
  state_->spilled = true;
  return Status::Ok();
}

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

  if (exec_ctx_ != nullptr) {
    if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  std::vector<Vector> key_vecs;
  if (Status st =
          EvaluateKeyExpressions(build_keys_, chunk, &key_vecs, exec_ctx_);
      !st.ok()) {
    state_->Cleanup();
    return st;
  }

  // Assemble zero-copy `[key_vecs..., build_cols...]` span once per chunk.
  std::vector<Vector> combined_cols;
  combined_cols.reserve(key_vecs.size() + chunk.column_count());
  for (const Vector& kv : key_vecs) {
    combined_cols.push_back(kv);
  }
  for (size_t c = 0; c < chunk.column_count(); ++c) {
    combined_cols.push_back(chunk.data(c));
  }

  const uint64_t seed0 = HashSeedForDepth(0);
  std::string jsonb_scratch;
  std::string spill_buf;

  for (size_t r = 0; r < row_count; ++r) {
    ++state_->total_build_rows;
    const bool has_null =
        RowHasDisqualifiedNullKey(key_vecs, r, state_->null_safe_keys);

    if (has_null) {
      state_->build_has_null_key = true;
      if (!state_->build_outer) {
        continue;
      }

      if (state_->spilled) {
        if (Status st = state_->build_layout.SerializeVectorTuple(
                combined_cols, r, &spill_buf);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        if (Status st = state_->null_key_build_file.AppendRecord(spill_buf);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        continue;
      }

      (void)state_->build_tuples->AppendRowFromVectors(combined_cols, r);
      state_->next_in_chain.push_back(HashJoinState::kNoNext);
      state_->build_matched.push_back(0);
      state_->SyncAuxTrackedBytes();

      if (!state_->spill_dir.empty() && state_->tracker.ShouldSpill()) {
        if (Status st = TransitionBuildToSpill(&jsonb_scratch, &spill_buf);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
      }
      continue;
    }

    const uint64_t h =
        state_->key_layout.HashVectorTuple(key_vecs, r, seed0, &jsonb_scratch);

    auto feed_spilled_rfs = [&](size_t row) {
      if (state_->spilled_rf_states.empty()) {
        return;
      }
      for (size_t idx = 0; idx < state_->rf_builds.size(); ++idx) {
        const size_t kcol = state_->rf_builds[idx].build_key_idx;
        const Vector& kv = key_vecs[kcol];
        if (kv.type().id != TypeId::SQL_NULL && !kv.IsNull(row)) {
          const std::span<const Vector> sp(&kv, 1);
          const uint64_t kh =
              state_->spilled_rf_states[idx]->single_key_layout.HashVectorTuple(
                  sp, row, /*seed=*/0, &jsonb_scratch);
          state_->spilled_rf_states[idx]->AddIncrementalKey(kv.GetValue(row),
                                                            kh);
        }
      }
    };

    if (state_->spilled) {
      feed_spilled_rfs(r);
      if (Status st = state_->build_layout.SerializeVectorTuple(
              combined_cols, r, &spill_buf);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      if (Status st =
              state_->build_partitions[PartitionOfHash(h)].AppendRecord(
                  spill_buf);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      continue;
    }

    // Check `ShouldSpill` BEFORE doubling `build_ht`.
    if (!state_->spill_dir.empty() && state_->build_tuples->RowCount() > 0 &&
        state_->tracker.ShouldSpill(state_->build_ht.NextGrowthBytes() + 32)) {
      if (Status st = TransitionBuildToSpill(&jsonb_scratch, &spill_buf);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      feed_spilled_rfs(r);
      if (Status st = state_->build_layout.SerializeVectorTuple(
              combined_cols, r, &spill_buf);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      if (Status st =
              state_->build_partitions[PartitionOfHash(h)].AppendRecord(
                  spill_buf);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      continue;
    }

    const uint64_t row_id =
        state_->build_tuples->AppendRowFromVectors(combined_cols, r);
    state_->next_in_chain.push_back(HashJoinState::kNoNext);
    if (state_->build_outer) {
      state_->build_matched.push_back(0);
    }
    LinkBuildRowInHt(state_.get(), row_id, h,
                     state_->build_tuples->RowPtr(row_id));
    state_->SyncAuxTrackedBytes();

    // Post-append check for wide varlen build rows (row `r` is already inside
    // `build_tuples`, so `TransitionBuildToSpill` migrates it without
    // duplicating it).
    if (!state_->spill_dir.empty() && state_->tracker.ShouldSpill()) {
      if (Status st = TransitionBuildToSpill(&jsonb_scratch, &spill_buf);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
    }
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status HashJoinBuildSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashJoinBuildSink::Finalize called with null state");
  }

  if (state_->spilled) {
    for (SequentialSpillFile& part : state_->build_partitions) {
      if (part.RecordCount() > 0) {
        if (Status st = part.Flush(); !st.ok()) {
          state_->Cleanup();
          return st;
        }
        state_->tracker.RecordSpill(part.TotalDiskBytes(), 1,
                                    part.TotalUncompressedBytes());
      }
    }
    if (state_->null_key_build_file.RecordCount() > 0) {
      if (Status st = state_->null_key_build_file.Flush(); !st.ok()) {
        state_->Cleanup();
        return st;
      }
      state_->tracker.RecordSpill(
          state_->null_key_build_file.TotalDiskBytes(), 1,
          state_->null_key_build_file.TotalUncompressedBytes());
    }
  }

  if (exec_ctx_ != nullptr && exec_ctx_->enable_runtime_filter &&
      exec_ctx_->runtime_filters != nullptr && !state_->rf_builds.empty()) {
    if (state_->spilled) {
      for (size_t idx = 0; idx < state_->rf_builds.size(); ++idx) {
        std::shared_ptr<RuntimeFilterState> rf;
        if (idx < state_->spilled_rf_states.size() &&
            state_->spilled_rf_states[idx] != nullptr) {
          rf = state_->spilled_rf_states[idx];
        } else {
          rf = std::make_shared<RuntimeFilterState>(
              state_->rf_builds[idx].filter_id,
              state_->key_types[state_->rf_builds[idx].build_key_idx],
              exec_ctx_->memory_manager, state_->tracker.work_mem_bytes());
        }
        rf->total_build_rows = state_->total_build_rows;
        rf->published = true;
        exec_ctx_->runtime_filters->Publish(rf->filter_id, std::move(rf));
      }
    } else if (state_->build_tuples != nullptr) {
      for (const RuntimeFilterBuildSpec& spec : state_->rf_builds) {
        auto rf = std::make_shared<RuntimeFilterState>(
            spec.filter_id, state_->key_types[spec.build_key_idx],
            exec_ctx_->memory_manager, state_->tracker.work_mem_bytes());
        rf->BuildFromInMemoryBuild(
            state_->build_layout, *state_->build_tuples, spec.build_key_idx,
            state_->total_build_rows, state_->key_buckets.size(),
            state_->null_safe_keys, state_->key_types.size(),
            state_->tracker.work_mem_bytes());
        exec_ctx_->runtime_filters->Publish(spec.filter_id, std::move(rf));
      }
    }
  }

  state_->ReportTelemetry();
  state_->build_finalized = true;
  return Status::Ok();
}

std::unique_ptr<HashJoinBuildSink> HashJoinBuildSink::CreateWorkerSink() const {
  auto local = std::make_shared<HashJoinState>(exec_ctx_, /*tel=*/nullptr,
                                               /*node=*/nullptr);
  local->join_type = state_->join_type;
  local->build_outer = state_->build_outer;
  local->probe_outer = state_->probe_outer;
  local->output_build_first = state_->output_build_first;
  local->null_safe_keys = state_->null_safe_keys;
  local->mark_null_aware = state_->mark_null_aware;
  local->mark_uncorrelated_equi = state_->mark_uncorrelated_equi;
  local->build_types = state_->build_types;
  local->probe_types = state_->probe_types;
  local->output_types = state_->output_types;
  local->rf_builds = state_->rf_builds;

  std::vector<std::unique_ptr<BoundExpr>> cloned_keys;
  cloned_keys.reserve(build_keys_.size());
  for (const auto& k : build_keys_) {
    cloned_keys.push_back(k ? k->Clone() : nullptr);
  }
  return std::make_unique<HashJoinBuildSink>(std::move(local),
                                             std::move(cloned_keys), exec_ctx_);
}

Status HashJoinState::CombineBuildStates(
    std::vector<std::shared_ptr<HashJoinState>>* local_states) {
  if (local_states == nullptr || local_states->empty()) {
    return Status::Ok();
  }

  // Always check cancellation before starting the combine phase.
  if (exec_ctx != nullptr) {
    if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
      for (auto& l : *local_states) {
        if (l) {
          l->Cleanup();
        }
      }
      Cleanup();
      return st;
    }
  }

  bool any_spilled = spilled;
  for (const auto& local : *local_states) {
    if (local == nullptr) {
      continue;
    }
    total_build_rows += local->total_build_rows;
    build_has_null_key = build_has_null_key || local->build_has_null_key;
    any_spilled = any_spilled || local->spilled;
    if (telemetry != nullptr && plan_node != nullptr &&
        local->tracker.peak_bytes() > 0) {
      telemetry->RecordMemoryStats(plan_node, local->tracker.peak_bytes(), 0,
                                   0);
    }
  }

  const size_t k = key_types.size();
  const uint64_t seed0 = HashSeedForDepth(0);
  std::string jsonb_scratch;
  std::string spill_buf;

  const bool track_spilled_rf =
      (exec_ctx != nullptr && exec_ctx->enable_runtime_filter &&
       exec_ctx->runtime_filters != nullptr && !rf_builds.empty());

  auto read_compact_key = [&](const uint8_t* ptr, size_t col) -> Value {
    const LogicalType t = build_layout.types()[col];
    switch (t.id) {
      case TypeId::BOOLEAN:
        return Value::MakeBool(build_layout.GetBool(ptr, col));
      case TypeId::INT4:
        return Value::MakeInt4(build_layout.GetInt4(ptr, col));
      case TypeId::INT8:
        return Value::MakeInt8(build_layout.GetInt8(ptr, col));
      case TypeId::FLOAT8:
        return Value::MakeFloat8(build_layout.GetFloat8(ptr, col));
      case TypeId::NUMERIC:
        return Value::MakeNumeric(build_layout.GetNumeric(ptr, col),
                                  t.precision, t.scale);
      case TypeId::DATE:
        return Value::MakeDate(build_layout.GetDate(ptr, col));
      case TypeId::TIMESTAMP:
        return Value::MakeTimestamp(build_layout.GetTimestamp(ptr, col));
      case TypeId::TIMESTAMPTZ:
        return Value::MakeTimestampTz(build_layout.GetTimestampTz(ptr, col));
      case TypeId::INTERVAL:
        return Value::MakeInterval(build_layout.GetInterval(ptr, col));
      case TypeId::UUID:
        return Value::MakeUuid(build_layout.GetUuid(ptr, col));
      case TypeId::TEXT:
        return Value::MakeText(std::string(build_layout.GetStringView(ptr, col)));
      case TypeId::BYTEA:
        return Value::MakeBytea(
            std::string(build_layout.GetStringView(ptr, col)));
      case TypeId::JSONB:
        return Value::MakeJsonb(
            std::string(build_layout.GetStringView(ptr, col)));
      case TypeId::ARRAY:
      case TypeId::STRUCT: {
        auto res = RowCodec::DecodeCompositeCell(
            t, build_layout.GetStringView(ptr, col));
        return res.ok() ? std::move(res).value() : Value::Null(t);
      }
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        return Value::Null();
    }
    return Value::Null();
  };

  auto ensure_global_spill_ready = [&]() -> Status {
    if (spilled) {
      return Status::Ok();
    }
    build_partitions.clear();
    build_partitions.reserve(kNumPartitions);
    const bool compress = SpillCompressionEnabled(exec_ctx);
    for (size_t p = 0; p < kNumPartitions; ++p) {
      build_partitions.emplace_back(spill_dir, fmt::format("hj_b_d0_p{}", p),
                                    compress);
    }
    if (build_outer) {
      null_key_build_file.Configure(spill_dir, "hj_b_null", compress);
    }
    if (track_spilled_rf && spilled_rf_states.empty()) {
      spilled_rf_states.reserve(rf_builds.size());
      for (const RuntimeFilterBuildSpec& spec : rf_builds) {
        auto rf = std::make_shared<RuntimeFilterState>(
            spec.filter_id, key_types[spec.build_key_idx],
            exec_ctx->memory_manager, tracker.work_mem_bytes());
        rf->BeginIncrementalSpilled(tracker.work_mem_bytes());
        spilled_rf_states.push_back(std::move(rf));
      }
    }

    // Migrate any rows already merged into global `build_tuples` into the
    // 16 spill partitions before releasing in-memory build RAM.
    if (build_tuples != nullptr) {
      for (uint64_t row_id = 0; row_id < build_tuples->RowCount(); ++row_id) {
        const uint8_t* ptr = build_tuples->RowPtr(row_id);
        if (Status st = build_layout.SerializeRow(ptr, &spill_buf); !st.ok()) {
          return st;
        }
        if (CompactBuildRowHasDisqualifiedNullKey(build_layout, ptr, k,
                                                  null_safe_keys)) {
          if (build_outer) {
            if (Status st = null_key_build_file.AppendRecord(spill_buf);
                !st.ok()) {
              return st;
            }
          }
          continue;
        }
        if (!spilled_rf_states.empty()) {
          for (size_t idx = 0; idx < rf_builds.size(); ++idx) {
            const size_t kcol = rf_builds[idx].build_key_idx;
            if (!RowLayout::IsNull(ptr, kcol)) {
              const uint64_t kh = build_layout.HashCompactRowRange(
                  ptr, kcol, 1, /*seed=*/0, &jsonb_scratch);
              spilled_rf_states[idx]->AddIncrementalKey(
                  read_compact_key(ptr, kcol), kh);
            }
          }
        }
        const uint64_t h = build_layout.HashCompactRowRange(
            ptr, 0, k, seed0, &jsonb_scratch);
        if (Status st =
                build_partitions[PartitionOfHash(h)].AppendRecord(spill_buf);
            !st.ok()) {
          return st;
        }
      }
    }

    ReleaseInMemoryBuild();
    spilled = true;
    return Status::Ok();
  };

  auto spill_local_into_global = [&](HashJoinState* local) -> Status {
    if (Status st = ensure_global_spill_ready(); !st.ok()) {
      return st;
    }

    if (local->spilled) {
      // Concatenate each matching partition `[0..15]` into the single global
      // `build_partitions[p]` and immediately unlink the local file.
      for (size_t p = 0; p < local->build_partitions.size() &&
                         p < build_partitions.size();
           ++p) {
        SequentialSpillFile& src_part = local->build_partitions[p];
        if (src_part.RecordCount() == 0) {
          src_part.Reset();
          continue;
        }
        if (Status st = src_part.Flush(); !st.ok()) {
          return st;
        }
        SequentialSpillFile::Reader reader = src_part.NewReader();
        while (reader.Valid()) {
          if (Status st = build_partitions[p].AppendRecord(reader.Payload());
              !st.ok()) {
            return st;
          }
          reader.Next();
        }
        if (!reader.status().ok()) {
          return reader.status();
        }
        reader = SequentialSpillFile::Reader{};
        src_part.Reset();
      }

      if (build_outer && local->null_key_build_file.RecordCount() > 0) {
        if (Status st = local->null_key_build_file.Flush(); !st.ok()) {
          return st;
        }
        SequentialSpillFile::Reader reader =
            local->null_key_build_file.NewReader();
        while (reader.Valid()) {
          if (Status st = null_key_build_file.AppendRecord(reader.Payload());
              !st.ok()) {
            return st;
          }
          reader.Next();
        }
        if (!reader.status().ok()) {
          return reader.status();
        }
        reader = SequentialSpillFile::Reader{};
        local->null_key_build_file.Reset();
      }

      if (!spilled_rf_states.empty()) {
        for (size_t idx = 0; idx < spilled_rf_states.size() &&
                             idx < local->spilled_rf_states.size();
             ++idx) {
          if (local->spilled_rf_states[idx] != nullptr) {
            spilled_rf_states[idx]->MergeFrom(*local->spilled_rf_states[idx]);
          }
        }
      }
      return Status::Ok();
    }

    // Local worker did not spill: stream its in-memory `build_tuples` directly
    // into global spilled partitions + spilled runtime filters.
    if (local->build_tuples != nullptr) {
      const uint64_t lcount = local->build_tuples->RowCount();
      for (uint64_t row_id = 0; row_id < lcount; ++row_id) {
        if ((row_id % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
          if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
            return st;
          }
        }
        const uint8_t* ptr = local->build_tuples->RowPtr(row_id);
        if (Status st = build_layout.SerializeRow(ptr, &spill_buf); !st.ok()) {
          return st;
        }
        if (CompactBuildRowHasDisqualifiedNullKey(build_layout, ptr, k,
                                                  null_safe_keys)) {
          if (build_outer) {
            if (Status st = null_key_build_file.AppendRecord(spill_buf);
                !st.ok()) {
              return st;
            }
          }
          continue;
        }
        if (!spilled_rf_states.empty()) {
          for (size_t idx = 0; idx < rf_builds.size(); ++idx) {
            const size_t kcol = rf_builds[idx].build_key_idx;
            if (!RowLayout::IsNull(ptr, kcol)) {
              const uint64_t kh = build_layout.HashCompactRowRange(
                  ptr, kcol, 1, /*seed=*/0, &jsonb_scratch);
              spilled_rf_states[idx]->AddIncrementalKey(
                  read_compact_key(ptr, kcol), kh);
            }
          }
        }
        const uint64_t h = build_layout.HashCompactRowRange(
            ptr, 0, k, seed0, &jsonb_scratch);
        if (Status st =
                build_partitions[PartitionOfHash(h)].AppendRecord(spill_buf);
            !st.ok()) {
          return st;
        }
      }
    }
    return Status::Ok();
  };

  if (any_spilled) {
    for (auto& local : *local_states) {
      if (local == nullptr) {
        continue;
      }
      Status st = spill_local_into_global(local.get());
      local->Cleanup();
      if (!st.ok()) {
        for (auto& rem : *local_states) {
          if (rem) {
            rem->Cleanup();
          }
        }
        Cleanup();
        return st;
      }
    }
    return Status::Ok();
  }

  // In-memory fast merge path (falling back seamlessly to spill mid-merge if
  // combined resident bytes cross `work_mem`).
  for (auto& local : *local_states) {
    if (local == nullptr) {
      continue;
    }

    if (spilled) {
      Status st = spill_local_into_global(local.get());
      local->Cleanup();
      if (!st.ok()) {
        for (auto& rem : *local_states) {
          if (rem) {
            rem->Cleanup();
          }
        }
        Cleanup();
        return st;
      }
      continue;
    }

    if (local->build_tuples != nullptr) {
      const uint64_t lcount = local->build_tuples->RowCount();
      for (uint64_t row_id = 0; row_id < lcount; ++row_id) {
        if ((row_id % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
          if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
            for (auto& rem : *local_states) {
              if (rem) {
                rem->Cleanup();
              }
            }
            Cleanup();
            return st;
          }
        }

        const uint8_t* src_ptr = local->build_tuples->RowPtr(row_id);
        const bool has_null = CompactBuildRowHasDisqualifiedNullKey(
            build_layout, src_ptr, k, null_safe_keys);

        if (spilled) {
          if (Status st = build_layout.SerializeRow(src_ptr, &spill_buf);
              !st.ok()) {
            Cleanup();
            return st;
          }
          if (has_null) {
            if (build_outer) {
              if (Status st = null_key_build_file.AppendRecord(spill_buf);
                  !st.ok()) {
                Cleanup();
                return st;
              }
            }
          } else {
            if (!spilled_rf_states.empty()) {
              for (size_t idx = 0; idx < rf_builds.size(); ++idx) {
                const size_t kcol = rf_builds[idx].build_key_idx;
                if (!RowLayout::IsNull(src_ptr, kcol)) {
                  const uint64_t kh = build_layout.HashCompactRowRange(
                      src_ptr, kcol, 1, /*seed=*/0, &jsonb_scratch);
                  spilled_rf_states[idx]->AddIncrementalKey(
                      read_compact_key(src_ptr, kcol), kh);
                }
              }
            }
            const uint64_t h = build_layout.HashCompactRowRange(
                src_ptr, 0, k, seed0, &jsonb_scratch);
            if (Status st = build_partitions[PartitionOfHash(h)].AppendRecord(
                    spill_buf);
                !st.ok()) {
              Cleanup();
              return st;
            }
          }
          continue;
        }

        if (!spill_dir.empty() && build_tuples->RowCount() > 0 &&
            tracker.ShouldSpill(build_ht.NextGrowthBytes() + 32)) {
          if (Status st = ensure_global_spill_ready(); !st.ok()) {
            for (auto& rem : *local_states) {
              if (rem) {
                rem->Cleanup();
              }
            }
            Cleanup();
            return st;
          }
          // Re-process this `row_id` via the spilled branch above.
          --row_id;
          continue;
        }

        const uint64_t new_id = build_tuples->AppendCompactRow(src_ptr);
        next_in_chain.push_back(kNoNext);
        if (build_outer) {
          build_matched.push_back(0);
        }
        if (!has_null) {
          const uint8_t* dst_ptr = build_tuples->RowPtr(new_id);
          const uint64_t h = build_layout.HashCompactRowRange(
              dst_ptr, 0, k, seed0, &jsonb_scratch);
          LinkBuildRowInHt(this, new_id, h, dst_ptr);
        }
        SyncAuxTrackedBytes();
      }
    }

    local->Cleanup();
  }

  return Status::Ok();
}

Status HashJoinBuildSink::CombineWorkerSinks(
    std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks) {
  if (state_ == nullptr || worker_sinks == nullptr) {
    return Status::Ok();
  }
  std::vector<std::shared_ptr<HashJoinState>> locals;
  locals.reserve(worker_sinks->size());
  for (auto& s : *worker_sinks) {
    if (auto* b = dynamic_cast<HashJoinBuildSink*>(s.get())) {
      locals.push_back(b->state_);
    }
  }
  return state_->CombineBuildStates(&locals);
}

// =============================================================================
// HashJoinProbeOp
// =============================================================================

HashJoinProbeOp::HashJoinProbeOp(
    std::shared_ptr<HashJoinState> state,
    std::vector<std::unique_ptr<BoundExpr>> probe_keys,
    std::unique_ptr<BoundExpr> residual_condition, const ExecContext* exec_ctx,
    bool owns_shared_cleanup, std::vector<uint8_t>* local_build_matched)
    : state_(std::move(state)),
      probe_keys_(std::move(probe_keys)),
      exec_ctx_(exec_ctx),
      owns_shared_cleanup_(owns_shared_cleanup),
      local_build_matched_(local_build_matched) {
  if (state_ != nullptr) {
    // Only the primary owner initializes shared state fields; parallel worker
    // clones (`!owns_shared_cleanup_`) never mutate `state_`.
    if (owns_shared_cleanup_) {
      if (state_->exec_ctx == nullptr && exec_ctx_ != nullptr) {
        state_->exec_ctx = exec_ctx_;
      }
      if (residual_condition != nullptr) {
        state_->residual_condition = std::move(residual_condition);
      }
      state_->InitResidualChunk();
    }
    state_->InitResidualChunkFor(&probe_local_.cand_chunk);
  }
}

std::unique_ptr<HashJoinProbeOp> HashJoinProbeOp::CloneForWorker(
    std::vector<uint8_t>* local_build_matched) const {
  std::vector<std::unique_ptr<BoundExpr>> cloned_keys;
  cloned_keys.reserve(probe_keys_.size());
  for (const auto& k : probe_keys_) {
    cloned_keys.push_back(k ? k->Clone() : nullptr);
  }
  return std::make_unique<HashJoinProbeOp>(
      state_, std::move(cloned_keys), /*residual_condition=*/nullptr, exec_ctx_,
      /*owns_shared_cleanup=*/false, local_build_matched);
}

Result<OperatorResult> HashJoinProbeOp::PartitionSpilledProbeBatch(
    const DataChunk& input, DataChunk* output) {
  if (state_->probe_partitions.empty()) {
    state_->probe_partitions.reserve(HashJoinState::kNumPartitions);
    const bool compress = SpillCompressionEnabled(exec_ctx_);
    for (size_t p = 0; p < HashJoinState::kNumPartitions; ++p) {
      state_->probe_partitions.emplace_back(
          state_->spill_dir, fmt::format("hj_p_d0_p{}", p), compress);
    }
    if (state_->build_outer && state_->probe_outer) {
      state_->unmatched_probe_file.Configure(state_->spill_dir,
                                             "hj_p_unmatched", compress);
    }
  }

  std::vector<Vector> key_vecs;
  if (Status st =
          EvaluateKeyExpressions(probe_keys_, input, &key_vecs, exec_ctx_);
      !st.ok()) {
    return st;
  }

  std::vector<Vector> combined_probe;
  combined_probe.reserve(key_vecs.size() + input.column_count());
  for (const Vector& kv : key_vecs) {
    combined_probe.push_back(kv);
  }
  for (size_t c = 0; c < input.column_count(); ++c) {
    combined_probe.push_back(input.data(c));
  }

  const size_t build_cols = state_->build_types.size();
  const size_t probe_cols = state_->probe_types.size();
  const size_t build_offset = state_->output_build_first ? 0 : probe_cols;
  const size_t probe_offset = state_->output_build_first ? build_cols : 0;
  const uint64_t seed0 = HashSeedForDepth(0);
  const size_t input_count = input.size();

  std::string jsonb_scratch;
  std::string spill_buf;
  size_t out_row = 0;

  for (size_t r = 0; r < input_count; ++r) {
    const bool has_null =
        RowHasDisqualifiedNullKey(key_vecs, r, state_->null_safe_keys);
    size_t part_idx = 0;
    bool build_empty = has_null || (state_->total_build_rows == 0);

    if (!build_empty) {
      const uint64_t h = state_->key_layout.HashVectorTuple(key_vecs, r, seed0,
                                                            &jsonb_scratch);
      part_idx = PartitionOfHash(h);
      build_empty = (state_->build_partitions[part_idx].RecordCount() == 0);
    }

    if (build_empty) {
      if (state_->join_type == JoinType::ANTI) {
        CopyVectorSpanRowToChunk(input.columns(), r, output, out_row, 0);
        ++out_row;
      } else if (state_->join_type == JoinType::MARK) {
        CopyVectorSpanRowToChunk(input.columns(), r, output, out_row, 0);
        Vector& mark_out = output->data(probe_cols);
        if (state_->mark_uncorrelated_equi) {
          if (state_->total_build_rows == 0) {
            mark_out.SetBool(out_row, false);
          } else if (has_null || state_->build_has_null_key) {
            mark_out.SetNull(out_row);
          } else {
            mark_out.SetBool(out_row, false);
          }
        } else {
          mark_out.SetBool(out_row, false);
        }
        ++out_row;
      } else if (state_->join_type == JoinType::SINGLE) {
        CopyVectorSpanRowToChunk(input.columns(), r, output, out_row, 0);
        if (build_cols > 0) {
          NullPadChunkCols(output, out_row, probe_cols, build_cols);
        }
        ++out_row;
      } else if (state_->probe_outer) {
        if (state_->build_outer) {
          // Spilled `FULL JOIN`: spill guaranteed-unmatched probe rows to disk
          // so `HashJoinProbeSink` never accumulates unbounded chunks in RAM.
          if (Status st = state_->probe_layout.SerializeVectorTuple(
                  combined_probe, r, &spill_buf);
              !st.ok()) {
            return st;
          }
          if (Status st = state_->unmatched_probe_file.AppendRecord(spill_buf);
              !st.ok()) {
            return st;
          }
        } else {
          if (build_cols > 0) {
            NullPadChunkCols(output, out_row, build_offset, build_cols);
          }
          CopyVectorSpanRowToChunk(input.columns(), r, output, out_row,
                                   probe_offset);
          ++out_row;
        }
      }
      continue;
    }

    if (Status st = state_->probe_layout.SerializeVectorTuple(combined_probe, r,
                                                              &spill_buf);
        !st.ok()) {
      return st;
    }
    if (Status st = state_->probe_partitions[part_idx].AppendRecord(spill_buf);
        !st.ok()) {
      return st;
    }
  }

  output->SetCardinality(out_row);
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
    probe_local_.ResetCursor();
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (state_->spilled) {
    return PartitionSpilledProbeBatch(input, output);
  }

  // In-memory fast path: evaluate probe keys once per incoming batch (reused
  // across `HAVE_MORE_OUTPUT` fan-out calls on the same input chunk).
  if (!probe_local_.has_active_probe_input) {
    if (Status st = EvaluateKeyExpressions(probe_keys_, input,
                                           &active_key_vecs_, exec_ctx_);
        !st.ok()) {
      return st;
    }
  }

  std::vector<uint8_t>* matched_bitmap = nullptr;
  if (state_->build_outer) {
    matched_bitmap = (local_build_matched_ != nullptr) ? local_build_matched_
                                                       : &state_->build_matched;
  }
  return state_->ProbeBatch(active_key_vecs_, input.columns(), input_count,
                            output, HashSeedForDepth(0), &probe_local_,
                            matched_bitmap);
}

Result<OperatorResult> HashJoinProbeOp::Drain(DataChunk* output) {
  if (output == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashJoinProbeOp::Drain called with null output");
  }

  output->Reset();
  if (state_ == nullptr || !state_->spilled || state_->build_outer ||
      state_->closed) {
    output->SetCardinality(0);
    return OperatorResult::FINISHED;
  }

  auto res = state_->NextSpilledOutputChunk(output);
  if (!res.ok()) {
    return res.status();
  }
  if (res.value() == SourceResult::FINISHED) {
    return OperatorResult::FINISHED;
  }
  return OperatorResult::HAVE_MORE_OUTPUT;
}

void HashJoinProbeOp::Close() noexcept {
  active_key_vecs_.clear();
  probe_local_.ResetCursor();
  // Only the primary owning operator (`owns_shared_cleanup_ == true`) releases
  // shared `HashJoinState` on `!build_outer`; parallel workers keep
  // `owns_shared_cleanup_ == false` so the first finishing worker never
  // destroys `build_ht`/`build_tuples` while sibling workers are still probing
  // cleanup is handled by the coordinator after workers join.
  if (owns_shared_cleanup_ && state_ != nullptr && !state_->build_outer) {
    state_->Cleanup();
  }
}

// =============================================================================
// HashJoinProbeLocalSink (Parallel In-Memory `build_outer` Worker Sink)
// =============================================================================

HashJoinProbeLocalSink::HashJoinProbeLocalSink(
    std::shared_ptr<HashJoinState> state,
    const HashJoinProbeOp& template_probe_op)
    : state_(std::move(state)) {
  const uint64_t b_rows =
      (state_ != nullptr && state_->build_tuples != nullptr)
          ? state_->build_tuples->RowCount()
          : 0;
  local_build_matched.assign(static_cast<size_t>(b_rows), 0);
  local_probe_op_ = template_probe_op.CloneForWorker(&local_build_matched);
}

Result<SinkResult> HashJoinProbeLocalSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr || local_probe_op_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashJoinProbeLocalSink::Consume called with null state");
  }
  if (Status st = CollectProbeOperatorChunks(
          local_probe_op_.get(), chunk, state_->output_types,
          &local_probe_output_chunks);
      !st.ok()) {
    return st;
  }
  return SinkResult::NEED_MORE_INPUT;
}

// =============================================================================
// HashJoinProbeSink
// =============================================================================

HashJoinProbeSink::HashJoinProbeSink(
    std::shared_ptr<HashJoinState> state,
    std::vector<std::unique_ptr<BoundExpr>> probe_keys,
    std::unique_ptr<BoundExpr> residual_condition, const ExecContext* exec_ctx)
    : state_(state),
      probe_op_(std::move(state), std::move(probe_keys),
                std::move(residual_condition), exec_ctx) {}

Result<SinkResult> HashJoinProbeSink::Consume(const DataChunk& chunk) {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashJoinProbeSink::Consume called with null state");
  }

  if (state_->spilled) {
    // In spilled mode, `probe_op_.Execute` partitions probe rows directly to
    // disk (and spills guaranteed-unmatched `FULL JOIN` probe rows to
    // `unmatched_probe_file`) emitting 0 in-memory output chunks. Reuse a
    // 0-capacity dummy chunk so no 1024-row `VectorBuffer`s are allocated.
    if (unused_spill_out_.column_count() != state_->output_types.size()) {
      unused_spill_out_.Initialize(state_->output_types, 0);
    }
    auto res = probe_op_.Execute(chunk, &unused_spill_out_);
    if (!res.ok()) {
      state_->Cleanup();
      return res.status();
    }
    return SinkResult::NEED_MORE_INPUT;
  }

  if (Status st = CollectProbeOperatorChunks(
          &probe_op_, chunk, state_->output_types, &state_->probe_output_chunks);
      !st.ok()) {
    state_->Cleanup();
    return st;
  }

  return SinkResult::NEED_MORE_INPUT;
}

Status HashJoinProbeSink::Finalize() {
  if (state_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashJoinProbeSink::Finalize called with null state");
  }

  if (state_->spilled) {
    if (Status st = state_->PrepareSpilledPairs(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
    state_->probe_finalized = true;
    return Status::Ok();
  }

  // Release hash bucket index memory before the unmatched build scan begins.
  state_->build_ht.Reset();
  std::vector<HashJoinState::KeyBucket>().swap(state_->key_buckets);
  std::vector<uint64_t>().swap(state_->next_in_chain);
  state_->SyncAuxTrackedBytes();
  state_->ReportTelemetry();
  state_->probe_finalized = true;
  return Status::Ok();
}

std::unique_ptr<HashJoinProbeLocalSink> HashJoinProbeSink::CreateWorkerSink()
    const {
  return std::make_unique<HashJoinProbeLocalSink>(state_, probe_op_);
}

Status HashJoinProbeSink::CombineWorkerSinks(
    std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks) {
  if (state_ == nullptr || worker_sinks == nullptr) {
    return Status::Ok();
  }

  if (state_->exec_ctx != nullptr) {
    if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  const size_t n_build = state_->build_matched.size();
  for (auto& s : *worker_sinks) {
    auto* local = dynamic_cast<HashJoinProbeLocalSink*>(s.get());
    if (local == nullptr) {
      continue;
    }
    for (DataChunk& chunk : local->local_probe_output_chunks) {
      state_->probe_output_chunks.push_back(std::move(chunk));
    }
    local->local_probe_output_chunks.clear();

    const size_t lim = std::min(n_build, local->local_build_matched.size());
    for (size_t i = 0; i < lim; ++i) {
      state_->build_matched[i] |= local->local_build_matched[i];
    }
  }
  return Status::Ok();
}

// =============================================================================
// HashJoinUnmatchedSource
// =============================================================================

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
  if (state_->closed) {
    return SourceResult::FINISHED;
  }

  if (state_->exec_ctx != nullptr) {
    if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
      state_->Cleanup();
      return st;
    }
  }

  if (state_->spilled) {
    return state_->NextSpilledOutputChunk(chunk);
  }

  // Phase 1 (in-memory): stream all probe-phase output chunks via zero-copy
  // vector references, releasing each chunk from `state_` as it drains.
  if (DrainBufferedDataChunk(&state_->probe_output_chunks, &probe_chunk_cursor_,
                             chunk)) {
    return SourceResult::HAVE_MORE_OUTPUT;
  }

  // Phase 2 (in-memory): emit every build row not matched during probing
  // (including NULL-key build rows), padded with NULLs on all probe columns.
  const size_t k = state_->key_types.size();
  const size_t build_cols = state_->build_types.size();
  const size_t probe_cols = state_->probe_types.size();
  const size_t build_offset = state_->output_build_first ? 0 : probe_cols;
  const size_t probe_offset = state_->output_build_first ? build_cols : 0;
  const uint64_t build_count =
      (state_->build_tuples != nullptr) ? state_->build_tuples->RowCount() : 0;

  size_t out_row = 0;
  while (build_cursor_ < build_count && out_row < kStandardVectorSize) {
    if ((build_cursor_ % kCancelCheckStride) == 0 &&
        state_->exec_ctx != nullptr) {
      if (Status st = state_->exec_ctx->CheckCancelled(); !st.ok()) {
        state_->Cleanup();
        return st;
      }
    }
    const uint64_t b_idx = build_cursor_++;
    if (state_->build_matched[static_cast<size_t>(b_idx)] != 0) {
      continue;
    }

    if (build_cols > 0) {
      state_->build_layout.WriteCompactRowToChunkAt(
          state_->build_tuples->RowPtr(b_idx), k, build_cols, chunk, out_row,
          build_offset);
    }
    if (probe_cols > 0) {
      NullPadChunkCols(chunk, out_row, probe_offset, probe_cols);
    }
    ++out_row;
  }

  if (out_row == 0) {
    state_->Cleanup();
    return SourceResult::FINISHED;
  }

  chunk->SetCardinality(out_row);
  if (build_cursor_ >= build_count) {
    state_->Cleanup();
  }
  return SourceResult::HAVE_MORE_OUTPUT;
}

void HashJoinUnmatchedSource::Close() noexcept {
  if (state_ != nullptr) {
    state_->Cleanup();
  }
}

}  // namespace rocksql
