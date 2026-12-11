// =============================================================================
// execution/operators/hash_join_probe.cpp — Vectorized Hash Join Probe Kernels
// =============================================================================
//
// Implements the vectorized probe kernels on `HashJoinState` and the probe
// pipeline operator `HashJoinProbeOp`:
//   - Two-stage software-prefetched SwissTable batch lookup (`ProbeKeysBatch`)
//     over both single-HT and 16-partition radix in-memory builds.
//   - Specialized join-type kernels (`ProbeSemiAntiBatch`, `ProbeMarkBatch`,
//     `ProbeSingleBatch`, and general `ProbeBatch` for INNER/LEFT/RIGHT/FULL).
//   - `HashJoinProbeOp`: in-memory streaming probe, spilled probe partitioning
//     with striped 16-way locking for parallel workers, post-EOF unmatched
//     build draining, and parallel spilled-drain worker creation.
// =============================================================================

#include "execution/operators/hash_join_internal.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace rocksql {

using hash_join_detail::CandChunkRefGuard;
using hash_join_detail::EnsureLocalResidualExecutor;
using hash_join_detail::EvaluateKeyExpressions;
using hash_join_detail::HashSeedForDepth;
using hash_join_detail::InitKeyExecutorAndBuffers;
using hash_join_detail::kCancelCheckStride;
using hash_join_detail::KeyAndCombinedRefGuard;
using hash_join_detail::MakeSpilledHashJoinDrainWorker;
using hash_join_detail::PartitionOfHash;
using hash_join_detail::ProjectProbeColumns;
using hash_join_detail::ProjectProbeColumnsIdentity;
using hash_join_detail::RowHasDisqualifiedNullKey;

// =============================================================================
// HashJoinState Vectorized Probe Kernels
// =============================================================================

void HashJoinState::ProbeKeysBatch(std::span<const Vector> key_vecs,
                                   size_t input_count, uint64_t hash_seed,
                                   HashJoinProbeLocalState* local) const {
  local->probe_heads.assign(input_count, kNoNext);
  local->probe_has_null_key.assign(input_count, 0);
  local->valid_probe_rows.clear();

  if (input_count == 0) {
    return;
  }

  // Step 1: Hoisted column-major NULL-key disqualification scan.
  // Always populates `local->probe_has_null_key` strictly BEFORE any early
  // return on `build_ht.Empty()` so `ProbeMarkBatch` (`mark_uncorrelated_equi`)
  // preserves exact SQL 3VL (`NULL` vs `FALSE`).
  bool any_null_key = false;
  for (size_t c = 0; c < key_vecs.size(); ++c) {
    if (c < null_safe_keys.size() && null_safe_keys[c]) {
      continue;
    }

    const Vector& kv = key_vecs[c];
    if (kv.type().id == TypeId::SQL_NULL ||
        (kv.vector_type() == VectorType::CONSTANT && kv.IsNull(0))) {
      std::fill(local->probe_has_null_key.begin(),
                local->probe_has_null_key.end(), uint8_t{1});
      return;
    }

    kv.ToUnifiedFormat(input_count, &local->key_fmt);
    if (!local->key_fmt.all_valid) {
      const uint32_t* sel = local->key_fmt.sel;
      for (size_t r = 0; r < input_count; ++r) {
        if (!local->key_fmt.IsValid(sel[r])) {
          local->probe_has_null_key[r] = 1;
          any_null_key = true;
        }
      }
    }
  }

  if (!HasAnyInMemoryBuildKeys()) {
    return;
  }

  local->valid_probe_rows.reserve(input_count);
  if (!any_null_key) {
    for (size_t r = 0; r < input_count; ++r) {
      local->valid_probe_rows.push_back(static_cast<uint32_t>(r));
    }
  } else {
    for (size_t r = 0; r < input_count; ++r) {
      if (local->probe_has_null_key[r] == 0) {
        local->valid_probe_rows.push_back(static_cast<uint32_t>(r));
      }
    }
  }

  const size_t valid_count = local->valid_probe_rows.size();
  if (valid_count == 0) {
    return;
  }

  // Step 2: Column-major batch canonical hashing (bit-exact with build).
  local->probe_hashes.resize(input_count);
  key_layout.HashVectorTupleBatch(key_vecs, input_count, hash_seed,
                                  local->probe_hashes.data(),
                                  &local->jsonb_scratch, &local->key_fmt);

  // Step 3 (Stage 1): Software-prefetched SwissTable 16B group probe.
  // Look ahead `kHtPrefetchDist` rows to overlap DRAM latency on `salts_` and
  // `slots_`, deferring all `build_tuples` key-equality reads into Stage 2.
  constexpr size_t kHtPrefetchDist = 16;
  local->stage1_probe_rows.clear();
  local->stage1_head_ids.clear();
  local->stage1_probe_rows.reserve(valid_count);
  local->stage1_head_ids.reserve(valid_count);

  const uint64_t* hashes = local->probe_hashes.data();
  const uint32_t* valid_rows = local->valid_probe_rows.data();

  if (!use_partitioned_build) {
    for (size_t i = 0; i < valid_count; ++i) {
      if (i + kHtPrefetchDist < valid_count) {
        build_ht.PrefetchGroup(hashes[valid_rows[i + kHtPrefetchDist]]);
      }

      const uint32_t p_row = valid_rows[i];
      const uint64_t h = hashes[p_row];
      uint64_t bucket_idx = 0;
      const HashLookupHint hint =
          build_ht.FindSingleHashCandidate(h, &bucket_idx);

      if (hint == HashLookupHint::SINGLE_CANDIDATE) {
        local->stage1_probe_rows.push_back(p_row);
        local->stage1_head_ids.push_back(
            key_buckets[static_cast<size_t>(bucket_idx)].head);
      } else if (hint == HashLookupHint::MULTI_CANDIDATE) {
        // Rare 64-bit hash collision across distinct keys: fall back directly
        // to full key-equality resolution across every colliding slot.
        const uint64_t* matched_bucket = build_ht.Find(h, [&](uint64_t b_idx) {
          const uint64_t head_id = key_buckets[static_cast<size_t>(b_idx)].head;
          return build_layout.EqualCompactRowRangeToVectors(
              build_tuples->RowPtr(head_id), 0, key_vecs, p_row);
        });
        if (matched_bucket != nullptr) {
          local->probe_heads[p_row] =
              key_buckets[static_cast<size_t>(*matched_bucket)].head;
        }
      }
    }
  } else {
    // 16-partition Radix build path: route each valid probe hash directly to
    // `in_mem_partitions[PartitionOfHash(h)]` and pack `(p << 56) | head_id`.
    for (size_t i = 0; i < valid_count; ++i) {
      if (i + kHtPrefetchDist < valid_count) {
        const uint64_t pf_h = hashes[valid_rows[i + kHtPrefetchDist]];
        const auto& pf_part = in_mem_partitions[PartitionOfHash(pf_h)];
        if (pf_part != nullptr && !pf_part->build_ht.Empty()) {
          pf_part->build_ht.PrefetchGroup(pf_h);
        }
      }

      const uint32_t p_row = valid_rows[i];
      const uint64_t h = hashes[p_row];
      const size_t p = PartitionOfHash(h);
      const BuildPartition* part = in_mem_partitions[p].get();
      if (part == nullptr || part->build_ht.Empty()) {
        continue;
      }

      uint64_t bucket_idx = 0;
      const HashLookupHint hint =
          part->build_ht.FindSingleHashCandidate(h, &bucket_idx);

      if (hint == HashLookupHint::SINGLE_CANDIDATE) {
        local->stage1_probe_rows.push_back(p_row);
        local->stage1_head_ids.push_back(PackPartRowId(
            p, part->key_buckets[static_cast<size_t>(bucket_idx)].head));
      } else if (hint == HashLookupHint::MULTI_CANDIDATE) {
        const uint64_t* matched_bucket =
            part->build_ht.Find(h, [&](uint64_t b_idx) {
              const uint64_t head_id =
                  part->key_buckets[static_cast<size_t>(b_idx)].head;
              return build_layout.EqualCompactRowRangeToVectors(
                  part->build_tuples->RowPtr(head_id), 0, key_vecs, p_row);
            });
        if (matched_bucket != nullptr) {
          local->probe_heads[p_row] = PackPartRowId(
              p, part->key_buckets[static_cast<size_t>(*matched_bucket)].head);
        }
      }
    }
  }

  // Step 4 (Stage 2): Software-prefetched compact build-row key verification.
  // Because `SINGLE_CANDIDATE` guarantees no other slot in the SwissTable probe
  // chain shares `h`, a failed equality check is an exact miss.
  constexpr size_t kRowPrefetchDist = 16;
  const size_t stage1_count = local->stage1_probe_rows.size();
  const uint32_t* s1_rows = local->stage1_probe_rows.data();
  const uint64_t* s1_heads = local->stage1_head_ids.data();

  for (size_t j = 0; j < stage1_count; ++j) {
    if (j + kRowPrefetchDist < stage1_count) {
      __builtin_prefetch(BuildRowPtr(s1_heads[j + kRowPrefetchDist]),
                         /*rw=*/0, /*locality=*/1);
    }

    const uint32_t p_row = s1_rows[j];
    const uint64_t head_id = s1_heads[j];
    if (build_layout.EqualCompactRowRangeToVectors(
            BuildRowPtr(head_id), 0, key_vecs, p_row)) {
      local->probe_heads[p_row] = head_id;
    }
  }
}

Result<OperatorResult> HashJoinState::ProbeSemiAntiBatch(
    std::span<const Vector> key_vecs,
    std::span<const Vector> probe_payload_vecs, size_t input_count,
    DataChunk* output, uint64_t hash_seed,
    HashJoinProbeLocalState* local) const {
  CandChunkRefGuard cand_guard{local};

  const bool is_semi = (join_type == JoinType::SEMI);
  const size_t k = key_types.size();
  const size_t probe_cols = probe_types.size();
  const size_t build_cols = build_types.size();

  // Resolve all bucket heads via two-stage prefetched SwissTable batch probe.
  ProbeKeysBatch(key_vecs, input_count, hash_seed, local);

  // Flipped orientation (`RIGHT_SEMI` / `RIGHT_ANTI` with
  // `output_build_first == true`): Probe records match existence onto the shared
  // atomic `build_matched` bitmap and emits zero rows directly; post-EOF
  // `Drain()` streams matched (`RIGHT_SEMI`) or unmatched (`RIGHT_ANTI`) outer
  // build rows.
  if (IsFlippedSemiOrAnti()) {
    if (residual_condition == nullptr) {
      for (size_t r = 0; r < input_count; ++r) {
        uint64_t cur = local->probe_heads[r];
        // Short-circuit buckets whose head is already marked: because every
        // build node in `cur -> ... -> kNoNext` shares the identical equi-join
        // key and `residual_condition == nullptr`, the first hit marks the whole
        // chain, preventing O(N * M) re-traversals on skewed hot keys. Sound
        // under concurrent parallel probe too: any worker observing
        // `IsBuildMatched(head) == true` guarantees another worker has already
        // entered this loop and will finish marking `head -> tail` strictly
        // before the `RunParallel()`/`ParallelGatherState` join barrier precedes
        // `HashJoinProbeOp::Drain()`.
        if (cur != kNoNext && !IsBuildMatched(cur)) {
          while (cur != kNoNext) {
            MarkBuildMatched(cur);
            cur = NextInChain(cur);
          }
        }
      }
      output->SetCardinality(0);
      local->ResetCursor();
      return OperatorResult::NEED_MORE_INPUT;
    }

    // Residual-filter path for `RIGHT_SEMI` / `RIGHT_ANTI`:
    // Do NOT early-stop scanning a probe row's chain after one matching build
    // entry, because distinct outer build rows sharing the same hash key must
    // each evaluate `residual_condition` against this probe row (we may only
    // skip individual build entries already marked matched).
    InitResidualChunkFor(&local->cand_chunk);
    const size_t build_offset = 0;
    const size_t probe_offset = build_cols;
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
      local->probe_out_sel.indices.clear();

      while (p_cursor < input_count &&
             local->cand_build_indices.size() < kStandardVectorSize) {
        if (local->probe_heads[p_cursor] == kNoNext) {
          ++p_cursor;
          cur_init = false;
          continue;
        }

        if (!cur_init) {
          cur_node = local->probe_heads[p_cursor];
          cur_init = true;
        }

        while (cur_node != kNoNext &&
               local->cand_build_indices.size() < kStandardVectorSize) {
          if (!IsBuildMatched(cur_node)) {
            local->cand_build_indices.push_back(cur_node);
            local->probe_out_sel.indices.push_back(
                static_cast<uint32_t>(p_cursor));
          }
          cur_node = NextInChain(cur_node);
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
      if (build_cols > 0) {
        GatherBuildColumns(local->cand_build_indices, k, build_cols,
                           &local->cand_chunk, 0, build_offset,
                           &local->gather_row_ptrs);
      }
      const TimeZoneSpec* tz =
          (exec_ctx != nullptr) ? exec_ctx->TimeZone() : nullptr;
      if (Status st = ProjectProbeColumns(probe_payload_vecs,
                                          local->probe_out_sel, cand_count,
                                          &local->cand_chunk, probe_offset, tz);
          !st.ok()) {
        local->ResetCursor();
        return st;
      }
      local->cand_chunk.SetCardinality(cand_count);

      EnsureLocalResidualExecutor(*residual_condition, exec_ctx,
                                  &local->residual_exec);
      auto sel_res =
          local->residual_exec.Select(local->cand_chunk, &local->residual_sel);
      if (!sel_res.ok()) {
        local->ResetCursor();
        return sel_res.status();
      }

      const size_t matched_count = sel_res.value();
      for (size_t i = 0; i < matched_count; ++i) {
        MarkBuildMatched(
            local->cand_build_indices[local->residual_sel.get_index(i)]);
      }
    }

    output->SetCardinality(0);
    local->ResetCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  auto compute_semi_anti_with_residual = [&]() -> Status {
    InitResidualChunkFor(&local->cand_chunk);
    local->semi_mark_state.assign(input_count, 0);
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
      local->probe_out_sel.indices.clear();

      while (p_cursor < input_count &&
             local->cand_build_indices.size() < kStandardVectorSize) {
        if (local->semi_mark_state[p_cursor] != 0 ||
            local->probe_heads[p_cursor] == kNoNext) {
          ++p_cursor;
          cur_init = false;
          continue;
        }

        if (!cur_init) {
          cur_node = local->probe_heads[p_cursor];
          cur_init = true;
        }

        while (cur_node != kNoNext &&
               local->cand_build_indices.size() < kStandardVectorSize) {
          local->cand_build_indices.push_back(cur_node);
          local->cand_probe_rows.push_back(p_cursor);
          local->probe_out_sel.indices.push_back(
              static_cast<uint32_t>(p_cursor));
          cur_node = NextInChain(cur_node);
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
      const TimeZoneSpec* tz =
          (exec_ctx != nullptr) ? exec_ctx->TimeZone() : nullptr;
      if (Status st = ProjectProbeColumns(probe_payload_vecs,
                                          local->probe_out_sel, cand_count,
                                          &local->cand_chunk, 0, tz);
          !st.ok()) {
        local->ResetCursor();
        return st;
      }
      if (build_cols > 0) {
        GatherBuildColumns(local->cand_build_indices, k, build_cols,
                           &local->cand_chunk, 0, probe_cols,
                           &local->gather_row_ptrs);
      }
      local->cand_chunk.SetCardinality(cand_count);

      EnsureLocalResidualExecutor(*residual_condition, exec_ctx,
                                  &local->residual_exec);
      auto sel_res =
          local->residual_exec.Select(local->cand_chunk, &local->residual_sel);
      if (!sel_res.ok()) {
        local->ResetCursor();
        return sel_res.status();
      }

      const size_t matched_count = sel_res.value();
      for (size_t i = 0; i < matched_count; ++i) {
        local->semi_mark_state[local->cand_probe_rows[local->residual_sel
                                                          .get_index(i)]] = 1;
      }
    }
    return Status::Ok();
  };

  // Fast path without residual predicate: zero-copy slice qualifying probe rows
  // straight into `output` in a single pass.
  if (residual_condition == nullptr) {
    local->probe_out_sel.indices.clear();
    local->probe_out_sel.indices.reserve(input_count);

    for (size_t r = 0; r < input_count; ++r) {
      const bool has_match = (local->probe_heads[r] != kNoNext);
      if (is_semi ? has_match : !has_match) {
        local->probe_out_sel.indices.push_back(static_cast<uint32_t>(r));
      }
    }

    const size_t out_row = local->probe_out_sel.indices.size();
    const TimeZoneSpec* tz =
        (exec_ctx != nullptr) ? exec_ctx->TimeZone() : nullptr;
    if (Status st = ProjectProbeColumns(probe_payload_vecs,
                                        local->probe_out_sel, out_row, output,
                                        0, tz);
        !st.ok()) {
      local->ResetCursor();
      return st;
    }

    output->SetCardinality(out_row);
    local->ResetCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  // Residual-filter path: evaluate `(probe_row, build_row)` candidates in
  // bounded `kStandardVectorSize` rounds against `local->cand_chunk`.
  if (Status st = compute_semi_anti_with_residual(); !st.ok()) {
    return st;
  }

  local->probe_out_sel.indices.clear();
  local->probe_out_sel.indices.reserve(input_count);
  for (size_t r = 0; r < input_count; ++r) {
    const bool is_match = (local->semi_mark_state[r] != 0);
    if (is_semi ? is_match : !is_match) {
      local->probe_out_sel.indices.push_back(static_cast<uint32_t>(r));
    }
  }

  const size_t out_row = local->probe_out_sel.indices.size();
  const TimeZoneSpec* tz =
      (exec_ctx != nullptr) ? exec_ctx->TimeZone() : nullptr;
  if (Status st = ProjectProbeColumns(probe_payload_vecs, local->probe_out_sel,
                                      out_row, output, 0, tz);
      !st.ok()) {
    local->ResetCursor();
    return st;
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
  CandChunkRefGuard cand_guard{local};

  const size_t k = key_types.size();
  const size_t probe_cols = probe_types.size();
  const size_t build_cols = build_types.size();
  Vector& mark_out = output->data(probe_cols);

  // Fast path: uncorrelated `x IN (SELECT y)` / `x = ANY (SELECT y)` hashed
  // directly on `(x = y)` with global `total_build_rows` / `build_has_null_key`
  // tracking for exact SQL 3VL (`TRUE` / `FALSE` / `NULL`).
  if (mark_uncorrelated_equi) {
    const TimeZoneSpec* tz =
        (exec_ctx != nullptr) ? exec_ctx->TimeZone() : nullptr;
    if (Status st = ProjectProbeColumnsIdentity(probe_payload_vecs, input_count,
                                                output, 0, tz);
        !st.ok()) {
      local->ResetCursor();
      return st;
    }

    if (total_build_rows == 0) {
      mark_out.SetConstant(Value::MakeBool(false));
      output->SetCardinality(input_count);
      local->ResetCursor();
      return OperatorResult::NEED_MORE_INPUT;
    }

    if (!HasAnyInMemoryBuildKeys() && build_has_null_key) {
      // Every build row carried a disqualified NULL key, so every probe row
      // (NULL or non-NULL) evaluates `x IN (NULL, ...)` to SQL `NULL`.
      mark_out.SetConstant(Value::Null(LogicalType{TypeId::BOOLEAN}));
      output->SetCardinality(input_count);
      local->ResetCursor();
      return OperatorResult::NEED_MORE_INPUT;
    }

    ProbeKeysBatch(key_vecs, input_count, hash_seed, local);
    mark_out.EnsureCapacity(input_count);

    for (size_t r = 0; r < input_count; ++r) {
      if (local->probe_has_null_key[r] != 0) {
        mark_out.SetNull(r);
      } else if (local->probe_heads[r] != kNoNext) {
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
  // keys): resolve each probe row's hash bucket head via two-stage prefetch.
  ProbeKeysBatch(key_vecs, input_count, hash_seed, local);

  // Fast 2VL `EXISTS` path with no residual filter and no `mark_test_expr`.
  if (residual_condition == nullptr && !mark_null_aware) {
    const TimeZoneSpec* tz =
        (exec_ctx != nullptr) ? exec_ctx->TimeZone() : nullptr;
    if (Status st = ProjectProbeColumnsIdentity(probe_payload_vecs, input_count,
                                                output, 0, tz);
        !st.ok()) {
      local->ResetCursor();
      return st;
    }

    mark_out.EnsureCapacity(input_count);
    for (size_t r = 0; r < input_count; ++r) {
      mark_out.SetBool(r, local->probe_heads[r] != kNoNext);
    }

    output->SetCardinality(input_count);
    local->ResetCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  // General bucket-scan path: `semi_mark_state[r]`: 0 = FALSE, 1 = NULL,
  // 2 = TRUE.
  InitResidualChunkFor(&local->cand_chunk);
  local->semi_mark_state.assign(input_count, 0);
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
    local->probe_out_sel.indices.clear();

    while (p_cursor < input_count &&
           local->cand_build_indices.size() < kStandardVectorSize) {
      if (local->semi_mark_state[p_cursor] == 2 ||
          local->probe_heads[p_cursor] == kNoNext) {
        ++p_cursor;
        cur_init = false;
        continue;
      }
      if (!cur_init) {
        cur_node = local->probe_heads[p_cursor];
        cur_init = true;
      }
      while (cur_node != kNoNext &&
             local->cand_build_indices.size() < kStandardVectorSize) {
        local->cand_build_indices.push_back(cur_node);
        local->cand_probe_rows.push_back(p_cursor);
        local->probe_out_sel.indices.push_back(static_cast<uint32_t>(p_cursor));
        cur_node = NextInChain(cur_node);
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
    const TimeZoneSpec* tz =
        (exec_ctx != nullptr) ? exec_ctx->TimeZone() : nullptr;
    if (Status st = ProjectProbeColumns(probe_payload_vecs,
                                        local->probe_out_sel, cand_count,
                                        &local->cand_chunk, 0, tz);
        !st.ok()) {
      local->ResetCursor();
      return st;
    }
    if (build_cols > 0) {
      GatherBuildColumns(local->cand_build_indices, k, build_cols,
                         &local->cand_chunk, 0, probe_cols,
                         &local->gather_row_ptrs);
    }
    local->cand_chunk.SetCardinality(cand_count);

    size_t surviving_count = cand_count;
    if (residual_condition != nullptr) {
      EnsureLocalResidualExecutor(*residual_condition, exec_ctx,
                                  &local->residual_exec);
      auto sel_res =
          local->residual_exec.Select(local->cand_chunk, &local->residual_sel);
      if (!sel_res.ok()) {
        local->ResetCursor();
        return sel_res.status();
      }
      surviving_count = sel_res.value();
    } else {
      local->residual_sel.indices.clear();
      local->residual_sel.reserve(cand_count);
      for (size_t i = 0; i < cand_count; ++i) {
        local->residual_sel.indices.push_back(static_cast<uint32_t>(i));
      }
    }

    if (surviving_count == 0) {
      continue;
    }

    if (!mark_null_aware || mark_test_expr == nullptr) {
      for (size_t i = 0; i < surviving_count; ++i) {
        local->semi_mark_state
            [local->cand_probe_rows[local->residual_sel.get_index(i)]] = 2;
      }
    } else {
      DataChunk test_chunk;
      test_chunk.Reference(local->cand_chunk);
      if (surviving_count < cand_count) {
        test_chunk.Slice(local->residual_sel, surviving_count);
      }

      EnsureLocalResidualExecutor(*mark_test_expr, exec_ctx,
                                  &local->mark_test_exec);
      if (Status st = local->mark_test_exec.EvaluateExpression(
              0, test_chunk, &local->mark_test_vec);
          !st.ok()) {
        local->ResetCursor();
        return st;
      }

      for (size_t i = 0; i < surviving_count; ++i) {
        const size_t p_row =
            local->cand_probe_rows[local->residual_sel.get_index(i)];
        if (local->mark_test_vec.type().id == TypeId::SQL_NULL ||
            local->mark_test_vec.IsNull(i)) {
          if (local->semi_mark_state[p_row] == 0) {
            local->semi_mark_state[p_row] = 1;
          }
        } else if (local->mark_test_vec.GetBool(i)) {
          local->semi_mark_state[p_row] = 2;
        }
      }

      // Drop any shallow COLUMN_REF / CAST buffer alias before the next
      // candidate round resets `local->cand_chunk`.
      local->mark_test_vec.ReleaseSharedRef();
    }
  }

  const TimeZoneSpec* tz =
      (exec_ctx != nullptr) ? exec_ctx->TimeZone() : nullptr;
  if (Status st = ProjectProbeColumnsIdentity(probe_payload_vecs, input_count,
                                              output, 0, tz);
      !st.ok()) {
    local->ResetCursor();
    return st;
  }

  mark_out.EnsureCapacity(input_count);
  for (size_t r = 0; r < input_count; ++r) {
    if (local->semi_mark_state[r] == 2) {
      mark_out.SetBool(r, true);
    } else if (local->semi_mark_state[r] == 1) {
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
  CandChunkRefGuard cand_guard{local};

  const size_t k = key_types.size();
  const size_t probe_cols = probe_types.size();
  const size_t build_cols = build_types.size();

  // Resolve all bucket heads via two-stage prefetched SwissTable batch probe.
  ProbeKeysBatch(key_vecs, input_count, hash_seed, local);
  local->single_matched_build.assign(input_count, kNoNext);

  if (residual_condition == nullptr) {
    for (size_t r = 0; r < input_count; ++r) {
      const uint64_t head = local->probe_heads[r];
      if (head == kNoNext) {
        continue;
      }
      if (NextInChain(head) != kNoNext) {
        local->ResetCursor();
        return Status::Error(
            SqlState::CARDINALITY_VIOLATION,
            "more than one row returned by a subquery used as an expression");
      }
      local->single_matched_build[r] = head;
    }
  } else {
    InitResidualChunkFor(&local->cand_chunk);
    local->semi_mark_state.assign(input_count, 0);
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
      local->probe_out_sel.indices.clear();

      while (p_cursor < input_count &&
             local->cand_build_indices.size() < kStandardVectorSize) {
        if (local->probe_heads[p_cursor] == kNoNext) {
          ++p_cursor;
          cur_init = false;
          continue;
        }
        if (!cur_init) {
          cur_node = local->probe_heads[p_cursor];
          cur_init = true;
        }
        while (cur_node != kNoNext &&
               local->cand_build_indices.size() < kStandardVectorSize) {
          local->cand_build_indices.push_back(cur_node);
          local->cand_probe_rows.push_back(p_cursor);
          local->probe_out_sel.indices.push_back(
              static_cast<uint32_t>(p_cursor));
          cur_node = NextInChain(cur_node);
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
      const TimeZoneSpec* tz =
          (exec_ctx != nullptr) ? exec_ctx->TimeZone() : nullptr;
      if (Status st = ProjectProbeColumns(probe_payload_vecs,
                                          local->probe_out_sel, cand_count,
                                          &local->cand_chunk, 0, tz);
          !st.ok()) {
        local->ResetCursor();
        return st;
      }
      if (build_cols > 0) {
        GatherBuildColumns(local->cand_build_indices, k, build_cols,
                           &local->cand_chunk, 0, probe_cols,
                           &local->gather_row_ptrs);
      }
      local->cand_chunk.SetCardinality(cand_count);

      EnsureLocalResidualExecutor(*residual_condition, exec_ctx,
                                  &local->residual_exec);
      auto sel_res =
          local->residual_exec.Select(local->cand_chunk, &local->residual_sel);
      if (!sel_res.ok()) {
        local->ResetCursor();
        return sel_res.status();
      }

      const size_t surviving = sel_res.value();
      for (size_t i = 0; i < surviving; ++i) {
        const size_t cand_idx = local->residual_sel.get_index(i);
        const size_t p_row = local->cand_probe_rows[cand_idx];
        if (++local->semi_mark_state[p_row] > 1) {
          local->ResetCursor();
          return Status::Error(
              SqlState::CARDINALITY_VIOLATION,
              "more than one row returned by a subquery used as an expression");
        }
        local->single_matched_build[p_row] =
            local->cand_build_indices[cand_idx];
      }
    }
  }

  // Zero-copy 1:1 probe column projection + column-major build gather
  // (`kNoNext == TupleDataCollection::kNullRowId` emits NULL padding natively).
  const TimeZoneSpec* tz =
      (exec_ctx != nullptr) ? exec_ctx->TimeZone() : nullptr;
  if (Status st = ProjectProbeColumnsIdentity(probe_payload_vecs, input_count,
                                              output, 0, tz);
      !st.ok()) {
    local->ResetCursor();
    return st;
  }
  if (build_cols > 0) {
    GatherBuildColumns(local->single_matched_build, k, build_cols, output, 0,
                       probe_cols, &local->gather_row_ptrs);
  }

  output->SetCardinality(input_count);
  local->ResetCursor();
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> HashJoinState::ProbeBatch(
    std::span<const Vector> key_vecs,
    std::span<const Vector> probe_payload_vecs, size_t input_count,
    DataChunk* output, uint64_t hash_seed,
    HashJoinProbeLocalState* local) const {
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

  CandChunkRefGuard cand_guard{local};

  const size_t k = key_types.size();
  const size_t build_cols = build_types.size();
  const size_t probe_cols = probe_types.size();
  const size_t build_offset = output_build_first ? 0 : probe_cols;
  const size_t probe_offset = output_build_first ? build_cols : 0;
  const bool emit_unmatched_probe = probe_outer && !suppress_unmatched_probe;

  if (!local->has_active_probe_input) {
    ProbeKeysBatch(key_vecs, input_count, hash_seed, local);
    local->probe_matched.assign(input_count, 0);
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
          if (emit_unmatched_probe) {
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
        local->chain_cursor = NextInChain(local->chain_cursor);
        ++budget_used;
      }

      if (local->chain_cursor == kNoNext) {
        if (emit_unmatched_probe) {
          local->finished_cand_probes.push_back(local->probe_cursor);
        }
        ++local->probe_cursor;
      }
    }

    local->build_gather_ids.clear();
    local->probe_out_sel.indices.clear();

    if (residual_condition == nullptr) {
      const size_t total_out = local->cand_build_indices.size() +
                               local->direct_unmatched_probes.size();
      local->build_gather_ids.reserve(total_out);
      local->probe_out_sel.indices.reserve(total_out);

      for (size_t i = 0; i < local->cand_build_indices.size(); ++i) {
        const uint64_t b_idx = local->cand_build_indices[i];
        const size_t p_row = local->cand_probe_rows[i];
        local->probe_matched[p_row] = 1;
        if (build_outer) {
          MarkBuildMatched(b_idx);
        }
        local->build_gather_ids.push_back(b_idx);
        local->probe_out_sel.indices.push_back(static_cast<uint32_t>(p_row));
      }

      for (size_t p_row : local->direct_unmatched_probes) {
        local->build_gather_ids.push_back(TupleDataCollection::kNullRowId);
        local->probe_out_sel.indices.push_back(static_cast<uint32_t>(p_row));
      }
    } else {
      if (!local->cand_build_indices.empty()) {
        InitResidualChunkFor(&local->cand_chunk);
        local->cand_chunk.Reset();
        const size_t cand_count = local->cand_build_indices.size();

        // Populate `cand_chunk` via column-major build gather + zero-copy probe
        // slice (`CandChunkRefGuard` drops shared probe refs on return).
        if (build_cols > 0) {
          GatherBuildColumns(local->cand_build_indices, k, build_cols,
                             &local->cand_chunk, 0, build_offset,
                             &local->gather_row_ptrs);
        }
        local->probe_out_sel.indices.resize(cand_count);
        for (size_t i = 0; i < cand_count; ++i) {
          local->probe_out_sel.indices[i] =
              static_cast<uint32_t>(local->cand_probe_rows[i]);
        }
        const TimeZoneSpec* tz =
            (exec_ctx != nullptr) ? exec_ctx->TimeZone() : nullptr;
        if (Status st = ProjectProbeColumns(probe_payload_vecs,
                                            local->probe_out_sel, cand_count,
                                            &local->cand_chunk, probe_offset,
                                            tz);
            !st.ok()) {
          local->ResetCursor();
          return st;
        }
        local->cand_chunk.SetCardinality(cand_count);

        EnsureLocalResidualExecutor(*residual_condition, exec_ctx,
                                    &local->residual_exec);
        auto sel_res = local->residual_exec.Select(local->cand_chunk,
                                                   &local->residual_sel);
        if (!sel_res.ok()) {
          local->ResetCursor();
          return sel_res.status();
        }

        // Collect surviving `(b_idx, p_row)` pairs directly from `build_tuples`
        // + `probe_payload_vecs` so `output` stays completely independent of
        // `local->cand_chunk`.
        local->probe_out_sel.indices.clear();
        const size_t matched_count = sel_res.value();
        local->build_gather_ids.reserve(
            matched_count + local->finished_cand_probes.size() +
            local->direct_unmatched_probes.size());
        local->probe_out_sel.indices.reserve(
            matched_count + local->finished_cand_probes.size() +
            local->direct_unmatched_probes.size());

        for (size_t i = 0; i < matched_count; ++i) {
          const uint32_t cand_idx = local->residual_sel.get_index(i);
          const uint64_t b_idx = local->cand_build_indices[cand_idx];
          const size_t p_row = local->cand_probe_rows[cand_idx];
          local->probe_matched[p_row] = 1;
          if (build_outer) {
            MarkBuildMatched(b_idx);
          }
          local->build_gather_ids.push_back(b_idx);
          local->probe_out_sel.indices.push_back(static_cast<uint32_t>(p_row));
        }
      }

      for (size_t p_row : local->finished_cand_probes) {
        if (local->probe_matched[p_row] == 0) {
          local->build_gather_ids.push_back(TupleDataCollection::kNullRowId);
          local->probe_out_sel.indices.push_back(static_cast<uint32_t>(p_row));
        }
      }

      for (size_t p_row : local->direct_unmatched_probes) {
        local->build_gather_ids.push_back(TupleDataCollection::kNullRowId);
        local->probe_out_sel.indices.push_back(static_cast<uint32_t>(p_row));
      }
    }

    out_row = local->build_gather_ids.size();
    if (out_row > 0) {
      if (build_cols > 0) {
        GatherBuildColumns(local->build_gather_ids, k, build_cols, output, 0,
                           build_offset, &local->gather_row_ptrs);
      }
      const TimeZoneSpec* tz =
          (exec_ctx != nullptr) ? exec_ctx->TimeZone() : nullptr;
      if (Status st = ProjectProbeColumns(probe_payload_vecs,
                                          local->probe_out_sel, out_row, output,
                                          probe_offset, tz);
          !st.ok()) {
        local->ResetCursor();
        return st;
      }
      output->SetCardinality(out_row);
      break;
    }

    output->SetCardinality(0);
  }

  if (local->probe_cursor < input_count) {
    return OperatorResult::HAVE_MORE_OUTPUT;
  }

  // Keep `local->probe_matched` intact only until `skew_probe_state` absorbs
  // this chunk when `suppress_unmatched_probe` is set; otherwise reset now.
  if (!suppress_unmatched_probe) {
    local->ResetCursor();
  } else {
    local->has_active_probe_input = false;
    local->probe_cursor = 0;
    local->chain_cursor = kNoNext;
    local->probe_heads.clear();
    local->probe_has_null_key.clear();
  }
  return OperatorResult::NEED_MORE_INPUT;
}

Result<OperatorResult> HashJoinState::ProbeSkewSliceSpecialBatch(
    std::span<const Vector> key_vecs,
    std::span<const Vector> probe_payload_vecs, size_t input_count,
    DataChunk* output, uint64_t hash_seed, uint64_t probe_start_row,
    HashJoinProbeLocalState* local) {
  output->Reset();
  if (input_count == 0) {
    local->ResetCursor();
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  auto test_skew_bit = [&](uint64_t g_row) noexcept -> bool {
    const size_t idx = static_cast<size_t>(g_row >> 3);
    if (idx >= skew_probe_state.size()) {
      return false;
    }
    return (skew_probe_state[idx] & static_cast<uint8_t>(1u << (g_row & 7u))) !=
           0u;
  };
  auto set_skew_bit = [&](uint64_t g_row) noexcept {
    const size_t idx = static_cast<size_t>(g_row >> 3);
    if (idx < skew_probe_state.size()) {
      skew_probe_state[idx] |= static_cast<uint8_t>(1u << (g_row & 7u));
    }
  };
  auto merge_mark_state = [&](uint64_t g_row, uint8_t st_val) noexcept {
    const size_t byte_idx = static_cast<size_t>(g_row >> 2);
    if (byte_idx >= skew_probe_state.size()) {
      return;
    }
    const uint32_t shift = static_cast<uint32_t>((g_row & 3u) * 2u);
    const uint8_t cur = static_cast<uint8_t>(
        (skew_probe_state[byte_idx] >> shift) & 0x3u);
    if (st_val > cur) {
      skew_probe_state[byte_idx] = static_cast<uint8_t>(
          (skew_probe_state[byte_idx] & ~(0x3u << shift)) |
          ((st_val & 0x3u) << shift));
    }
  };

  CandChunkRefGuard cand_guard{local};
  const size_t k = key_types.size();
  const size_t probe_cols = probe_types.size();
  const size_t build_cols = build_types.size();
  const TimeZoneSpec* tz =
      (exec_ctx != nullptr) ? exec_ctx->TimeZone() : nullptr;

  ProbeKeysBatch(key_vecs, input_count, hash_seed, local);

  if (join_type == JoinType::SEMI || join_type == JoinType::ANTI) {
    local->semi_mark_state.assign(input_count, 0);
    if (residual_condition == nullptr) {
      for (size_t r = 0; r < input_count; ++r) {
        if (local->probe_heads[r] != kNoNext) {
          local->semi_mark_state[r] = 1;
        }
      }
    } else {
      InitResidualChunkFor(&local->cand_chunk);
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
        local->probe_out_sel.indices.clear();
        while (p_cursor < input_count &&
               local->cand_build_indices.size() < kStandardVectorSize) {
          if (local->semi_mark_state[p_cursor] != 0 ||
              local->probe_heads[p_cursor] == kNoNext) {
            ++p_cursor;
            cur_init = false;
            continue;
          }
          if (!cur_init) {
            cur_node = local->probe_heads[p_cursor];
            cur_init = true;
          }
          while (cur_node != kNoNext &&
                 local->cand_build_indices.size() < kStandardVectorSize) {
            local->cand_build_indices.push_back(cur_node);
            local->cand_probe_rows.push_back(p_cursor);
            local->probe_out_sel.indices.push_back(
                static_cast<uint32_t>(p_cursor));
            cur_node = NextInChain(cur_node);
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
        if (Status st = ProjectProbeColumns(probe_payload_vecs,
                                            local->probe_out_sel, cand_count,
                                            &local->cand_chunk, 0, tz);
            !st.ok()) {
          local->ResetCursor();
          return st;
        }
        if (build_cols > 0) {
          GatherBuildColumns(local->cand_build_indices, k, build_cols,
                             &local->cand_chunk, 0, probe_cols,
                             &local->gather_row_ptrs);
        }
        local->cand_chunk.SetCardinality(cand_count);
        EnsureLocalResidualExecutor(*residual_condition, exec_ctx,
                                    &local->residual_exec);
        auto sel_res = local->residual_exec.Select(local->cand_chunk,
                                                   &local->residual_sel);
        if (!sel_res.ok()) {
          local->ResetCursor();
          return sel_res.status();
        }
        for (size_t i = 0; i < sel_res.value(); ++i) {
          local->semi_mark_state
              [local->cand_probe_rows[local->residual_sel.get_index(i)]] = 1;
        }
      }
    }

    if (join_type == JoinType::ANTI) {
      for (size_t r = 0; r < input_count; ++r) {
        if (local->semi_mark_state[r] != 0) {
          set_skew_bit(probe_start_row + r);
        }
      }
      output->SetCardinality(0);
      local->ResetCursor();
      return OperatorResult::NEED_MORE_INPUT;
    }

    local->probe_out_sel.indices.clear();
    for (size_t r = 0; r < input_count; ++r) {
      if (local->semi_mark_state[r] != 0 &&
          !test_skew_bit(probe_start_row + r)) {
        set_skew_bit(probe_start_row + r);
        local->probe_out_sel.indices.push_back(static_cast<uint32_t>(r));
      }
    }
    const size_t out_row = local->probe_out_sel.indices.size();
    if (out_row > 0) {
      if (Status st = ProjectProbeColumns(probe_payload_vecs,
                                          local->probe_out_sel, out_row,
                                          output, 0, tz);
          !st.ok()) {
        local->ResetCursor();
        return st;
      }
    }
    output->SetCardinality(out_row);
    local->ResetCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (join_type == JoinType::MARK) {
    local->semi_mark_state.assign(input_count, 0);
    if (mark_uncorrelated_equi) {
      if (total_build_rows == 0) {
        std::fill(local->semi_mark_state.begin(), local->semi_mark_state.end(),
                  uint8_t{0});
      } else if (!HasAnyInMemoryBuildKeys() && build_has_null_key) {
        std::fill(local->semi_mark_state.begin(), local->semi_mark_state.end(),
                  uint8_t{1});
      } else {
        for (size_t r = 0; r < input_count; ++r) {
          if (local->probe_has_null_key[r] != 0) {
            local->semi_mark_state[r] = 1;
          } else if (local->probe_heads[r] != kNoNext) {
            local->semi_mark_state[r] = 2;
          } else if (build_has_null_key) {
            local->semi_mark_state[r] = 1;
          } else {
            local->semi_mark_state[r] = 0;
          }
        }
      }
    } else if (residual_condition == nullptr && !mark_null_aware) {
      for (size_t r = 0; r < input_count; ++r) {
        local->semi_mark_state[r] = (local->probe_heads[r] != kNoNext) ? 2 : 0;
      }
    } else {
      InitResidualChunkFor(&local->cand_chunk);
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
        local->probe_out_sel.indices.clear();
        while (p_cursor < input_count &&
               local->cand_build_indices.size() < kStandardVectorSize) {
          if (local->semi_mark_state[p_cursor] == 2 ||
              local->probe_heads[p_cursor] == kNoNext) {
            ++p_cursor;
            cur_init = false;
            continue;
          }
          if (!cur_init) {
            cur_node = local->probe_heads[p_cursor];
            cur_init = true;
          }
          while (cur_node != kNoNext &&
                 local->cand_build_indices.size() < kStandardVectorSize) {
            local->cand_build_indices.push_back(cur_node);
            local->cand_probe_rows.push_back(p_cursor);
            local->probe_out_sel.indices.push_back(
                static_cast<uint32_t>(p_cursor));
            cur_node = NextInChain(cur_node);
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
        if (Status st = ProjectProbeColumns(probe_payload_vecs,
                                            local->probe_out_sel, cand_count,
                                            &local->cand_chunk, 0, tz);
            !st.ok()) {
          local->ResetCursor();
          return st;
        }
        if (build_cols > 0) {
          GatherBuildColumns(local->cand_build_indices, k, build_cols,
                             &local->cand_chunk, 0, probe_cols,
                             &local->gather_row_ptrs);
        }
        local->cand_chunk.SetCardinality(cand_count);
        size_t surviving_count = cand_count;
        if (residual_condition != nullptr) {
          EnsureLocalResidualExecutor(*residual_condition, exec_ctx,
                                      &local->residual_exec);
          auto sel_res = local->residual_exec.Select(local->cand_chunk,
                                                     &local->residual_sel);
          if (!sel_res.ok()) {
            local->ResetCursor();
            return sel_res.status();
          }
          surviving_count = sel_res.value();
        } else {
          local->residual_sel.indices.clear();
          local->residual_sel.reserve(cand_count);
          for (size_t i = 0; i < cand_count; ++i) {
            local->residual_sel.indices.push_back(static_cast<uint32_t>(i));
          }
        }
        if (surviving_count == 0) {
          continue;
        }
        if (!mark_null_aware || mark_test_expr == nullptr) {
          for (size_t i = 0; i < surviving_count; ++i) {
            local->semi_mark_state
                [local->cand_probe_rows[local->residual_sel.get_index(i)]] = 2;
          }
        } else {
          DataChunk test_chunk;
          test_chunk.Reference(local->cand_chunk);
          if (surviving_count < cand_count) {
            test_chunk.Slice(local->residual_sel, surviving_count);
          }
          EnsureLocalResidualExecutor(*mark_test_expr, exec_ctx,
                                      &local->mark_test_exec);
          if (Status st = local->mark_test_exec.EvaluateExpression(
                  0, test_chunk, &local->mark_test_vec);
              !st.ok()) {
            local->ResetCursor();
            return st;
          }
          for (size_t i = 0; i < surviving_count; ++i) {
            const size_t p_row =
                local->cand_probe_rows[local->residual_sel.get_index(i)];
            if (local->mark_test_vec.type().id == TypeId::SQL_NULL ||
                local->mark_test_vec.IsNull(i)) {
              if (local->semi_mark_state[p_row] == 0) {
                local->semi_mark_state[p_row] = 1;
              }
            } else if (local->mark_test_vec.GetBool(i)) {
              local->semi_mark_state[p_row] = 2;
            }
          }
          local->mark_test_vec.ReleaseSharedRef();
        }
      }
    }
    for (size_t r = 0; r < input_count; ++r) {
      merge_mark_state(probe_start_row + r, local->semi_mark_state[r]);
    }
    output->SetCardinality(0);
    local->ResetCursor();
    return OperatorResult::NEED_MORE_INPUT;
  }

  // `JoinType::SINGLE`: check intra-slice and cross-slice cardinality <= 1,
  // emitting newly matched pairs immediately and leaving unmatched probe rows
  // for post-slice `EMIT_SKEW_UNMATCHED_PROBE`.
  local->single_matched_build.assign(input_count, kNoNext);
  if (residual_condition == nullptr) {
    for (size_t r = 0; r < input_count; ++r) {
      const uint64_t head = local->probe_heads[r];
      if (head == kNoNext) {
        continue;
      }
      if (NextInChain(head) != kNoNext ||
          test_skew_bit(probe_start_row + r)) {
        local->ResetCursor();
        return Status::Error(
            SqlState::CARDINALITY_VIOLATION,
            "more than one row returned by a subquery used as an expression");
      }
      local->single_matched_build[r] = head;
    }
  } else {
    InitResidualChunkFor(&local->cand_chunk);
    local->semi_mark_state.assign(input_count, 0);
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
      local->probe_out_sel.indices.clear();
      while (p_cursor < input_count &&
             local->cand_build_indices.size() < kStandardVectorSize) {
        if (local->probe_heads[p_cursor] == kNoNext) {
          ++p_cursor;
          cur_init = false;
          continue;
        }
        if (!cur_init) {
          cur_node = local->probe_heads[p_cursor];
          cur_init = true;
        }
        while (cur_node != kNoNext &&
               local->cand_build_indices.size() < kStandardVectorSize) {
          local->cand_build_indices.push_back(cur_node);
          local->cand_probe_rows.push_back(p_cursor);
          local->probe_out_sel.indices.push_back(
              static_cast<uint32_t>(p_cursor));
          cur_node = NextInChain(cur_node);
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
      if (Status st = ProjectProbeColumns(probe_payload_vecs,
                                          local->probe_out_sel, cand_count,
                                          &local->cand_chunk, 0, tz);
          !st.ok()) {
        local->ResetCursor();
        return st;
      }
      if (build_cols > 0) {
        GatherBuildColumns(local->cand_build_indices, k, build_cols,
                           &local->cand_chunk, 0, probe_cols,
                           &local->gather_row_ptrs);
      }
      local->cand_chunk.SetCardinality(cand_count);
      EnsureLocalResidualExecutor(*residual_condition, exec_ctx,
                                  &local->residual_exec);
      auto sel_res = local->residual_exec.Select(local->cand_chunk,
                                                 &local->residual_sel);
      if (!sel_res.ok()) {
        local->ResetCursor();
        return sel_res.status();
      }
      for (size_t i = 0; i < sel_res.value(); ++i) {
        const size_t cand_idx = local->residual_sel.get_index(i);
        const size_t p_row = local->cand_probe_rows[cand_idx];
        if (++local->semi_mark_state[p_row] > 1 ||
            test_skew_bit(probe_start_row + p_row)) {
          local->ResetCursor();
          return Status::Error(
              SqlState::CARDINALITY_VIOLATION,
              "more than one row returned by a subquery used as an expression");
        }
        local->single_matched_build[p_row] =
            local->cand_build_indices[cand_idx];
      }
    }
  }

  local->build_gather_ids.clear();
  local->probe_out_sel.indices.clear();
  for (size_t r = 0; r < input_count; ++r) {
    if (local->single_matched_build[r] != kNoNext) {
      set_skew_bit(probe_start_row + r);
      local->probe_out_sel.indices.push_back(static_cast<uint32_t>(r));
      local->build_gather_ids.push_back(local->single_matched_build[r]);
    }
  }
  const size_t out_row = local->probe_out_sel.indices.size();
  if (out_row > 0) {
    if (Status st = ProjectProbeColumns(probe_payload_vecs,
                                        local->probe_out_sel, out_row, output,
                                        0, tz);
        !st.ok()) {
      local->ResetCursor();
      return st;
    }
    if (build_cols > 0) {
      GatherBuildColumns(local->build_gather_ids, k, build_cols, output, 0,
                         probe_cols, &local->gather_row_ptrs);
    }
  }
  output->SetCardinality(out_row);
  local->ResetCursor();
  return OperatorResult::NEED_MORE_INPUT;
}

// =============================================================================
// HashJoinProbeOp
// =============================================================================

HashJoinProbeOp::HashJoinProbeOp(
    std::shared_ptr<HashJoinState> state,
    std::vector<std::unique_ptr<PhysicalExpr>> probe_keys,
    std::unique_ptr<PhysicalExpr> residual_condition, const ExecContext* exec_ctx,
    bool owns_shared_cleanup)
    : state_(std::move(state)),
      probe_keys_(std::move(probe_keys)),
      exec_ctx_(exec_ctx),
      owns_shared_cleanup_(owns_shared_cleanup),
      probe_key_exec_(exec_ctx) {
  InitKeyExecutorAndBuffers(probe_keys_, &probe_key_exec_, &active_key_vecs_);

  if (state_ != nullptr) {
    // Only the primary owner initializes shared state fields; parallel worker
    // clones (`!owns_shared_cleanup_`) never mutate `state_`.
    if (owns_shared_cleanup_) {
      if (state_->exec_ctx == nullptr && exec_ctx_ != nullptr) {
        state_->exec_ctx = exec_ctx_;
      }
      if (residual_condition != nullptr) {
        assert(!state_->build_finalized || state_->has_residual_condition);
        state_->has_residual_condition = true;
        state_->residual_condition = std::move(residual_condition);
      }
      state_->InitResidualChunk();
    }
    state_->InitResidualChunkFor(&probe_local_.cand_chunk);
  }
}

std::unique_ptr<PhysicalOperator> HashJoinProbeOp::CloneForWorker() const {
  // Pre-initialize the single-fd 16-partition probe writer on the coordinator
  // thread strictly before parallel probe workers spawn, eliminating any race
  // on `state_->probe_partitions.NumPartitions() == 0`.
  if (state_ != nullptr && state_->spilled) {
    state_->EnsureProbePartitionsInitialized();
  }

  std::vector<std::unique_ptr<PhysicalExpr>> cloned_keys;
  cloned_keys.reserve(probe_keys_.size());
  for (const auto& k : probe_keys_) {
    cloned_keys.push_back(k ? k->Clone() : nullptr);
  }
  return std::make_unique<HashJoinProbeOp>(
      state_, std::move(cloned_keys), /*residual_condition=*/nullptr, exec_ctx_,
      /*owns_shared_cleanup=*/false);
}

Result<OperatorResult> HashJoinProbeOp::PartitionSpilledProbeBatch(
    const DataChunk& input, DataChunk* output) {
  if (owns_shared_cleanup_) {
    state_->EnsureProbePartitionsInitialized();
  }

  // Release any shallow shared references into `input` before returning so
  // upstream `source_chunk.Reset()` reuses its buffers in-place.
  KeyAndCombinedRefGuard ref_guard{&active_key_vecs_, &combined_probe_};

  if (Status st = EvaluateKeyExpressions(probe_keys_, &probe_key_exec_, input,
                                         &active_key_vecs_);
      !st.ok()) {
    return st;
  }

  combined_probe_.clear();
  combined_probe_.reserve(active_key_vecs_.size() + input.column_count());
  for (const Vector& kv : active_key_vecs_) {
    combined_probe_.push_back(kv);
  }
  for (size_t c = 0; c < input.column_count(); ++c) {
    combined_probe_.push_back(input.data(c));
  }

  const size_t build_cols = state_->build_types.size();
  const size_t probe_cols = state_->probe_types.size();
  const size_t build_offset = state_->output_build_first ? 0 : probe_cols;
  const size_t probe_offset = state_->output_build_first ? build_cols : 0;
  const uint64_t seed0 = HashSeedForDepth(0);
  const size_t input_count = input.size();

  std::string spill_buf;
  size_t out_row = 0;

  // Batch-hash all probe keys once up front (bit-exact with depth-0 build
  // partition hashes) whenever the build side is non-empty.
  if (state_->total_build_rows > 0) {
    probe_local_.probe_hashes.resize(input_count);
    state_->key_layout.HashVectorTupleBatch(
        active_key_vecs_, input_count, seed0, probe_local_.probe_hashes.data(),
        &probe_local_.jsonb_scratch, &probe_local_.key_fmt);
  }

  for (size_t r = 0; r < input_count; ++r) {
    const bool has_null =
        RowHasDisqualifiedNullKey(active_key_vecs_, r, state_->null_safe_keys);
    size_t part_idx = 0;
    bool build_empty = has_null || (state_->total_build_rows == 0);

    if (!build_empty) {
      const uint64_t h = probe_local_.probe_hashes[r];
      part_idx = PartitionOfHash(h);
      build_empty = (part_idx >= state_->build_part_handles.size() ||
                     state_->build_part_handles[part_idx].Empty());
    }

    if (build_empty) {
      if (state_->join_type == JoinType::ANTI && !state_->output_build_first) {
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
        // Both `RIGHT` and `FULL` joins stream guaranteed-unmatched probe rows
        // (NULL join key or empty build partition) directly into `output` with
        // zero redundant spill I/O.
        if (build_cols > 0) {
          NullPadChunkCols(output, out_row, build_offset, build_cols);
        }
        CopyVectorSpanRowToChunk(input.columns(), r, output, out_row,
                                 probe_offset);
        ++out_row;
      }
      continue;
    }

    if (Status st = state_->probe_layout.SerializeVectorTuple(
            combined_probe_, r, &spill_buf);
        !st.ok()) {
      return st;
    }

    if (owns_shared_cleanup_) {
      // Sequential fast path: zero mutexes, direct partition append.
      if (Status st =
              state_->probe_partitions.AppendRecord(part_idx, spill_buf);
          !st.ok()) {
        return st;
      }
    } else {
      // Parallel worker path: stage into worker-local per-partition bucket and
      // flush once per chunk under 16-way striped `probe_part_mu[p]`.
      worker_part_batches_[part_idx].push_back(spill_buf);
    }
  }

  if (!owns_shared_cleanup_) {
    for (size_t p = 0; p < HashJoinState::kNumPartitions; ++p) {
      auto& batch_recs = worker_part_batches_[p];
      if (batch_recs.empty()) {
        continue;
      }
      std::lock_guard<std::mutex> lk(state_->probe_part_mu[p]);
      for (const std::string& rec : batch_recs) {
        if (Status st = state_->probe_partitions.AppendRecord(p, rec);
            !st.ok()) {
          batch_recs.clear();
          return st;
        }
      }
      batch_recs.clear();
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
    for (Vector& kv : active_key_vecs_) {
      kv.ReleaseSharedRef();
    }
    output->SetCardinality(0);
    return OperatorResult::NEED_MORE_INPUT;
  }

  if (state_->spilled) {
    return PartitionSpilledProbeBatch(input, output);
  }

  // In-memory fast path: evaluate probe keys once per incoming batch (reused
  // across `HAVE_MORE_OUTPUT` fan-out calls on the same input chunk).
  if (!probe_local_.has_active_probe_input) {
    if (Status st = EvaluateKeyExpressions(probe_keys_, &probe_key_exec_, input,
                                           &active_key_vecs_);
        !st.ok()) {
      return st;
    }
  }

  auto res = state_->ProbeBatch(active_key_vecs_, input.columns(), input_count,
                                output, HashSeedForDepth(0), &probe_local_);

  // As soon as this input chunk completes (or errors), release any shallow
  // shared references held by `active_key_vecs_` into `input` so upstream
  // `source_chunk.Reset()` reuses its buffers without CoW reallocation.
  if (!res.ok() || res.value() != OperatorResult::HAVE_MORE_OUTPUT) {
    for (Vector& kv : active_key_vecs_) {
      kv.ReleaseSharedRef();
    }
  }
  return res;
}

Result<OperatorResult> HashJoinProbeOp::Drain(DataChunk* output) {
  if (output == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashJoinProbeOp::Drain called with null output");
  }

  output->Reset();
  if (state_ == nullptr || state_->closed) {
    output->SetCardinality(0);
    return OperatorResult::FINISHED;
  }

  if (output->column_count() != state_->output_types.size()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashJoinProbeOp::Drain: output column count mismatch");
  }

  // 1. Spilled Grace-Hash path: drives `NextSpilledOutputChunk()` uniformly
  //    for ALL join types (including `LEFT` and `FULL` unmatched build rows and
  //    `null_key_build_handle`).
  if (state_->spilled) {
    auto res = state_->NextSpilledOutputChunk(output);
    if (!res.ok()) {
      return res.status();
    }
    if (res.value() == SourceResult::FINISHED) {
      return OperatorResult::FINISHED;
    }
    return OperatorResult::HAVE_MORE_OUTPUT;
  }

  // 2. In-memory path without build-side drain: nothing left post-EOF.
  if (!state_->NeedsFinalBuildEmit()) {
    output->SetCardinality(0);
    return OperatorResult::FINISHED;
  }

  // 3. In-memory build-side emit path: stream matched (`RIGHT_SEMI`) or
  //    unmatched (`LEFT` / `FULL` / `RIGHT_ANTI`) build rows, NULL-padding
  //    probe columns strictly when `build_outer` (`LEFT` / `FULL`).
  if (!in_mem_drain_started_) {
    // Release the hash index immediately before scanning `build_tuples` +
    // `build_matched`, lowering live query memory during the drain phase.
    state_->build_ht.Reset();
    std::vector<HashJoinState::KeyBucket>().swap(state_->key_buckets);
    std::vector<uint64_t>().swap(state_->next_in_chain);
    state_->SyncAuxTrackedBytes();
    if (state_->use_partitioned_build) {
      for (auto& part : state_->in_mem_partitions) {
        if (part != nullptr) {
          part->ReleaseHashIndex();
        }
      }
    }
    state_->ReportTelemetry();

    in_mem_drain_started_ = true;
    in_mem_drain_part_idx_ = 0;
    in_mem_build_cursor_ = 0;
  }

  const size_t k = state_->key_types.size();
  const size_t build_cols = state_->build_types.size();
  const size_t probe_cols = state_->probe_types.size();
  const size_t build_offset = state_->output_build_first ? 0 : probe_cols;
  const size_t probe_offset = state_->output_build_first ? build_cols : 0;

  probe_local_.build_gather_ids.clear();

  const bool emit_matched = state_->IsRightSemi();
  bool all_exhausted = false;
  if (!state_->use_partitioned_build) {
    const uint64_t build_count =
        (state_->build_tuples != nullptr) ? state_->build_tuples->RowCount()
                                          : 0;
    while (in_mem_build_cursor_ < build_count &&
           probe_local_.build_gather_ids.size() < kStandardVectorSize) {
      if ((in_mem_build_cursor_ % kCancelCheckStride) == 0 &&
          exec_ctx_ != nullptr) {
        if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
          state_->Cleanup();
          return st;
        }
      }

      const uint64_t b_idx = in_mem_build_cursor_++;
      if (state_->IsBuildMatched(b_idx) != emit_matched) {
        continue;
      }
      probe_local_.build_gather_ids.push_back(b_idx);
    }
    all_exhausted = (in_mem_build_cursor_ >= build_count);
  } else {
    // Scan partitions `0 .. kNumPartitions - 1` followed by `kNullKeyPartIdx`
    // (unmatched NULL-key build rows retained in `state_->build_tuples`).
    while (in_mem_drain_part_idx_ <= HashJoinState::kNullKeyPartIdx &&
           probe_local_.build_gather_ids.size() < kStandardVectorSize) {
      const TupleDataCollection* cur_coll = nullptr;
      if (in_mem_drain_part_idx_ < state_->in_mem_partitions.size() &&
          state_->in_mem_partitions[in_mem_drain_part_idx_] != nullptr) {
        cur_coll = state_->in_mem_partitions[in_mem_drain_part_idx_]
                       ->build_tuples.get();
      } else if (in_mem_drain_part_idx_ == HashJoinState::kNullKeyPartIdx) {
        cur_coll = state_->build_tuples.get();
      }

      const uint64_t part_rows =
          (cur_coll != nullptr) ? cur_coll->RowCount() : 0;
      while (in_mem_build_cursor_ < part_rows &&
             probe_local_.build_gather_ids.size() < kStandardVectorSize) {
        if ((in_mem_build_cursor_ % kCancelCheckStride) == 0 &&
            exec_ctx_ != nullptr) {
          if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
            state_->Cleanup();
            return st;
          }
        }
        const uint64_t packed = HashJoinState::PackPartRowId(
            in_mem_drain_part_idx_, in_mem_build_cursor_++);
        if (state_->IsBuildMatched(packed) != emit_matched) {
          continue;
        }
        probe_local_.build_gather_ids.push_back(packed);
      }

      if (in_mem_build_cursor_ >= part_rows) {
        ++in_mem_drain_part_idx_;
        in_mem_build_cursor_ = 0;
      }
    }
    all_exhausted = (in_mem_drain_part_idx_ > HashJoinState::kNullKeyPartIdx);
  }

  const size_t out_row = probe_local_.build_gather_ids.size();
  if (out_row == 0) {
    state_->Cleanup();
    output->SetCardinality(0);
    return OperatorResult::FINISHED;
  }

  if (build_cols > 0) {
    state_->GatherBuildColumns(probe_local_.build_gather_ids, k, build_cols,
                               output, 0, build_offset,
                               &probe_local_.gather_row_ptrs);
  }
  if (state_->build_outer && probe_cols > 0) {
    for (size_t c = 0; c < probe_cols; ++c) {
      Vector& dst = output->data(probe_offset + c);
      dst.SetConstant(Value::Null(dst.type()));
    }
  }

  output->SetCardinality(out_row);
  if (all_exhausted) {
    // All output rows have been materialized by value into `output`, so shared
    // build buffers can be released eagerly right now.
    state_->Cleanup();
    return OperatorResult::FINISHED;
  }
  return OperatorResult::HAVE_MORE_OUTPUT;
}

void HashJoinProbeOp::Close() noexcept {
  active_key_vecs_.clear();
  probe_local_.ResetCursor();
  for (auto& b : worker_part_batches_) {
    b.clear();
  }

  // Only the primary owning operator (`owns_shared_cleanup_ == true`) releases
  // shared `HashJoinState`. Parallel worker clones keep
  // `owns_shared_cleanup_ == false` so finishing workers never destroy
  // `build_ht`/`build_tuples`/`build_matched` while sibling workers are still
  // probing or before the coordinator runs post-parallel `Drain()`.
  if (owns_shared_cleanup_ && state_ != nullptr) {
    state_->Cleanup();
  }
}

Result<uint32_t> HashJoinProbeOp::PrepareParallelDrain(uint32_t max_workers) {
  if (state_ == nullptr || !state_->spilled) {
    return uint32_t{0};
  }

  if (Status st = state_->PrepareSpilledPairs(); !st.ok()) {
    return st;
  }

  state_->parallel_null_key_claimed.store(false, std::memory_order_relaxed);
  const size_t work_units =
      state_->pending_pairs.size() +
      ((state_->PreservesUnmatchedBuild() &&
        !state_->null_key_build_handle.Empty())
           ? 1u
           : 0u);
  if (work_units == 0) {
    return uint32_t{0};
  }
  return static_cast<uint32_t>(std::min<size_t>(max_workers, work_units));
}

std::unique_ptr<PhysicalOperator> HashJoinProbeOp::CreateParallelDrainWorker(
    uint32_t drain_workers) {
  return MakeSpilledHashJoinDrainWorker(state_, drain_workers);
}

}  // namespace rocksql
