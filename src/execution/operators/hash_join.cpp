// =============================================================================
// execution/operators/hash_join.cpp — Compact & Grace-Hash Spillable Hash Join
// =============================================================================
//
// Implements `PhysicalHashJoin` across all 8 join types (`INNER`, `LEFT`,
// `RIGHT`, `FULL`, `SEMI`, `ANTI`, `MARK`, `SINGLE`), both
// `output_build_first` orientations, and optional `residual_condition`
// predicates over shared `HashJoinState`:
//
//   1. In-Memory Fast Path:
//      - `HashJoinBuildSink` stores `[build_keys..., build_cols...]` in a
//        block-allocated `TupleDataCollection` indexed by `LinearProbingHashTable`
//        with flat FIFO `KeyBucket{head, tail}` + `next_in_chain` duplicate-key
//        chaining (zero `std::unordered_map<std::string, std::vector<size_t>>`
//        or `std::vector<Value>` allocations).
//      - ALL join types (`INNER`, `LEFT`, `RIGHT`, `FULL`, `SEMI`, `ANTI`,
//        `MARK`, `SINGLE`) stream probe matches directly through
//        `HashJoinProbeOp::Execute` with zero `probe_output_chunks` buffering.
//      - For `build_outer` (`LEFT`/`FULL`), matched build rows are marked
//        lock-free in a fixed-size `std::atomic<uint8_t>[]` bitmap allocated
//        once in `HashJoinBuildSink::Finalize()`, and unmatched build rows are
//        streamed post-EOF by `HashJoinProbeOp::Drain()`.
//
//   2. Spilled Grace Hash Join Path (`work_mem` / `max_query_memory_bytes`):
//      - `HashJoinBuildSink` transitions to 16 lazy build partitions (plus
//        `null_key_build_file` when `build_outer`) and frees all build RAM.
//      - `HashJoinProbeOp::Execute` partitions incoming probe tuples into 16
//        matching probe partitions (immediately emitting guaranteed-unmatched
//        NULL-key / empty-build-partition rows for `RIGHT` / `FULL` / `ANTI` /
//        `MARK` / `SINGLE` without redundant spill I/O).
//      - `HashJoinProbeOp::Drain()` drives the shared
//        `HashJoinState::NextSpilledOutputChunk()` state machine uniformly for
//        all join types one partition pair at a time, with recursive skew
//        splitting (`depth < 4`, `build_ht.Size() > 1`), O(1)-RAM direct
//        streaming for empty-probe / empty-build partitions, immediate
//        partition unlinking, and deterministic `Close()` / destructor cleanup.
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
#include "execution/parallel_executor.hpp"
#include "execution/pipeline.hpp"
#include "execution/tuple_utils.hpp"
#include "common/composite_codec.hpp"

namespace rocksql {
namespace {

constexpr size_t kCancelCheckStride = kSpillCancelCheckStride;

[[nodiscard]] constexpr uint64_t HashSeedForDepth(uint32_t depth) noexcept {
  return SpillHashSeedForDepth(depth);
}

[[nodiscard]] constexpr size_t PartitionOfHash(uint64_t hash) noexcept {
  return SpillPartitionOfHash(hash, HashJoinState::kNumPartitions);
}

// Constructs a single-column or multi-column composite `RuntimeFilterState`
// matching `spec` against `key_types`.
std::shared_ptr<RuntimeFilterState> MakeRuntimeFilterState(
    const RuntimeFilterBuildSpec& spec,
    const std::vector<LogicalType>& key_types, MemoryManager* mem_mgr,
    uint64_t work_mem_bytes, MemoryClass mem_class) {
  if (spec.IsComposite()) {
    std::vector<LogicalType> c_types;
    c_types.reserve(spec.build_key_indices.size());
    for (size_t kcol : spec.build_key_indices) {
      c_types.push_back(key_types[kcol]);
    }
    return std::make_shared<RuntimeFilterState>(
        spec.filter_id, std::move(c_types), mem_mgr, work_mem_bytes, mem_class);
  }
  return std::make_shared<RuntimeFilterState>(
      spec.filter_id, key_types[spec.build_key_idx], mem_mgr, work_mem_bytes,
      mem_class);
}

// Feeds one compact build row into an incremental single-column or composite
// `RuntimeFilterState` (gathering potentially non-contiguous `build_key_indices`).
template <typename ReadCompactFn>
void FeedCompactRowToIncrementalRf(
    RuntimeFilterState* rf, const RuntimeFilterBuildSpec& spec,
    const RowLayout& build_layout, const uint8_t* ptr,
    ReadCompactFn&& read_compact_key, std::string* jsonb_scratch,
    std::string* composite_key_scratch) {
  if (spec.IsComposite()) {
    for (size_t kcol : spec.build_key_indices) {
      if (RowLayout::IsNull(ptr, kcol)) {
        return;
      }
    }
    const uint64_t kh = build_layout.HashCompactRowCols(
        ptr, spec.build_key_indices, /*seed=*/0, jsonb_scratch);
    composite_key_scratch->clear();
    if (!rf->exact_overflowed) {
      for (size_t kcol : spec.build_key_indices) {
        AppendCanonicalKey(read_compact_key(ptr, kcol), composite_key_scratch);
      }
    }
    rf->AddIncrementalCompositeKey(*composite_key_scratch, kh);
    return;
  }

  const size_t kcol = spec.build_key_idx;
  if (!RowLayout::IsNull(ptr, kcol)) {
    const uint64_t kh = build_layout.HashCompactRowRange(
        ptr, kcol, 1, /*seed=*/0, jsonb_scratch);
    rf->AddIncrementalKey(read_compact_key(ptr, kcol), kh);
  }
}

// Feeds one vector-batch build row into an incremental single-column or
// composite `RuntimeFilterState`.
void FeedVectorRowToIncrementalRf(
    RuntimeFilterState* rf, const RuntimeFilterBuildSpec& spec,
    const std::vector<Vector>& key_vecs, size_t row, std::string* jsonb_scratch,
    std::string* composite_key_scratch) {
  if (spec.IsComposite()) {
    const size_t n = spec.build_key_indices.size();
    std::vector<Vector> gathered;
    gathered.reserve(n);
    for (size_t kcol : spec.build_key_indices) {
      const Vector& kv = key_vecs[kcol];
      if (kv.type().id == TypeId::SQL_NULL || kv.IsNull(row)) {
        for (Vector& v : gathered) {
          v.ReleaseSharedRef();
        }
        return;
      }
      gathered.emplace_back(kv.type());
      gathered.back().Reference(kv);
    }
    const uint64_t kh = rf->composite_layout.HashVectorTuple(
        gathered, row, /*seed=*/0, jsonb_scratch);
    composite_key_scratch->clear();
    if (!rf->exact_overflowed) {
      EncodeVectorTupleKey(gathered, row, composite_key_scratch);
    }
    rf->AddIncrementalCompositeKey(*composite_key_scratch, kh);
    for (Vector& v : gathered) {
      v.ReleaseSharedRef();
    }
    return;
  }

  const size_t kcol = spec.build_key_idx;
  const Vector& kv = key_vecs[kcol];
  if (kv.type().id != TypeId::SQL_NULL && !kv.IsNull(row)) {
    const std::span<const Vector> sp(&kv, 1);
    const uint64_t kh = rf->single_key_layout.HashVectorTuple(
        sp, row, /*seed=*/0, jsonb_scratch);
    rf->AddIncrementalKey(kv.GetValue(row), kh);
  }
}

// Registers every non-null key expression into `exec` and pre-allocates
// reusable output `Vector` slots in `out_vecs`. If any key is null, leaves
// `exec` incomplete so `EvaluateKeyExpressions` returns `INTERNAL_ERROR`.
void InitKeyExecutorAndBuffers(
    const std::vector<std::unique_ptr<BoundExpr>>& keys,
    ExpressionExecutor* exec, std::vector<Vector>* out_vecs) {
  out_vecs->clear();
  out_vecs->reserve(keys.size());

  bool all_non_null = true;
  for (const auto& ke : keys) {
    if (ke == nullptr) {
      all_non_null = false;
      break;
    }
  }
  if (!all_non_null) {
    return;
  }

  for (const auto& ke : keys) {
    exec->AddExpression(*ke);
    out_vecs->emplace_back(ke->return_type, kStandardVectorSize);
  }
}

Status EvaluateKeyExpressions(
    const std::vector<std::unique_ptr<BoundExpr>>& keys,
    ExpressionExecutor* exec, const DataChunk& chunk,
    std::vector<Vector>* out_vecs) {
  if (exec->expression_count() != keys.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HashJoin encountered null join key expression");
  }

  if (out_vecs->size() != keys.size()) {
    out_vecs->clear();
    out_vecs->reserve(keys.size());
    for (const auto& ke : keys) {
      out_vecs->emplace_back(ke->return_type, kStandardVectorSize);
    }
  }

  for (size_t i = 0; i < keys.size(); ++i) {
    if (Status st = exec->EvaluateExpression(i, chunk, &(*out_vecs)[i]);
        !st.ok()) {
      for (size_t j = 0; j <= i; ++j) {
        (*out_vecs)[j].ReleaseSharedRef();
      }
      return st;
    }
  }
  return Status::Ok();
}

// Lazily initializes worker-local `residual_exec` / `mark_test_exec` on first
// use and syncs `ExecContext` (handling both `spilled_probe_local`, where
// `residual_condition`/`mark_test_expr` are populated after `HashJoinState`
// construction, and `AdaptiveInljProbeOp`, where `exec_ctx` is set post-build).
void EnsureLocalResidualExecutor(const BoundExpr& expr,
                                 const ExecContext* ctx,
                                 ExpressionExecutor* exec) {
  exec->SetContext(ctx);
  if (exec->expression_count() == 0) {
    exec->AddExpression(expr);
  }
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

// Returns true iff two `LogicalType`s share identical physical `VectorBuffer`
// payload layout and numeric scaling so `Vector::CopySlotFrom` is strictly safe
// (e.g., differing only in `NUMERIC` display precision or `STRUCT` field names
// / `type_oid`, never differing in `TypeId`, `NUMERIC` scale, or `STRUCT`
// arity).
bool TypesPhysicallyCompatible(const LogicalType& a,
                               const LogicalType& b) noexcept {
  if (a.id != b.id) {
    return false;
  }
  if (a.id == TypeId::NUMERIC) {
    return a.scale == b.scale;
  }
  if (a.id == TypeId::ARRAY) {
    return TypesPhysicallyCompatible(a.ArrayElemType(), b.ArrayElemType());
  }
  if (a.id == TypeId::STRUCT) {
    const auto& af = a.StructFields();
    const auto& bf = b.StructFields();
    if (af.size() != bf.size()) {
      return false;
    }
    for (size_t i = 0; i < af.size(); ++i) {
      if (!TypesPhysicallyCompatible(af[i].type, bf[i].type)) {
        return false;
      }
    }
  }
  return true;
}

// Zero-copy type-safe projection of probe payload columns using `probe_sel`
// (`out_count` logical output rows) into `output->data(probe_offset ..)`.
//
// Invariants:
//   - Fast path (`src.type() == dst.type()`): uses `dst.ReferenceAndSlice`
//     (zero-copy for `FLAT`, `CONSTANT`, and `DICTIONARY` vectors, including
//     wide `TEXT`/`BYTEA`/`JSONB`/`ARRAY`/`STRUCT` columns).
//   - `SQL_NULL` source/destination mismatch: emits a typed `CONSTANT` NULL
//     vector via `dst.SetConstant(Value::Null(dst.type()))` so `dst.type()` is
//     never mutated to `SQL_NULL`.
//   - Physically compatible metadata mismatch (e.g. `NUMERIC` precision or
//     `STRUCT` field alias): copies slots unboxed via `dst.CopySlotFrom` using
//     `probe_sel.get_index(i)`.
//   - Physically incompatible mismatch (e.g. `NUMERIC` scale or `TypeId`
//     difference): coerces safely via `Value::CastTo(dst.type())` rather than
//     corrupting raw mantissas or triggering `std::variant` mismatches.
[[nodiscard]] Status ProjectProbeColumns(
    std::span<const Vector> probe_payload_vecs,
    const SelectionVector& probe_sel, size_t out_count, DataChunk* output,
    size_t probe_offset, const TimeZoneSpec* tz = nullptr) {
  if (out_count == 0 || probe_payload_vecs.empty()) {
    return Status::Ok();
  }

  for (size_t c = 0; c < probe_payload_vecs.size(); ++c) {
    const Vector& src = probe_payload_vecs[c];
    Vector& dst = output->data(probe_offset + c);

    if (src.type() == dst.type()) {
      dst.ReferenceAndSlice(src, probe_sel, out_count);
    } else if (src.type().id == TypeId::SQL_NULL ||
               dst.type().id == TypeId::SQL_NULL) {
      dst.SetConstant(Value::Null(dst.type()));
    } else if (TypesPhysicallyCompatible(src.type(), dst.type())) {
      dst.EnsureCapacity(out_count);
      for (size_t i = 0; i < out_count; ++i) {
        const size_t src_row = probe_sel.get_index(i);
        if (src.IsNull(src_row)) {
          dst.SetNull(i);
        } else {
          dst.CopySlotFrom(i, src, src_row);
        }
      }
    } else {
      dst.EnsureCapacity(out_count);
      for (size_t i = 0; i < out_count; ++i) {
        const size_t src_row = probe_sel.get_index(i);
        if (src.IsNull(src_row)) {
          dst.SetNull(i);
          continue;
        }
        auto cast_res = src.GetValue(src_row).CastTo(dst.type(), tz);
        if (!cast_res.ok()) {
          return cast_res.status();
        }
        dst.SetValue(i, cast_res.value());
      }
    }
  }
  return Status::Ok();
}

// 1:1 identity counterpart of `ProjectProbeColumns` for `ProbeMarkBatch` and
// `ProbeSingleBatch`, where every logical input row `[0 .. input_count)` emits
// in exact order without reordering or duplication.
[[nodiscard]] Status ProjectProbeColumnsIdentity(
    std::span<const Vector> probe_payload_vecs, size_t input_count,
    DataChunk* output, size_t probe_offset, const TimeZoneSpec* tz = nullptr) {
  if (input_count == 0 || probe_payload_vecs.empty()) {
    return Status::Ok();
  }

  for (size_t c = 0; c < probe_payload_vecs.size(); ++c) {
    const Vector& src = probe_payload_vecs[c];
    Vector& dst = output->data(probe_offset + c);

    if (src.type() == dst.type()) {
      dst.Reference(src);
    } else if (src.type().id == TypeId::SQL_NULL ||
               dst.type().id == TypeId::SQL_NULL) {
      dst.SetConstant(Value::Null(dst.type()));
    } else if (TypesPhysicallyCompatible(src.type(), dst.type())) {
      dst.EnsureCapacity(input_count);
      for (size_t i = 0; i < input_count; ++i) {
        if (src.IsNull(i)) {
          dst.SetNull(i);
        } else {
          dst.CopySlotFrom(i, src, i);
        }
      }
    } else {
      dst.EnsureCapacity(input_count);
      for (size_t i = 0; i < input_count; ++i) {
        if (src.IsNull(i)) {
          dst.SetNull(i);
          continue;
        }
        auto cast_res = src.GetValue(i).CastTo(dst.type(), tz);
        if (!cast_res.ok()) {
          return cast_res.status();
        }
        dst.SetValue(i, cast_res.value());
      }
    }
  }
  return Status::Ok();
}

// RAII guard guaranteeing persistent worker-local `cand_chunk` and
// `mark_test_vec` NEVER retain shallow shared references into upstream `input`
// chunks across probe invocations or error/cancellation returns (Invariant C1).
struct CandChunkRefGuard {
  HashJoinProbeLocalState* local;

  ~CandChunkRefGuard() noexcept {
    if (local == nullptr) {
      return;
    }

    for (size_t c = 0; c < local->cand_chunk.column_count(); ++c) {
      local->cand_chunk.data(c).ReleaseSharedRef();
    }
    local->mark_test_vec.ReleaseSharedRef();
  }
};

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
                             const PhysicalPlanNode* node,
                             uint64_t work_mem_override)
    : tracker((ctx != nullptr) ? ctx->services.memory_manager : nullptr,
              (work_mem_override > 0)
                  ? work_mem_override
                  : ((ctx != nullptr) ? ctx->config.work_mem_bytes
                                      : kDefaultWorkMemBytes),
              ExecMemoryClass(ctx)),
      telemetry(tel),
      plan_node(node),
      exec_ctx(ctx),
      spill_dir((ctx != nullptr) ? ctx->config.spill_dir : std::string{}),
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

void HashJoinState::AllocateBuildMatched(size_t count) {
  if (count == 0) {
    build_matched.reset();
    build_matched_count = 0;
    SyncAuxTrackedBytes();
    return;
  }

  build_matched = std::make_unique<std::atomic<uint8_t>[]>(count);
  for (size_t i = 0; i < count; ++i) {
    build_matched[i].store(0, std::memory_order_relaxed);
  }
  build_matched_count = count;
  SyncAuxTrackedBytes();
}

void HashJoinState::SyncAuxTrackedBytes() noexcept {
  const uint64_t new_bytes =
      static_cast<uint64_t>(key_buckets.capacity()) * sizeof(KeyBucket) +
      static_cast<uint64_t>(next_in_chain.capacity()) * sizeof(uint64_t) +
      static_cast<uint64_t>(build_matched_count) * sizeof(std::atomic<uint8_t>);

  if (new_bytes > tracked_aux_bytes) {
    tracker.Reserve(new_bytes - tracked_aux_bytes);
  } else if (new_bytes < tracked_aux_bytes) {
    tracker.Release(tracked_aux_bytes - new_bytes);
  }
  tracked_aux_bytes = new_bytes;
}

void HashJoinState::GatherBuildColumns(
    std::span<const uint64_t> row_ids, size_t src_col_offset, size_t col_count,
    DataChunk* dst, size_t dst_row_offset, size_t dst_col_offset,
    std::vector<const uint8_t*>* ptr_scratch) const {
  if (!use_partitioned_build) {
    build_tuples->GatherColumns(row_ids, src_col_offset, col_count, dst,
                                dst_row_offset, dst_col_offset, ptr_scratch);
    return;
  }

  const size_t n = row_ids.size();
  if (n == 0 || col_count == 0) {
    return;
  }

  const uint8_t* stack_ptrs[kStandardVectorSize];
  std::vector<const uint8_t*> heap_ptrs;
  const uint8_t** ptrs = nullptr;
  if (ptr_scratch != nullptr) {
    ptr_scratch->resize(n);
    ptrs = ptr_scratch->data();
  } else if (n <= kStandardVectorSize) {
    ptrs = stack_ptrs;
  } else {
    heap_ptrs.resize(n);
    ptrs = heap_ptrs.data();
  }

  for (size_t i = 0; i < n; ++i) {
    const uint64_t rid = row_ids[i];
    ptrs[i] =
        (rid == TupleDataCollection::kNullRowId) ? nullptr : BuildRowPtr(rid);
  }

  TupleDataCollection::GatherColumnsFromRowPtrs(
      build_layout, std::span<const uint8_t* const>(ptrs, n), src_col_offset,
      col_count, dst, dst_row_offset, dst_col_offset);
}

void HashJoinState::ReleaseInMemoryBuild() noexcept {
  build_ht.Reset();
  std::vector<KeyBucket>().swap(key_buckets);
  std::vector<uint64_t>().swap(next_in_chain);
  build_matched.reset();
  build_matched_count = 0;
  SyncAuxTrackedBytes();

  if (build_tuples != nullptr) {
    build_tuples->Reset();
  }

  for (auto& part : in_mem_partitions) {
    if (part != nullptr) {
      part->Reset();
    }
  }
  in_mem_partitions.clear();
  use_partitioned_build = false;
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

  active_build_file.Reset();
  active_probe_file.Reset();
  null_key_build_file.Reset();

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
  ResetActiveProbeCursor();
  spilled_probe_batch_active = false;
  spill_phase = SpillPhase::DONE;

  ReportTelemetry();
  closed = true;
}

void HashJoinState::EnsureProbePartitionsInitialized() {
  if (!probe_partitions.empty()) {
    return;
  }
  probe_partitions.reserve(kNumPartitions);
  const SpillCompressionCodec compress = SpillCompressionForExec(exec_ctx);
  for (size_t p = 0; p < kNumPartitions; ++p) {
    probe_partitions.emplace_back(
        spill_dir, fmt::format("hj_p_d0_p{}", p), compress);
  }
}

Status HashJoinState::PrepareSpilledPairs() {
  if (pairs_prepared) {
    return Status::Ok();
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
  spill_phase = SpillPhase::LOAD_NEXT_PAIR;

  ReportTelemetry();
  return Status::Ok();
}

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
  // bounded `kStandardVectorSize` rounds against `local->cand_chunk`
  // (`probe || build`) using zero-copy probe slicing + column-major build
  // `GatherColumns`.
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
      local->semi_mark_state[local->cand_probe_rows[local->residual_sel.get_index(
          i)]] = 1;
    }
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

  // General bucket-scan path: `semi_mark_state[r]`: 0 = FALSE, 1 = NULL, 2 =
  // TRUE.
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
        local->chain_cursor = NextInChain(local->chain_cursor);
        ++budget_used;
      }

      if (local->chain_cursor == kNoNext) {
        if (probe_outer) {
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
        if (build_outer) {
          MarkBuildMatched(b_idx);
        }
        local->build_gather_ids.push_back(b_idx);
        local->probe_out_sel.indices.push_back(
            static_cast<uint32_t>(local->cand_probe_rows[i]));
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

      case SpillPhase::LOAD_NEXT_PAIR: {
        active_build_reader = SequentialSpillFile::Reader{};
        active_probe_reader = SequentialSpillFile::Reader{};
        active_build_file.Reset();
        active_probe_file.Reset();
        ReleaseInMemoryBuild();
        ResetActiveProbeCursor();
        spilled_probe_batch_active = false;

        if (pending_pairs.empty()) {
          if (keep_open_on_empty_pairs) {
            return SourceResult::FINISHED;
          }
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
              const SpillCompressionCodec compress = SpillCompressionForExec(exec_ctx);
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

        // Allocate the fixed-size atomic match bitmap once the spilled build
        // partition fits completely in memory.
        if (build_outer && build_tuples != nullptr) {
          AllocateBuildMatched(static_cast<size_t>(build_tuples->RowCount()));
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
            active_pair_seed, &spilled_probe_local);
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
        spilled_probe_local.build_gather_ids.clear();
        const uint64_t b_count =
            (build_tuples != nullptr) ? build_tuples->RowCount() : 0;

        while (active_unmatched_build_cursor < b_count &&
               spilled_probe_local.build_gather_ids.size() <
                   kStandardVectorSize) {
          if ((active_unmatched_build_cursor % kCancelCheckStride) == 0 &&
              exec_ctx != nullptr) {
            if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
              Cleanup();
              return st;
            }
          }

          const uint64_t b_idx = active_unmatched_build_cursor++;
          if (IsBuildMatched(b_idx)) {
            continue;
          }
          spilled_probe_local.build_gather_ids.push_back(b_idx);
        }

        const size_t out_row = spilled_probe_local.build_gather_ids.size();
        if (out_row > 0) {
          if (build_cols > 0) {
            build_tuples->GatherColumns(
                spilled_probe_local.build_gather_ids, k, build_cols, output, 0,
                build_offset, &spilled_probe_local.gather_row_ptrs);
          }
          if (probe_cols > 0) {
            for (size_t c = 0; c < probe_cols; ++c) {
              Vector& dst = output->data(probe_offset + c);
              dst.SetConstant(Value::Null(dst.type()));
            }
          }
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
      exec_ctx_(exec_ctx),
      build_key_exec_(exec_ctx) {
  InitKeyExecutorAndBuffers(build_keys_, &build_key_exec_, &key_vecs_);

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
  const SpillCompressionCodec compress = SpillCompressionForExec(exec_ctx_);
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
      (exec_ctx_ != nullptr && exec_ctx_->config.enable_runtime_filter &&
       exec_ctx_->state.runtime_filters != nullptr && !state_->rf_builds.empty());
  if (track_spilled_rf && state_->spilled_rf_states.empty()) {
    state_->spilled_rf_states.reserve(state_->rf_builds.size());
    for (const RuntimeFilterBuildSpec& spec : state_->rf_builds) {
      const uint64_t rf_wm = state_->tracker.EffectiveWorkMemBytes();
      auto rf = MakeRuntimeFilterState(spec, state_->key_types,
                                       exec_ctx_->services.memory_manager, rf_wm,
                                       state_->tracker.mem_class());
      rf->BeginIncrementalSpilled(rf_wm);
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
        auto res = DecodeCompositeCell(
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
      std::string comp_key_scratch;
      for (size_t idx = 0; idx < state_->rf_builds.size(); ++idx) {
        FeedCompactRowToIncrementalRf(
            state_->spilled_rf_states[idx].get(), state_->rf_builds[idx],
            build_layout, ptr, read_compact_key, jsonb_scratch,
            &comp_key_scratch);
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

  // RAII guard ensures reusable `key_vecs_` and `combined_cols_` release any
  // shallow shared references into the upstream `chunk` on every exit path so
  // `source_chunk.Reset()` reuses its buffers in-place without CoW detachment.
  struct BuildKeyRefGuard {
    std::vector<Vector>* keys;
    std::vector<Vector>* combined;
    ~BuildKeyRefGuard() noexcept {
      combined->clear();
      for (Vector& kv : *keys) {
        kv.ReleaseSharedRef();
      }
    }
  } ref_guard{&key_vecs_, &combined_cols_};

  if (Status st = EvaluateKeyExpressions(build_keys_, &build_key_exec_, chunk,
                                         &key_vecs_);
      !st.ok()) {
    state_->Cleanup();
    return st;
  }

  // Assemble zero-copy `[key_vecs..., build_cols...]` view once per chunk.
  combined_cols_.clear();
  combined_cols_.reserve(key_vecs_.size() + chunk.column_count());
  for (const Vector& kv : key_vecs_) {
    combined_cols_.push_back(kv);
  }
  for (size_t c = 0; c < chunk.column_count(); ++c) {
    combined_cols_.push_back(chunk.data(c));
  }

  const uint64_t seed0 = HashSeedForDepth(0);

  // Batch-compute bit-exact canonical hashes once per build chunk so the row
  // insertion/spill loop avoids per-row `Vector` variant/type dispatch.
  build_hashes_.resize(row_count);
  state_->key_layout.HashVectorTupleBatch(
      key_vecs_, row_count, seed0, build_hashes_.data(), &build_jsonb_scratch_,
      &build_key_fmt_);

  for (size_t r = 0; r < row_count; ++r) {
    ++state_->total_build_rows;
    const bool has_null =
        RowHasDisqualifiedNullKey(key_vecs_, r, state_->null_safe_keys);

    if (has_null) {
      state_->build_has_null_key = true;
      if (!state_->build_outer) {
        continue;
      }

      if (state_->spilled) {
        if (Status st = state_->build_layout.SerializeVectorTuple(
                combined_cols_, r, &build_spill_buf_);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        if (Status st =
                state_->null_key_build_file.AppendRecord(build_spill_buf_);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
        continue;
      }

      (void)state_->build_tuples->AppendRowFromVectors(combined_cols_, r);
      state_->next_in_chain.push_back(HashJoinState::kNoNext);
      state_->SyncAuxTrackedBytes();

      if (!state_->spill_dir.empty() && state_->tracker.ShouldSpill()) {
        if (Status st = TransitionBuildToSpill(&build_jsonb_scratch_,
                                               &build_spill_buf_);
            !st.ok()) {
          state_->Cleanup();
          return st;
        }
      }
      continue;
    }

    const uint64_t h = build_hashes_[r];

    auto feed_spilled_rfs = [&](size_t row) {
      if (state_->spilled_rf_states.empty()) {
        return;
      }
      std::string comp_key_scratch;
      for (size_t idx = 0; idx < state_->rf_builds.size(); ++idx) {
        FeedVectorRowToIncrementalRf(
            state_->spilled_rf_states[idx].get(), state_->rf_builds[idx],
            key_vecs_, row, &build_jsonb_scratch_, &comp_key_scratch);
      }
    };

    if (state_->spilled) {
      feed_spilled_rfs(r);
      if (Status st = state_->build_layout.SerializeVectorTuple(
              combined_cols_, r, &build_spill_buf_);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      if (Status st =
              state_->build_partitions[PartitionOfHash(h)].AppendRecord(
                  build_spill_buf_);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      continue;
    }

    // Check `ShouldSpill` BEFORE doubling `build_ht`.
    if (!state_->spill_dir.empty() && state_->build_tuples->RowCount() > 0 &&
        state_->tracker.ShouldSpill(state_->build_ht.NextGrowthBytes() + 32)) {
      if (Status st =
              TransitionBuildToSpill(&build_jsonb_scratch_, &build_spill_buf_);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      feed_spilled_rfs(r);
      if (Status st = state_->build_layout.SerializeVectorTuple(
              combined_cols_, r, &build_spill_buf_);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      if (Status st =
              state_->build_partitions[PartitionOfHash(h)].AppendRecord(
                  build_spill_buf_);
          !st.ok()) {
        state_->Cleanup();
        return st;
      }
      continue;
    }

    const uint64_t row_id =
        state_->build_tuples->AppendRowFromVectors(combined_cols_, r);
    state_->next_in_chain.push_back(HashJoinState::kNoNext);
    LinkBuildRowInHt(state_.get(), row_id, h,
                     state_->build_tuples->RowPtr(row_id));
    state_->SyncAuxTrackedBytes();

    // Post-append check for wide varlen build rows (row `r` is already inside
    // `build_tuples`, so `TransitionBuildToSpill` migrates it without
    // duplicating it).
    if (!state_->spill_dir.empty() && state_->tracker.ShouldSpill()) {
      if (Status st =
              TransitionBuildToSpill(&build_jsonb_scratch_, &build_spill_buf_);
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

  if (exec_ctx_ != nullptr && exec_ctx_->config.enable_runtime_filter &&
      exec_ctx_->state.runtime_filters != nullptr && !state_->rf_builds.empty()) {
    if (state_->spilled) {
      for (size_t idx = 0; idx < state_->rf_builds.size(); ++idx) {
        std::shared_ptr<RuntimeFilterState> rf;
        if (idx < state_->spilled_rf_states.size() &&
            state_->spilled_rf_states[idx] != nullptr) {
          rf = state_->spilled_rf_states[idx];
        } else {
          rf = MakeRuntimeFilterState(
              state_->rf_builds[idx], state_->key_types,
              exec_ctx_->services.memory_manager,
              state_->tracker.EffectiveWorkMemBytes(),
              state_->tracker.mem_class());
        }
        rf->total_build_rows = state_->total_build_rows;
        rf->FinalizeExactOrBitset();
        rf->published = true;
        exec_ctx_->state.runtime_filters->Publish(rf->filter_id, std::move(rf));
      }
    } else if (state_->build_tuples != nullptr) {
      const uint64_t rf_wm = state_->tracker.EffectiveWorkMemBytes();
      for (const RuntimeFilterBuildSpec& spec : state_->rf_builds) {
        auto rf = MakeRuntimeFilterState(spec, state_->key_types,
                                         exec_ctx_->services.memory_manager, rf_wm,
                                         state_->tracker.mem_class());
        if (spec.IsComposite()) {
          rf->BuildCompositeFromInMemoryBuild(
              state_->build_layout, *state_->build_tuples,
              spec.build_key_indices, state_->total_build_rows,
              state_->key_buckets.size(), state_->null_safe_keys,
              state_->key_types.size(), rf_wm);
        } else {
          rf->BuildFromInMemoryBuild(
              state_->build_layout, *state_->build_tuples, spec.build_key_idx,
              state_->total_build_rows, state_->key_buckets.size(),
              state_->null_safe_keys, state_->key_types.size(), rf_wm);
        }
        exec_ctx_->state.runtime_filters->Publish(spec.filter_id, std::move(rf));
      }
    }
  }

  // Allocate the fixed-size atomic match bitmap ONCE after build
  // materialization finishes (and strictly before any parallel probe workers
  // launch) so in-memory `LEFT`/`FULL` probes mark matched rows lock-free.
  if (!state_->spilled && state_->build_outer &&
      state_->build_tuples != nullptr) {
    state_->AllocateBuildMatched(
        static_cast<size_t>(state_->build_tuples->RowCount()));
  }

  state_->ReportTelemetry();
  state_->build_finalized = true;
  return Status::Ok();
}

std::unique_ptr<PhysicalSink> HashJoinBuildSink::CreateWorkerSink() const {
  auto local = std::make_shared<HashJoinState>(exec_ctx_, /*tel=*/nullptr,
                                               /*node=*/nullptr);
  if (state_ != nullptr) {
    local->tracker.AttachStageGroup(state_->tracker.EnsureStageGroup());
  }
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
      (exec_ctx != nullptr && exec_ctx->config.enable_runtime_filter &&
       exec_ctx->state.runtime_filters != nullptr && !rf_builds.empty());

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
        auto res = DecodeCompositeCell(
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
    const SpillCompressionCodec compress = SpillCompressionForExec(exec_ctx);
    for (size_t p = 0; p < kNumPartitions; ++p) {
      build_partitions.emplace_back(spill_dir, fmt::format("hj_b_d0_p{}", p),
                                    compress);
    }
    if (build_outer) {
      null_key_build_file.Configure(spill_dir, "hj_b_null", compress);
    }
    if (track_spilled_rf && spilled_rf_states.empty()) {
      spilled_rf_states.reserve(rf_builds.size());
      const uint64_t rf_wm = tracker.EffectiveWorkMemBytes();
      for (const RuntimeFilterBuildSpec& spec : rf_builds) {
        auto rf = MakeRuntimeFilterState(spec, key_types,
                                         exec_ctx->services.memory_manager, rf_wm,
                                         tracker.mem_class());
        rf->BeginIncrementalSpilled(rf_wm);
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
          std::string comp_key_scratch;
          for (size_t idx = 0; idx < rf_builds.size(); ++idx) {
            FeedCompactRowToIncrementalRf(
                spilled_rf_states[idx].get(), rf_builds[idx], build_layout, ptr,
                read_compact_key, &jsonb_scratch, &comp_key_scratch);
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
          std::string comp_key_scratch;
          for (size_t idx = 0; idx < rf_builds.size(); ++idx) {
            FeedCompactRowToIncrementalRf(
                spilled_rf_states[idx].get(), rf_builds[idx], build_layout, ptr,
                read_compact_key, &jsonb_scratch, &comp_key_scratch);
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
              std::string comp_key_scratch;
              for (size_t idx = 0; idx < rf_builds.size(); ++idx) {
                FeedCompactRowToIncrementalRf(
                    spilled_rf_states[idx].get(), rf_builds[idx], build_layout,
                    src_ptr, read_compact_key, &jsonb_scratch,
                    &comp_key_scratch);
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

namespace {

// Copies every binary record from `src` into `dst` (flushing `src` first if
// needed and respecting cooperative cancellation).
Status CopyJoinSpillFileRecords(SequentialSpillFile* src,
                                SequentialSpillFile* dst,
                                const ExecContext* exec_ctx) {
  if (src == nullptr || dst == nullptr || src->RecordCount() == 0) {
    return Status::Ok();
  }
  if (Status st = src->Flush(); !st.ok()) {
    return st;
  }
  SequentialSpillFile::Reader reader = src->NewReader();
  if (!reader.status().ok()) {
    return reader.status();
  }
  size_t seen = 0;
  while (reader.Valid()) {
    if ((seen % kCancelCheckStride) == 0 && exec_ctx != nullptr) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }
    if (Status st = dst->AppendRecord(reader.Payload()); !st.ok()) {
      return st;
    }
    ++seen;
    reader.Next();
  }
  return reader.status();
}

}  // namespace

Result<bool> HashJoinBuildSink::CombineAndFinalizeParallel(
    std::vector<std::unique_ptr<PhysicalSink>>* worker_sinks,
    uint32_t effective_workers) {
  if (state_ == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "HashJoinBuildSink::CombineAndFinalizeParallel called with null state");
  }
  if (state_->build_finalized) {
    return true;
  }
  if (worker_sinks == nullptr || worker_sinks->empty()) {
    return false;
  }

  // Guardrails G1/G2: bypass 16-partition radix build on sequential stages,
  // nested pool workers, or small build sides (`< 4096` rows).
  constexpr uint64_t kMinParallelFinalizeRows = 4096;
  if (effective_workers <= 1 || exec_ctx_ == nullptr ||
      exec_ctx_->services.parallel_executor == nullptr ||
      ParallelExecutor::InParallelWorker() || !state_->layouts_initialized) {
    return false;
  }

  std::vector<std::shared_ptr<HashJoinState>> locals;
  locals.reserve(worker_sinks->size());
  bool any_spilled = state_->spilled;
  uint64_t combined_rows = state_->total_build_rows;
  uint64_t combined_resident_bytes =
      (state_->build_tuples != nullptr) ? state_->build_tuples->ResidentBytes()
                                        : 0;

  for (auto& s : *worker_sinks) {
    auto* b = dynamic_cast<HashJoinBuildSink*>(s.get());
    if (b == nullptr || b->state_ == nullptr) {
      continue;
    }
    if (b->state_->spilled) {
      any_spilled = true;
    }
    combined_rows += b->state_->total_build_rows;
    if (b->state_->build_tuples != nullptr) {
      combined_resident_bytes += b->state_->build_tuples->ResidentBytes();
    }
    locals.push_back(b->state_);
  }

  if (locals.empty()) {
    return false;
  }

  if (!any_spilled && combined_rows < kMinParallelFinalizeRows) {
    return false;
  }

  auto cleanup_all = [&]() noexcept {
    for (auto& local : locals) {
      if (local != nullptr) {
        local->Cleanup();
      }
    }
    state_->Cleanup();
  };

  if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
    cleanup_all();
    return st;
  }

  // Fold worker counts, NULL-key flag, and peak memory stats into coordinator.
  for (const auto& local : locals) {
    state_->total_build_rows += local->total_build_rows;
    if (local->build_has_null_key) {
      state_->build_has_null_key = true;
    }
    if (state_->telemetry != nullptr && state_->plan_node != nullptr &&
        local->tracker.peak_bytes() > 0) {
      state_->telemetry->RecordMemoryStats(state_->plan_node,
                                           local->tracker.peak_bytes(), 0, 0);
    }
  }

  // Build unified input list (`state_` if non-empty + all `locals`).
  std::vector<HashJoinState*> inputs;
  inputs.reserve(locals.size() + 1);
  if ((state_->build_tuples != nullptr && state_->build_tuples->RowCount() > 0) ||
      state_->spilled) {
    inputs.push_back(state_.get());
  }
  for (auto& local : locals) {
    inputs.push_back(local.get());
  }

  const size_t k = state_->key_types.size();
  const RowLayout& build_layout = state_->build_layout;
  const uint64_t seed0 = HashSeedForDepth(0);
  const bool want_rf = exec_ctx_->config.enable_runtime_filter &&
                       exec_ctx_->state.runtime_filters != nullptr &&
                       !state_->rf_builds.empty();
  const uint32_t pool_workers = std::min<uint32_t>(
      effective_workers, exec_ctx_->services.parallel_executor->max_concurrency());

  auto read_compact_key = [&](const uint8_t* ptr, size_t col) -> Value {
    if (RowLayout::IsNull(ptr, col)) {
      return Value::Null(state_->key_types[col]);
    }
    const LogicalType& t = state_->key_types[col];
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
        return Value::MakeNumeric(build_layout.GetNumeric(ptr, col), t.precision,
                                  t.scale);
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
        return Value::MakeText(
            std::string(build_layout.GetStringView(ptr, col)));
      case TypeId::BYTEA:
        return Value::MakeBytea(
            std::string(build_layout.GetStringView(ptr, col)));
      case TypeId::JSONB:
        return Value::MakeJsonb(
            std::string(build_layout.GetStringView(ptr, col)));
      case TypeId::ARRAY:
      case TypeId::STRUCT: {
        auto res = DecodeCompositeCell(
            t, build_layout.GetStringView(ptr, col));
        return res.ok() ? std::move(res).value() : Value::Null(t);
      }
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        return Value::Null();
    }
    return Value::Null();
  };

  // Estimate combined in-memory hash + tuple working set against the
  // whole-stage arbitrated budget (not `stage_budget / W`, since
  // `combined_resident_bytes` already sums all `W` workers).
  const uint64_t est_ht_bytes = combined_rows * 40ULL;
  const uint64_t wm = state_->tracker.StageWorkMemBytes();
  const bool must_spill =
      any_spilled ||
      (!state_->spill_dir.empty() && wm > 0 &&
       (combined_resident_bytes + est_ht_bytes > wm));

  // ---------------------------------------------------------------------------
  // Path A: Spilled Parallel Radix Build & Partition Merge
  // ---------------------------------------------------------------------------
  if (must_spill) {
    const SpillCompressionCodec compress = SpillCompressionForExec(exec_ctx_);

    // Phase 1: Every non-spilled input state serializes and partitions its own
    // resident `build_tuples` into local `build_partitions[0..15]`,
    // `null_key_build_file`, and `spilled_rf_states` concurrently across workers.
    const uint32_t spill_w = static_cast<uint32_t>(
        std::min<size_t>(pool_workers, inputs.size()));
    std::atomic<size_t> next_in{0};

    Status p1_st = exec_ctx_->services.parallel_executor->RunParallel(
        spill_w, exec_ctx_, [&](uint32_t /*wid*/) -> Status {
          std::string jsonb_scratch;
          std::string spill_buf;

          while (true) {
            const size_t idx = next_in.fetch_add(1, std::memory_order_relaxed);
            if (idx >= inputs.size()) {
              break;
            }
            HashJoinState* src = inputs[idx];
            if (src->spilled) {
              continue;
            }

            src->build_partitions.clear();
            src->build_partitions.reserve(HashJoinState::kNumPartitions);
            for (size_t p = 0; p < HashJoinState::kNumPartitions; ++p) {
              src->build_partitions.emplace_back(
                  state_->spill_dir, fmt::format("hj_b_d0_p{}", p), compress);
            }
            if (state_->build_outer) {
              src->null_key_build_file.Configure(state_->spill_dir, "hj_b_null",
                                                 compress);
            }
            if (want_rf && src->spilled_rf_states.empty()) {
              src->spilled_rf_states.reserve(state_->rf_builds.size());
              for (const RuntimeFilterBuildSpec& spec : state_->rf_builds) {
                auto rf = MakeRuntimeFilterState(
                    spec, state_->key_types, exec_ctx_->services.memory_manager, wm,
                    state_->tracker.mem_class());
                rf->BeginIncrementalSpilled(wm);
                src->spilled_rf_states.push_back(std::move(rf));
              }
            }

            if (src->build_tuples != nullptr) {
              const uint64_t cnt = src->build_tuples->RowCount();
              for (uint64_t r = 0; r < cnt; ++r) {
                if ((r % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
                  if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                    return st;
                  }
                }
                const uint8_t* ptr = src->build_tuples->RowPtr(r);
                if (Status st = build_layout.SerializeRow(ptr, &spill_buf);
                    !st.ok()) {
                  return st;
                }
                if (CompactBuildRowHasDisqualifiedNullKey(
                        build_layout, ptr, k, state_->null_safe_keys)) {
                  if (state_->build_outer) {
                    if (Status st =
                            src->null_key_build_file.AppendRecord(spill_buf);
                        !st.ok()) {
                      return st;
                    }
                  }
                  continue;
                }
                if (!src->spilled_rf_states.empty()) {
                  std::string comp_key_scratch;
                  for (size_t rf_i = 0; rf_i < state_->rf_builds.size();
                       ++rf_i) {
                    FeedCompactRowToIncrementalRf(
                        src->spilled_rf_states[rf_i].get(),
                        state_->rf_builds[rf_i], build_layout, ptr,
                        read_compact_key, &jsonb_scratch, &comp_key_scratch);
                  }
                }
                const uint64_t h = build_layout.HashCompactRowRange(
                    ptr, 0, k, seed0, &jsonb_scratch);
                if (Status st = src->build_partitions[PartitionOfHash(h)]
                                    .AppendRecord(spill_buf);
                    !st.ok()) {
                  return st;
                }
              }
            }
            src->ReleaseInMemoryBuild();
            src->spilled = true;
          }
          return Status::Ok();
        });

    if (!p1_st.ok()) {
      cleanup_all();
      return p1_st;
    }

    // Ensure coordinator destination partition files exist before parallel merge.
    if (state_->build_partitions.empty()) {
      state_->build_partitions.reserve(HashJoinState::kNumPartitions);
      for (size_t p = 0; p < HashJoinState::kNumPartitions; ++p) {
        state_->build_partitions.emplace_back(
            state_->spill_dir, fmt::format("hj_b_d0_p{}", p), compress);
      }
    }
    if (state_->build_outer && state_->null_key_build_file.RecordCount() == 0) {
      state_->null_key_build_file.Configure(state_->spill_dir, "hj_b_null",
                                            compress);
    }

    // Phase 2: Concurrently concatenate worker partition files `p in [0..15]`
    // into `state_->build_partitions[p]`.
    const uint32_t merge_w = static_cast<uint32_t>(
        std::min<size_t>(pool_workers, HashJoinState::kNumPartitions));
    std::atomic<size_t> next_part{0};

    Status p2_st = exec_ctx_->services.parallel_executor->RunParallel(
        merge_w, exec_ctx_, [&](uint32_t /*wid*/) -> Status {
          while (true) {
            const size_t p = next_part.fetch_add(1, std::memory_order_relaxed);
            if (p >= HashJoinState::kNumPartitions) {
              break;
            }
            for (const auto& local : locals) {
              if (p < local->build_partitions.size() &&
                  local->build_partitions[p].RecordCount() > 0) {
                if (Status st = CopyJoinSpillFileRecords(
                        &local->build_partitions[p],
                        &state_->build_partitions[p], state_->exec_ctx);
                    !st.ok()) {
                  return st;
                }
              }
            }
          }
          return Status::Ok();
        });

    if (!p2_st.ok()) {
      cleanup_all();
      return p2_st;
    }

    // Merge `null_key_build_file` and worker Runtime Filter summaries on
    // coordinator.
    if (want_rf && state_->spilled_rf_states.empty()) {
      state_->spilled_rf_states.reserve(state_->rf_builds.size());
      for (const RuntimeFilterBuildSpec& spec : state_->rf_builds) {
        auto rf = MakeRuntimeFilterState(spec, state_->key_types,
                                         exec_ctx_->services.memory_manager, wm,
                                         state_->tracker.mem_class());
        rf->BeginIncrementalSpilled(wm);
        state_->spilled_rf_states.push_back(std::move(rf));
      }
    }

    for (auto& local : locals) {
      if (state_->build_outer && local->null_key_build_file.RecordCount() > 0) {
        if (Status st = CopyJoinSpillFileRecords(&local->null_key_build_file,
                                                 &state_->null_key_build_file,
                                                 state_->exec_ctx);
            !st.ok()) {
          cleanup_all();
          return st;
        }
      }
      if (want_rf && !local->spilled_rf_states.empty()) {
        for (size_t idx = 0; idx < state_->spilled_rf_states.size() &&
                             idx < local->spilled_rf_states.size();
             ++idx) {
          if (local->spilled_rf_states[idx] != nullptr) {
            state_->spilled_rf_states[idx]->MergeFrom(
                *local->spilled_rf_states[idx]);
          }
        }
      }
      local->Cleanup();
    }

    state_->ReleaseInMemoryBuild();
    state_->spilled = true;
    if (Status fin_st = Finalize(); !fin_st.ok()) {
      state_->Cleanup();
      return fin_st;
    }
    return true;
  }

  // ---------------------------------------------------------------------------
  // Path B: In-Memory 16-Partition Radix Parallel SwissTable Build
  // ---------------------------------------------------------------------------
  struct BuildRowRef {
    uint64_t row_id = 0;
    uint64_t hash = 0;
  };

  // Phase 1: Parallel per-input hashing and 16-way row-index classification.
  const size_t num_inputs = inputs.size();
  std::vector<std::array<std::vector<BuildRowRef>,
                         HashJoinState::kNumPartitions>>
      part_refs(num_inputs);
  std::vector<std::vector<uint64_t>> null_key_refs(num_inputs);

  const uint32_t hash_w = static_cast<uint32_t>(
      std::min<size_t>(pool_workers, num_inputs));
  std::atomic<size_t> next_hash_in{0};

  Status hash_st = exec_ctx_->services.parallel_executor->RunParallel(
      hash_w, exec_ctx_, [&](uint32_t /*wid*/) -> Status {
        std::string jsonb_scratch;
        while (true) {
          const size_t idx =
              next_hash_in.fetch_add(1, std::memory_order_relaxed);
          if (idx >= num_inputs) {
            break;
          }
          const HashJoinState* src = inputs[idx];
          if (src->build_tuples == nullptr) {
            continue;
          }
          const uint64_t cnt = src->build_tuples->RowCount();
          auto& buckets = part_refs[idx];
          auto& nulls = null_key_refs[idx];

          for (uint64_t r = 0; r < cnt; ++r) {
            if ((r % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
              if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                return st;
              }
            }
            const uint8_t* ptr = src->build_tuples->RowPtr(r);
            if (CompactBuildRowHasDisqualifiedNullKey(
                    build_layout, ptr, k, state_->null_safe_keys)) {
              if (state_->build_outer) {
                nulls.push_back(r);
              }
              continue;
            }
            const uint64_t h = build_layout.HashCompactRowRange(
                ptr, 0, k, seed0, &jsonb_scratch);
            buckets[PartitionOfHash(h)].push_back(BuildRowRef{r, h});
          }
        }
        return Status::Ok();
      });

  if (!hash_st.ok()) {
    cleanup_all();
    return hash_st;
  }

  // Phase 2: Pre-allocate 16 independent `BuildPartition` slots, then claim
  // `p in [0..15]` concurrently across workers to populate each partition's
  // `TupleDataCollection`, SwissTable `LinearProbingHashTable`, FIFO duplicate
  // chains, atomic `build_matched` bitmap, and partition-local Runtime Filters.
  // Each partition inherits `state_->tracker`'s spillable budget, `MemoryClass`,
  // and `SpillableStageGroup` so in-memory build hash tables stay in the
  // spillable bucket (sharing 1 stage slot) instead of inflating
  // `non_spillable_bytes_`.
  auto stage_group = state_->tracker.EnsureStageGroup();
  state_->in_mem_partitions.clear();
  state_->in_mem_partitions.reserve(HashJoinState::kNumPartitions);
  for (size_t p = 0; p < HashJoinState::kNumPartitions; ++p) {
    auto part = std::make_unique<HashJoinState::BuildPartition>(
        state_->tracker.manager(), state_->tracker.work_mem_bytes(),
        state_->tracker.mem_class(), stage_group);
    part->build_tuples = std::make_unique<TupleDataCollection>(
        build_layout, &part->part_tracker);
    state_->in_mem_partitions.push_back(std::move(part));
  }

  std::array<std::vector<std::shared_ptr<RuntimeFilterState>>,
             HashJoinState::kNumPartitions>
      part_rfs;

  const uint32_t build_w = static_cast<uint32_t>(
      std::min<size_t>(pool_workers, HashJoinState::kNumPartitions));
  std::atomic<size_t> next_part{0};

  Status build_st = exec_ctx_->services.parallel_executor->RunParallel(
      build_w, exec_ctx_, [&](uint32_t /*wid*/) -> Status {
        std::string jsonb_scratch;
        while (true) {
          const size_t p = next_part.fetch_add(1, std::memory_order_relaxed);
          if (p >= HashJoinState::kNumPartitions) {
            break;
          }

          size_t part_row_total = 0;
          for (size_t i = 0; i < num_inputs; ++i) {
            part_row_total += part_refs[i][p].size();
          }
          if (part_row_total == 0) {
            continue;
          }

          HashJoinState::BuildPartition& part = *state_->in_mem_partitions[p];
          part.next_in_chain.reserve(part_row_total);

          auto& local_rfs = part_rfs[p];
          if (want_rf) {
            local_rfs.reserve(state_->rf_builds.size());
            for (const RuntimeFilterBuildSpec& spec : state_->rf_builds) {
              auto rf = MakeRuntimeFilterState(spec, state_->key_types,
                                               exec_ctx_->services.memory_manager, wm,
                                               state_->tracker.mem_class());
              rf->BeginIncrementalSpilled(wm);
              local_rfs.push_back(std::move(rf));
            }
          }

          for (size_t i = 0; i < num_inputs; ++i) {
            const HashJoinState* src = inputs[i];
            const auto& refs = part_refs[i][p];
            for (size_t ri = 0; ri < refs.size(); ++ri) {
              if ((ri % kCancelCheckStride) == 0 && exec_ctx_ != nullptr) {
                if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
                  return st;
                }
              }
              const BuildRowRef& ref = refs[ri];
              const uint8_t* src_ptr = src->build_tuples->RowPtr(ref.row_id);
              const uint64_t new_id =
                  part.build_tuples->AppendCompactRow(src_ptr);
              part.next_in_chain.push_back(HashJoinState::kNoNext);

              const uint8_t* dst_ptr = part.build_tuples->RowPtr(new_id);
              uint64_t* bucket_idx_ptr =
                  part.build_ht.Find(ref.hash, [&](uint64_t b_idx) {
                    const uint64_t head_id =
                        part.key_buckets[static_cast<size_t>(b_idx)].head;
                    return build_layout.EqualCompactRowRanges(
                        part.build_tuples->RowPtr(head_id), dst_ptr, 0, k);
                  });

              if (bucket_idx_ptr != nullptr) {
                HashJoinState::KeyBucket& bucket =
                    part.key_buckets[static_cast<size_t>(*bucket_idx_ptr)];
                part.next_in_chain[static_cast<size_t>(bucket.tail)] = new_id;
                bucket.tail = new_id;
              } else {
                const uint64_t new_bucket_idx =
                    static_cast<uint64_t>(part.key_buckets.size());
                part.key_buckets.push_back(
                    HashJoinState::KeyBucket{new_id, new_id});
                (void)part.build_ht.InsertUnique(ref.hash, new_bucket_idx);
              }

              if (!local_rfs.empty()) {
                std::string comp_key_scratch;
                for (size_t rf_i = 0; rf_i < state_->rf_builds.size(); ++rf_i) {
                  FeedCompactRowToIncrementalRf(
                      local_rfs[rf_i].get(), state_->rf_builds[rf_i],
                      build_layout, dst_ptr, read_compact_key, &jsonb_scratch,
                      &comp_key_scratch);
                }
              }
            }
          }

          if (state_->build_outer && part.build_tuples->RowCount() > 0) {
            const size_t cnt = static_cast<size_t>(part.build_tuples->RowCount());
            part.build_matched = std::make_unique<std::atomic<uint8_t>[]>(cnt);
            for (size_t i = 0; i < cnt; ++i) {
              part.build_matched[i].store(0, std::memory_order_relaxed);
            }
            part.build_matched_count = cnt;
          }
          part.SyncAuxTrackedBytes();
        }
        return Status::Ok();
      });

  if (!build_st.ok()) {
    cleanup_all();
    return build_st;
  }

  // Phase 3: Retain any `build_outer` NULL-key build rows inside a fresh
  // `state_->build_tuples` (addressed via `kNullKeyPartIdx` during `Drain()`),
  // release all worker states, merge the <= 16 partition RFs in O(P), and
  // publish.
  std::unique_ptr<TupleDataCollection> null_key_tuples;
  if (state_->build_outer) {
    size_t total_null_rows = 0;
    for (const auto& nr : null_key_refs) {
      total_null_rows += nr.size();
    }
    if (total_null_rows > 0) {
      null_key_tuples =
          std::make_unique<TupleDataCollection>(build_layout, &state_->tracker);
      for (size_t i = 0; i < num_inputs; ++i) {
        const HashJoinState* src = inputs[i];
        for (uint64_t rid : null_key_refs[i]) {
          (void)null_key_tuples->AppendCompactRow(
              src->build_tuples->RowPtr(rid));
        }
      }
    }
  }

  // Release worker states & coordinator's old single-HT buffers cleanly.
  for (auto& local : locals) {
    local->Cleanup();
  }
  state_->build_ht.Reset();
  std::vector<HashJoinState::KeyBucket>().swap(state_->key_buckets);
  std::vector<uint64_t>().swap(state_->next_in_chain);
  state_->build_matched.reset();
  state_->build_matched_count = 0;
  if (state_->build_tuples != nullptr) {
    state_->build_tuples->Reset();
  }
  if (null_key_tuples != nullptr) {
    state_->build_tuples = std::move(null_key_tuples);
    state_->AllocateBuildMatched(
        static_cast<size_t>(state_->build_tuples->RowCount()));
  } else {
    state_->SyncAuxTrackedBytes();
  }

  if (want_rf) {
    for (size_t rf_i = 0; rf_i < state_->rf_builds.size(); ++rf_i) {
      const RuntimeFilterBuildSpec& spec = state_->rf_builds[rf_i];
      auto merged_rf = MakeRuntimeFilterState(spec, state_->key_types,
                                              exec_ctx_->services.memory_manager, wm,
                                              state_->tracker.mem_class());
      merged_rf->BeginIncrementalSpilled(wm);
      for (size_t p = 0; p < HashJoinState::kNumPartitions; ++p) {
        if (rf_i < part_rfs[p].size() && part_rfs[p][rf_i] != nullptr) {
          merged_rf->MergeFrom(*part_rfs[p][rf_i]);
        }
      }
      merged_rf->total_build_rows = state_->total_build_rows;
      merged_rf->FinalizeExactOrBitset();
      merged_rf->published = true;
      exec_ctx_->state.runtime_filters->Publish(spec.filter_id, std::move(merged_rf));
    }
  }

  // Fold aggregate partition peak memory into telemetry once.
  uint64_t total_part_peak = 0;
  for (const auto& part : state_->in_mem_partitions) {
    if (part != nullptr) {
      total_part_peak += part->part_tracker.peak_bytes();
    }
  }
  if (state_->telemetry != nullptr && state_->plan_node != nullptr &&
      total_part_peak > 0) {
    state_->telemetry->RecordMemoryStats(state_->plan_node, total_part_peak, 0,
                                         0);
  }

  state_->use_partitioned_build = true;
  state_->ReportTelemetry();
  state_->build_finalized = true;
  return true;
}

// =============================================================================
// HashJoinProbeOp
// =============================================================================

HashJoinProbeOp::HashJoinProbeOp(
    std::shared_ptr<HashJoinState> state,
    std::vector<std::unique_ptr<BoundExpr>> probe_keys,
    std::unique_ptr<BoundExpr> residual_condition, const ExecContext* exec_ctx,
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
        state_->residual_condition = std::move(residual_condition);
      }
      state_->InitResidualChunk();
    }
    state_->InitResidualChunkFor(&probe_local_.cand_chunk);
  }
}

std::unique_ptr<PhysicalOperator> HashJoinProbeOp::CloneForWorker() const {
  // Pre-allocate all 16 depth-0 probe partition files on the coordinator
  // thread strictly before parallel probe workers spawn, eliminating any race
  // on `state_->probe_partitions.empty()`.
  if (state_ != nullptr && state_->spilled) {
    state_->EnsureProbePartitionsInitialized();
  }

  std::vector<std::unique_ptr<BoundExpr>> cloned_keys;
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

  // RAII guard ensures reusable `active_key_vecs_` and `combined_probe_`
  // release any shallow shared references into `input` before returning so
  // upstream `source_chunk.Reset()` reuses its buffers in-place.
  struct ProbeKeyRefGuard {
    std::vector<Vector>* keys;
    std::vector<Vector>* combined;
    ~ProbeKeyRefGuard() noexcept {
      combined->clear();
      for (Vector& kv : *keys) {
        kv.ReleaseSharedRef();
      }
    }
  } ref_guard{&active_key_vecs_, &combined_probe_};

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
              state_->probe_partitions[part_idx].AppendRecord(spill_buf);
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
        if (Status st = state_->probe_partitions[p].AppendRecord(rec);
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
  //    `null_key_build_file`).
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

  // 2. In-memory `!build_outer` path: nothing left to emit post-EOF.
  if (!state_->build_outer) {
    output->SetCardinality(0);
    return OperatorResult::FINISHED;
  }

  // 3. In-memory `build_outer` (`LEFT` / `FULL`) path: stream every build row
  //    not marked matched during probing (including NULL-key build rows),
  //    padded with NULLs on all probe columns.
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
      if (state_->IsBuildMatched(b_idx)) {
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
        cur_coll =
            state_->in_mem_partitions[in_mem_drain_part_idx_]->build_tuples.get();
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
        if (state_->IsBuildMatched(packed)) {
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
  if (probe_cols > 0) {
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

namespace {

// Concurrent Grace-Hash partition-pair drain worker spawned by
// `HashJoinProbeOp::CreateParallelDrainWorker(drain_workers)`.
//
// Each worker owns an isolated `HashJoinState` (`local_state_`) whose
// `work_mem` budget is scaled to
// `max(kMinWorkMemBytes, parent_work_mem / drain_workers)` (sharing
// `MemoryManager` and thread-safe telemetry). Workers claim `PendingPair`s
// from `parent_->pending_pairs` under `parent_->parallel_drain_mu`, push any
// recursive skew child pairs beyond the first back onto the shared queue so
// idle siblings can help drain them, and race atomically via
// `parent_->parallel_null_key_claimed` to stream `null_key_build_file` at most
// once.
class SpilledHashJoinDrainWorkerOp final : public PhysicalOperator {
 public:
  SpilledHashJoinDrainWorkerOp(std::shared_ptr<HashJoinState> parent,
                               uint32_t drain_workers)
      : parent_(std::move(parent)) {
    if (parent_ == nullptr) {
      return;
    }

    const uint32_t eff_w = std::max<uint32_t>(1, drain_workers);
    const uint64_t parent_wm = (parent_->exec_ctx != nullptr)
                                   ? parent_->exec_ctx->config.work_mem_bytes
                                   : kDefaultWorkMemBytes;
    const bool has_global_arbitration =
        parent_->exec_ctx != nullptr &&
        parent_->exec_ctx->services.memory_manager != nullptr &&
        parent_->exec_ctx->services.memory_manager->MaxQueryMemoryBytes() > 0;
    const uint64_t worker_wm =
        (parent_wm == 0)
            ? 0
            : (has_global_arbitration
                   ? parent_wm
                   : std::max<uint64_t>(kMinWorkMemBytes, parent_wm / eff_w));

    local_state_ = std::make_shared<HashJoinState>(
        parent_->exec_ctx, parent_->telemetry, parent_->plan_node, worker_wm);
    local_state_->tracker.AttachStageGroup(
        parent_->tracker.EnsureStageGroup());
    local_state_->spill_dir = parent_->spill_dir;
    local_state_->join_type = parent_->join_type;
    local_state_->build_outer = parent_->build_outer;
    local_state_->probe_outer = parent_->probe_outer;
    local_state_->output_build_first = parent_->output_build_first;
    local_state_->key_types = parent_->key_types;
    local_state_->build_types = parent_->build_types;
    local_state_->probe_types = parent_->probe_types;
    local_state_->output_types = parent_->output_types;
    local_state_->key_layout = parent_->key_layout;
    local_state_->build_layout = parent_->build_layout;
    local_state_->probe_layout = parent_->probe_layout;
    local_state_->layouts_initialized = parent_->layouts_initialized;
    local_state_->null_safe_keys = parent_->null_safe_keys;
    local_state_->mark_null_aware = parent_->mark_null_aware;
    local_state_->mark_uncorrelated_equi = parent_->mark_uncorrelated_equi;
    local_state_->total_build_rows = parent_->total_build_rows;
    local_state_->build_has_null_key = parent_->build_has_null_key;
    if (parent_->residual_condition != nullptr) {
      local_state_->residual_condition = parent_->residual_condition->Clone();
    }
    if (parent_->mark_test_expr != nullptr) {
      local_state_->mark_test_expr = parent_->mark_test_expr->Clone();
    }

    if (local_state_->layouts_initialized) {
      local_state_->build_tuples = std::make_unique<TupleDataCollection>(
          local_state_->build_layout, &local_state_->tracker);
      local_state_->spilled_probe_chunk.Initialize(
          local_state_->probe_layout.types(), kStandardVectorSize);
    }
    local_state_->InitResidualChunk();

    local_state_->spilled = true;
    local_state_->pairs_prepared = true;
    local_state_->build_finalized = true;
    local_state_->keep_open_on_empty_pairs = true;
    local_state_->spill_phase = HashJoinState::SpillPhase::LOAD_NEXT_PAIR;
  }

  ~SpilledHashJoinDrainWorkerOp() override { Close(); }

  [[nodiscard]] const std::vector<LogicalType>& OutputTypes()
      const noexcept override {
    return parent_->output_types;
  }

  [[nodiscard]] Result<OperatorResult> Execute(const DataChunk& /*input*/,
                                               DataChunk* /*output*/) override {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "SpilledHashJoinDrainWorkerOp::Execute should never be called");
  }

  [[nodiscard]] Result<OperatorResult> Drain(DataChunk* output) override {
    if (output == nullptr || parent_ == nullptr || local_state_ == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "SpilledHashJoinDrainWorkerOp::Drain called with null argument");
    }

    output->Reset();
    const size_t k = parent_->key_types.size();
    const size_t build_cols = parent_->build_types.size();
    const size_t probe_cols = parent_->probe_types.size();
    const size_t build_offset = parent_->output_build_first ? 0 : probe_cols;
    const size_t probe_offset = parent_->output_build_first ? build_cols : 0;

    while (true) {
      if (parent_->exec_ctx != nullptr) {
        if (Status st = parent_->exec_ctx->CheckCancelled(); !st.ok()) {
          Close();
          return st;
        }
      }

      // If this worker won the atomic claim on `parent_->null_key_build_file`,
      // stream NULL-padded unmatched build rows straight out of it.
      if (streaming_null_keys_) {
        size_t out_row = 0;
        while (null_key_reader_.Valid() && out_row < kStandardVectorSize) {
          if (build_cols > 0) {
            if (Status st = parent_->build_layout.DeserializeRowToChunkAt(
                    null_key_reader_.Payload(), k, build_cols, output, out_row,
                    build_offset);
                !st.ok()) {
              Close();
              return st;
            }
          }
          if (probe_cols > 0) {
            NullPadChunkCols(output, out_row, probe_offset, probe_cols);
          }
          ++out_row;
          null_key_reader_.Next();
        }
        if (!null_key_reader_.status().ok()) {
          Status err = null_key_reader_.status();
          Close();
          return err;
        }
        if (out_row > 0) {
          output->SetCardinality(out_row);
          return OperatorResult::HAVE_MORE_OUTPUT;
        }

        null_key_reader_ = SequentialSpillFile::Reader{};
        streaming_null_keys_ = false;
        Close();
        return OperatorResult::FINISHED;
      }

      // Whenever `local_state_` is ready for a new partition pair, claim one
      // from `parent_->pending_pairs` under `parallel_drain_mu`.
      if (local_state_->spill_phase ==
              HashJoinState::SpillPhase::LOAD_NEXT_PAIR &&
          local_state_->pending_pairs.empty()) {
        bool claimed_pair = false;
        {
          std::lock_guard<std::mutex> lk(parent_->parallel_drain_mu);
          if (!parent_->pending_pairs.empty()) {
            local_state_->pending_pairs.push_back(
                std::move(parent_->pending_pairs.back()));
            parent_->pending_pairs.pop_back();
            claimed_pair = true;
          }
        }

        if (!claimed_pair) {
          if (parent_->build_outer &&
              parent_->null_key_build_file.RecordCount() > 0 &&
              !parent_->parallel_null_key_claimed.exchange(
                  true, std::memory_order_acq_rel)) {
            null_key_reader_ = parent_->null_key_build_file.NewReader();
            if (!null_key_reader_.status().ok()) {
              Status err = null_key_reader_.status();
              Close();
              return err;
            }
            streaming_null_keys_ = true;
            continue;
          }

          Close();
          return OperatorResult::FINISHED;
        }
      }

      auto res = local_state_->NextSpilledOutputChunk(output);
      if (!res.ok()) {
        Close();
        return res.status();
      }

      // If recursive skew splitting produced multiple child pairs inside
      // `local_state_->pending_pairs`, publish the surplus back onto
      // `parent_->pending_pairs` so idle drain workers can share the load.
      if (local_state_->pending_pairs.size() > 1) {
        std::lock_guard<std::mutex> lk(parent_->parallel_drain_mu);
        while (local_state_->pending_pairs.size() > 1) {
          parent_->pending_pairs.push_back(
              std::move(local_state_->pending_pairs.back()));
          local_state_->pending_pairs.pop_back();
        }
      }

      if (res.value() == SourceResult::HAVE_MORE_OUTPUT) {
        return OperatorResult::HAVE_MORE_OUTPUT;
      }
      // `SourceResult::FINISHED` with `keep_open_on_empty_pairs == true` means
      // the claimed partition pair finished (possibly with 0 matching rows);
      // loop immediately to claim the next pair from `parent_->pending_pairs`.
    }
  }

  void Close() noexcept override {
    // Always destroy `null_key_reader_` strictly before parent `Cleanup()`
    // unlinks `parent_->null_key_build_file`.
    null_key_reader_ = SequentialSpillFile::Reader{};
    streaming_null_keys_ = false;
    if (local_state_ != nullptr) {
      local_state_->Cleanup();
    }
  }

 private:
  std::shared_ptr<HashJoinState> parent_;
  std::shared_ptr<HashJoinState> local_state_;
  SequentialSpillFile::Reader null_key_reader_;
  bool streaming_null_keys_ = false;
};

}  // namespace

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
      ((state_->build_outer && state_->null_key_build_file.RecordCount() > 0)
           ? 1u
           : 0u);
  if (work_units == 0) {
    return uint32_t{0};
  }
  return static_cast<uint32_t>(std::min<size_t>(max_workers, work_units));
}

std::unique_ptr<PhysicalOperator> HashJoinProbeOp::CreateParallelDrainWorker(
    uint32_t drain_workers) {
  return std::make_unique<SpilledHashJoinDrainWorkerOp>(state_, drain_workers);
}

}  // namespace rocksql
