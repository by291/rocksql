#pragma once

// =============================================================================
// execution/operators/hash_join_internal.hpp — Private Hash Join Helpers
// =============================================================================
//
// Strictly private to `src/execution/operators/hash_join*.cpp` (enforced by
// `scripts/check_layer_deps.py` Rule 2t). Centralizes shared helpers across
// build (`hash_join_build.cpp`), probe (`hash_join_probe.cpp`), and spill
// (`hash_join_spill.cpp`) translation units so there is a single source of
// truth for:
//   - Compact build-key decoding (`ReadCompactBuildKey` with NULL guard)
//   - FIFO duplicate-key hash-chain linking (`LinkBuildRowInChain` /
//     `LinkBuildRowInHt`) over `build_layout`
//   - Spilled unmatched build-row streaming (`StreamUnmatchedSpillBuildBatch`)
//   - Immutable worker-state metadata cloning (`CloneJoinWorkerMetadata`)
//   - Vectorized probe payload projection (`ProjectProbeColumns` /
//     `ProjectProbeColumnsIdentity`)
//   - Incremental Runtime Filter ingestion and join key expression evaluation
//   - Factory for `SpilledHashJoinDrainWorkerOp`
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/types/composite_codec.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operators/join_operators.hpp"
#include "execution/spill_partition_set.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql::hash_join_detail {

inline constexpr size_t kCancelCheckStride = kSpillCancelCheckStride;

[[nodiscard]] constexpr uint64_t HashSeedForDepth(uint32_t depth) noexcept {
  return SpillHashSeedForDepth(depth);
}

[[nodiscard]] constexpr size_t PartitionOfHash(uint64_t hash) noexcept {
  return SpillPartitionOfHash(hash, HashJoinState::kNumPartitions);
}

// =============================================================================
// Compact Build Row & Runtime Filter Helpers
// =============================================================================

// Decodes column `col` from a compact `build_layout` row into a `Value`.
// Always checks `RowLayout::IsNull(row, col)` first so nullable key slots
// (e.g., `IS NOT DISTINCT FROM` keys) never read uninitialized payload bytes.
[[nodiscard]] inline Value ReadCompactBuildKey(const RowLayout& build_layout,
                                               const uint8_t* row, size_t col) {
  const LogicalType& t = build_layout.types()[col];
  if (RowLayout::IsNull(row, col)) {
    return Value::Null(t);
  }

  switch (t.id) {
    case TypeId::BOOLEAN:
      return Value::MakeBool(build_layout.GetBool(row, col));
    case TypeId::INT4:
      return Value::MakeInt4(build_layout.GetInt4(row, col));
    case TypeId::INT8:
      return Value::MakeInt8(build_layout.GetInt8(row, col));
    case TypeId::FLOAT8:
      return Value::MakeFloat8(build_layout.GetFloat8(row, col));
    case TypeId::NUMERIC:
      return Value::MakeNumeric(build_layout.GetNumeric(row, col), t.precision,
                                t.scale);
    case TypeId::DATE:
      return Value::MakeDate(build_layout.GetDate(row, col));
    case TypeId::TIMESTAMP:
      return Value::MakeTimestamp(build_layout.GetTimestamp(row, col));
    case TypeId::TIMESTAMPTZ:
      return Value::MakeTimestampTz(build_layout.GetTimestampTz(row, col));
    case TypeId::INTERVAL:
      return Value::MakeInterval(build_layout.GetInterval(row, col));
    case TypeId::UUID:
      return Value::MakeUuid(build_layout.GetUuid(row, col));
    case TypeId::TEXT:
      return Value::MakeText(std::string(build_layout.GetStringView(row, col)));
    case TypeId::BYTEA:
      return Value::MakeBytea(
          std::string(build_layout.GetStringView(row, col)));
    case TypeId::JSONB:
      return Value::MakeJsonb(
          std::string(build_layout.GetStringView(row, col)));
    case TypeId::JSONPATH:
      return Value::MakeJsonpath(
          std::string(build_layout.GetStringView(row, col)));
    case TypeId::VECTOR:
      return Value::MakeVector(
          std::string(build_layout.GetStringView(row, col)), t.vector_dim);
    case TypeId::GEOMETRY:
      return Value::MakeGeometry(
          std::string(build_layout.GetStringView(row, col)), t.GeomSubtype(),
          t.GeomSrid());
    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      auto res = DecodeCompositeCell(t, build_layout.GetStringView(row, col));
      return res.ok() ? std::move(res).value() : Value::Null(t);
    }
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Value::Null();
  }
  return Value::Null();
}

// Constructs a single-column or multi-column composite `RuntimeFilterState`
// matching `spec` against `key_types`.
[[nodiscard]] inline std::shared_ptr<RuntimeFilterState> MakeRuntimeFilterState(
    const RuntimeFilterBuildSpec& spec,
    const std::vector<LogicalType>& key_types, const ExecContext* exec_ctx,
    uint64_t work_mem_bytes) {
  const bool use_qp = exec_ctx != nullptr &&
                      exec_ctx->state.query_memory_pool != nullptr &&
                      (exec_ctx->services.memory_pool == nullptr ||
                       exec_ctx->state.query_memory_pool->root() ==
                           exec_ctx->services.memory_pool);
  RootMemoryPool* root =
      (exec_ctx != nullptr) ? exec_ctx->services.memory_pool : nullptr;
  const MemoryClass mem_class = ExecMemoryClass(exec_ctx);
  if (spec.IsComposite()) {
    std::vector<LogicalType> c_types;
    c_types.reserve(spec.build_key_indices.size());
    for (size_t kcol : spec.build_key_indices) {
      c_types.push_back(key_types[kcol]);
    }
    return use_qp ? std::make_shared<RuntimeFilterState>(
                        spec.filter_id, std::move(c_types),
                        exec_ctx->state.query_memory_pool, work_mem_bytes)
                  : std::make_shared<RuntimeFilterState>(
                        spec.filter_id, std::move(c_types), root,
                        work_mem_bytes, mem_class);
  }

  return use_qp ? std::make_shared<RuntimeFilterState>(
                      spec.filter_id, key_types[spec.build_key_idx],
                      exec_ctx->state.query_memory_pool, work_mem_bytes)
                : std::make_shared<RuntimeFilterState>(
                      spec.filter_id, key_types[spec.build_key_idx], root,
                      work_mem_bytes, mem_class);
}

// Feeds one compact build row into an incremental single-column or composite
// `RuntimeFilterState` (gathering potentially non-contiguous `build_key_indices`).
inline void FeedCompactRowToIncrementalRf(RuntimeFilterState* rf,
                                          const RuntimeFilterBuildSpec& spec,
                                          const RowLayout& build_layout,
                                          const uint8_t* ptr,
                                          std::string* jsonb_scratch,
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
        AppendCanonicalKey(ReadCompactBuildKey(build_layout, ptr, kcol),
                           composite_key_scratch);
      }
    }
    rf->AddIncrementalCompositeKey(*composite_key_scratch, kh);
    return;
  }

  const size_t kcol = spec.build_key_idx;
  if (!RowLayout::IsNull(ptr, kcol)) {
    const uint64_t kh = build_layout.HashCompactRowRange(
        ptr, kcol, 1, /*seed=*/0, jsonb_scratch);
    rf->AddIncrementalKey(ReadCompactBuildKey(build_layout, ptr, kcol), kh);
  }
}

// Feeds one vector-batch build row into an incremental single-column or
// composite `RuntimeFilterState`.
inline void FeedVectorRowToIncrementalRf(RuntimeFilterState* rf,
                                         const RuntimeFilterBuildSpec& spec,
                                         const std::vector<Vector>& key_vecs,
                                         size_t row, std::string* jsonb_scratch,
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

// =============================================================================
// Hash Table FIFO Chain & Worker Metadata Helpers
// =============================================================================

// Inserts `row_id` (already appended to `tuples` and `next_in_chain`) into `ht`
// and `key_buckets` as a brand-new unique bucket without re-probing `ht`.
inline void InsertUniqueBuildKeyBucket(
    LinearProbingHashTable& ht,
    std::vector<HashJoinState::KeyBucket>& key_buckets, uint64_t row_id,
    uint64_t hash) {
  const uint64_t new_bucket_idx = static_cast<uint64_t>(key_buckets.size());
  key_buckets.push_back(HashJoinState::KeyBucket{row_id, row_id});
  (void)ht.InsertUnique(hash, new_bucket_idx);
}

// Returns true iff `(ht, key_buckets, tuples)` already contains a build row
// whose `[0, key_vecs.size())` columns equal `key_vecs[row_idx]`.
//
// Uses `build_layout` (`EqualCompactRowRangeToVectors`) so null-bitmap byte
// widths match `tuples` regardless of payload column counts.
[[nodiscard]] inline bool ContainsBuildKeyInVectors(
    const LinearProbingHashTable& ht, const TupleDataCollection& tuples,
    const RowLayout& build_layout,
    const std::vector<HashJoinState::KeyBucket>& key_buckets, uint64_t hash,
    std::span<const Vector> key_vecs, size_t row_idx) {
  return ht.Find(hash, [&](uint64_t b_idx) {
    const uint64_t head_id = key_buckets[static_cast<size_t>(b_idx)].head;
    return build_layout.EqualCompactRowRangeToVectors(tuples.RowPtr(head_id), 0,
                                                      key_vecs, row_idx);
  }) != nullptr;
}

// Returns true iff `(ht, key_buckets, tuples)` already contains a build row
// whose `[0, num_keys)` columns equal compact `row_ptr`.
[[nodiscard]] inline bool ContainsBuildKeyCompact(
    const LinearProbingHashTable& ht, const TupleDataCollection& tuples,
    const RowLayout& build_layout,
    const std::vector<HashJoinState::KeyBucket>& key_buckets, size_t num_keys,
    uint64_t hash, const uint8_t* row_ptr) {
  return ht.Find(hash, [&](uint64_t b_idx) {
    const uint64_t head_id = key_buckets[static_cast<size_t>(b_idx)].head;
    return build_layout.EqualCompactRowRanges(tuples.RowPtr(head_id), row_ptr,
                                              0, num_keys);
  }) != nullptr;
}

// Links `row_id` (already appended to `tuples` and `next_in_chain`) into `ht`
// and `key_buckets` in FIFO order for duplicate keys.
//
// CRITICAL: Always compares keys using `build_layout` (`EqualCompactRowRanges`
// over `[0, num_keys)`), NEVER `key_layout` — `build_layout`'s null-bitmap
// byte width depends on `key_cols + build_cols` and can differ from
// `key_layout` when `key_cols <= 8 < key_cols + build_cols`.
inline void LinkBuildRowInChain(
    LinearProbingHashTable& ht, const TupleDataCollection& tuples,
    const RowLayout& build_layout, size_t num_keys,
    std::vector<HashJoinState::KeyBucket>& key_buckets,
    std::vector<uint64_t>& next_in_chain, uint64_t row_id,
    const uint8_t* row_ptr, uint64_t hash) {
  uint64_t* bucket_idx_ptr = ht.Find(hash, [&](uint64_t b_idx) {
    const uint64_t head_id = key_buckets[static_cast<size_t>(b_idx)].head;
    return build_layout.EqualCompactRowRanges(tuples.RowPtr(head_id), row_ptr,
                                              0, num_keys);
  });

  if (bucket_idx_ptr != nullptr) {
    HashJoinState::KeyBucket& bucket =
        key_buckets[static_cast<size_t>(*bucket_idx_ptr)];
    next_in_chain[static_cast<size_t>(bucket.tail)] = row_id;
    bucket.tail = row_id;
  } else {
    InsertUniqueBuildKeyBucket(ht, key_buckets, row_id, hash);
  }
}

// Convenience wrapper linking `row_id` into `state->build_ht`.
inline void LinkBuildRowInHt(HashJoinState* state, uint64_t row_id,
                             uint64_t hash, const uint8_t* row_ptr) {
  LinkBuildRowInChain(state->build_ht, *state->build_tuples,
                      state->build_layout, state->key_types.size(),
                      state->key_buckets, state->next_in_chain, row_id, row_ptr,
                      hash);
}

// Copies strictly the common immutable join configuration and schema metadata
// shared between parallel build worker states (`CreateWorkerSink`) and
// parallel spilled-drain worker states (`SpilledHashJoinDrainWorkerOp`).
// Callers separately initialize mutable or path-specific fields (e.g.,
// `rf_builds` for build workers vs layouts, `total_build_rows`,
// `build_has_null_key`, and cloned residual/mark expressions for drain workers).
inline void CloneJoinWorkerMetadata(const HashJoinState& src,
                                    HashJoinState* dst) {
  dst->spill_dir = src.spill_dir;
  dst->join_type = src.join_type;
  dst->build_outer = src.build_outer;
  dst->probe_outer = src.probe_outer;
  dst->output_build_first = src.output_build_first;
  dst->has_residual_condition =
      src.has_residual_condition || (src.residual_condition != nullptr);
  dst->null_safe_keys = src.null_safe_keys;
  dst->mark_null_aware = src.mark_null_aware;
  dst->mark_uncorrelated_equi = src.mark_uncorrelated_equi;
  dst->build_types = src.build_types;
  dst->probe_types = src.probe_types;
  dst->output_types = src.output_types;
}

// =============================================================================
// Key Expression Evaluation & NULL-Key Disqualification Helpers
// =============================================================================

// Registers every non-null key expression into `exec` and pre-allocates
// reusable output `Vector` slots in `out_vecs`. If any key is null, leaves
// `exec` incomplete so `EvaluateKeyExpressions` returns `INTERNAL_ERROR`.
inline void InitKeyExecutorAndBuffers(
    const std::vector<std::unique_ptr<PhysicalExpr>>& keys,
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

[[nodiscard]] inline Status EvaluateKeyExpressions(
    const std::vector<std::unique_ptr<PhysicalExpr>>& keys,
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
inline void EnsureLocalResidualExecutor(const PhysicalExpr& expr,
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
[[nodiscard]] inline bool RowHasDisqualifiedNullKey(
    std::span<const Vector> key_vecs, size_t row_idx,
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

// Checks whether a compact build row has any disqualified NULL join key in
// `[0 .. num_keys)` (skipping `null_safe_keys[i] == true` columns).
[[nodiscard]] inline bool CompactBuildRowHasDisqualifiedNullKey(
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

// =============================================================================
// Vector Projection, Single-FD Spill Setup & RAII Guard Helpers
// =============================================================================

// Returns true iff two `LogicalType`s share identical physical `VectorBuffer`
// payload layout and numeric scaling so `Vector::CopySlotFrom` is strictly safe
// (e.g., differing only in `NUMERIC` display precision or `STRUCT` field names
// / `type_oid`, never differing in `TypeId`, `NUMERIC` scale, or `STRUCT`
// arity).
[[nodiscard]] inline bool TypesPhysicallyCompatible(
    const LogicalType& a, const LogicalType& b) noexcept {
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

// Unified zero-copy type-safe projection of probe payload columns into
// `output->data(probe_offset ..)`.
//
// Template parameter `Identity`:
//   - `true`: 1:1 identity order `[0 .. out_count)` (`dst.Reference(src)` on
//     exact type match, used by `ProbeMarkBatch` and `ProbeSingleBatch`).
//   - `false`: reordered / duplicated rows via `*probe_sel`
//     (`dst.ReferenceAndSlice(src, *probe_sel, out_count)` on exact type match).
template <bool Identity>
[[nodiscard]] inline Status ProjectProbeColumnsImpl(
    std::span<const Vector> probe_payload_vecs,
    const SelectionVector* probe_sel, size_t out_count, DataChunk* output,
    size_t probe_offset, const TimeZoneSpec* tz = nullptr) {
  if (out_count == 0 || probe_payload_vecs.empty()) {
    return Status::Ok();
  }

  for (size_t c = 0; c < probe_payload_vecs.size(); ++c) {
    const Vector& src = probe_payload_vecs[c];
    Vector& dst = output->data(probe_offset + c);

    if (src.type() == dst.type()) {
      if constexpr (Identity) {
        dst.Reference(src);
      } else {
        dst.ReferenceAndSlice(src, *probe_sel, out_count);
      }
    } else if (src.type().id == TypeId::SQL_NULL ||
               dst.type().id == TypeId::SQL_NULL) {
      dst.SetConstant(Value::Null(dst.type()));
    } else if (TypesPhysicallyCompatible(src.type(), dst.type())) {
      dst.EnsureCapacity(out_count);
      for (size_t i = 0; i < out_count; ++i) {
        const size_t src_row = Identity ? i : probe_sel->get_index(i);
        if (src.IsNull(src_row)) {
          dst.SetNull(i);
        } else {
          dst.CopySlotFrom(i, src, src_row);
        }
      }
    } else {
      dst.EnsureCapacity(out_count);
      for (size_t i = 0; i < out_count; ++i) {
        const size_t src_row = Identity ? i : probe_sel->get_index(i);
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

[[nodiscard]] inline Status ProjectProbeColumns(
    std::span<const Vector> probe_payload_vecs,
    const SelectionVector& probe_sel, size_t out_count, DataChunk* output,
    size_t probe_offset, const TimeZoneSpec* tz = nullptr) {
  return ProjectProbeColumnsImpl<false>(probe_payload_vecs, &probe_sel,
                                        out_count, output, probe_offset, tz);
}

[[nodiscard]] inline Status ProjectProbeColumnsIdentity(
    std::span<const Vector> probe_payload_vecs, size_t input_count,
    DataChunk* output, size_t probe_offset, const TimeZoneSpec* tz = nullptr) {
  return ProjectProbeColumnsImpl<true>(probe_payload_vecs, nullptr, input_count,
                                       output, probe_offset, tz);
}

// RAII guard guaranteeing persistent worker-local `cand_chunk` and
// `mark_test_vec` NEVER retain shallow shared references into upstream `input`
// chunks across probe invocations or error/cancellation returns.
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

// RAII guard ensuring reusable key and combined-column vector buffers release
// shallow shared references into upstream input chunks on every exit path so
// upstream chunks can reuse buffers in-place without CoW detachment.
struct KeyAndCombinedRefGuard {
  std::vector<Vector>* keys;
  std::vector<Vector>* combined;

  ~KeyAndCombinedRefGuard() noexcept {
    combined->clear();
    for (Vector& kv : *keys) {
      kv.ReleaseSharedRef();
    }
  }
};

// Lazily initializes `state->build_partitions` (16 partitions) and, when
// `PreservesUnmatchedBuild()`, `state->null_key_build_writer` (1 partition),
// sharing ONE `SpillBackingFile` (`state->build_spill_file`) so each worker or
// coordinator opens at most 1 OS spill fd even on outer joins with NULL keys.
inline void EnsureBuildSpillWriters(HashJoinState* state,
                                    const ExecContext* ctx) {
  if (state->build_partitions.NumPartitions() > 0) {
    return;
  }

  const SpillCompressionCodec compress = SpillCompressionForExec(ctx);
  SpillEngine* engine = SpillEngineForExec(ctx);
  if (state->build_spill_file == nullptr) {
    state->build_spill_file =
        std::make_shared<SpillBackingFile>(state->spill_dir, "hj_b_d0", engine);
  }
  state->build_partitions.Init(
      HashJoinState::kNumPartitions, state->spill_dir, "hj_b_d0", compress,
      engine, &state->spill_scratch_pool, state->build_spill_file);
  if (state->PreservesUnmatchedBuild()) {
    state->null_key_build_writer.Init(
        /*num_partitions=*/1u, state->spill_dir, "hj_b_d0", compress, engine,
        &state->spill_scratch_pool, state->build_spill_file);
  }
}

// Ensures `state->build_part_handles` holds exactly `kNumPartitions` indexed
// slots (`[0 .. kNumPartitions)`) so zero-copy worker handle `Append`s and
// `HashJoinProbeOp::PartitionSpilledProbeBatch` can index by `part_idx` in
// O(1) before `PrepareSpilledPairs()` compacts/prunes them.
inline void EnsureBuildPartHandleSlots(HashJoinState* state) {
  if (state->build_part_handles.size() < HashJoinState::kNumPartitions) {
    state->build_part_handles.resize(HashJoinState::kNumPartitions);
  }
}

// Streams up to `max_rows` unmatched or null-key spilled build rows from
// `reader` into `output`, NULL-padding probe columns strictly when
// `state.build_outer` is true (`LEFT`/`FULL`; omitted for `RIGHT_ANTI`).
// Returns the number of rows written (`0` indicates clean EOF on `reader`).
[[nodiscard]] inline Result<size_t> StreamUnmatchedSpillBuildBatch(
    const HashJoinState& state, SpillPartitionHandle::Reader& reader,
    DataChunk* output, size_t max_rows = kStandardVectorSize) {
  const size_t k = state.key_types.size();
  const size_t build_cols = state.build_types.size();
  const size_t probe_cols = state.probe_types.size();
  const size_t build_offset = state.output_build_first ? 0 : probe_cols;
  const size_t probe_offset = state.output_build_first ? build_cols : 0;

  size_t out_row = 0;
  while (reader.Valid() && out_row < max_rows) {
    if (build_cols > 0) {
      if (Status st = state.build_layout.DeserializeRowToChunkAt(
              reader.Payload(), k, build_cols, output, out_row, build_offset);
          !st.ok()) {
        return st;
      }
    }
    if (state.build_outer && probe_cols > 0) {
      NullPadChunkCols(output, out_row, probe_offset, probe_cols);
    }
    ++out_row;
    reader.Next();
  }

  if (!reader.status().ok()) {
    return reader.status();
  }
  return out_row;
}

// Factory for the concurrent Grace-Hash spilled partition-pair drain worker
// (defined in `hash_join_spill.cpp`, invoked by `HashJoinProbeOp` in
// `hash_join_probe.cpp`).
[[nodiscard]] std::unique_ptr<PhysicalOperator> MakeSpilledHashJoinDrainWorker(
    std::shared_ptr<HashJoinState> shared_state, uint32_t drain_workers);

}  // namespace rocksql::hash_join_detail
