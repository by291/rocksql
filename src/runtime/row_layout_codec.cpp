// =============================================================================
// runtime/row_layout_codec.cpp — RowLayout Hashing, Packing & Spill Codec
// =============================================================================
//
// Implements:
//   - Canonical 64-bit SplitMix64 + SIMD XXH3 row/batch hashing across all
//     vector and compact-row entrypoints (`HashChunkRow*`, `HashVectorTuple*`,
//     `HashCompactRow*`).
//   - Vector-to-compact packing (`PackVectorTupleToBuffer`) and compact-to-
//     chunk scatter (`WriteCompactRowToChunk*`).
//   - Binary spill row serialization and deserialization (`Serialize*`,
//     `Deserialize*`).
// =============================================================================

#include "runtime/tuple_data_collection.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/base/binary_codec.hpp"
#include "common/base/hash_utils.hpp"
#include "common/types/composite_codec.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/vector/type_traits.hpp"
#include "runtime/tuple_data_internal.hpp"

namespace rocksql {
namespace {

// -----------------------------------------------------------------------------
// Canonical 64-Bit SplitMix64 + SIMD XXH3 Hashing Helpers
// -----------------------------------------------------------------------------
//
// All `RowLayout` hash paths (`HashSingleFixedValue`, `HashChunkRowRange`,
// `HashVectorTuple`, `HashVectorTupleBatch`, `HashVectorTupleBatchUnified`,
// `HashCompactRowRange`, `HashCompactRowCols`) and `MixCompositeValue` funnel
// through these exact helpers so vector-side, compact-row-side, and runtime-
// filter 64-bit hashes remain bit-for-bit identical while providing full 64-bit
// avalanche for SwissTable salt (`hash >> 57`), spill partitioning
// (`(hash >> 32) % P`), and `BlockedBloomFilter`.

constexpr uint64_t kHashInitConstant = RowLayout::kHashInitConstant;
constexpr uint64_t kNullMixTag = RowLayout::kNullMixTag;
constexpr uint64_t kNonNullMixTag = RowLayout::kNonNullMixTag;

[[nodiscard]] inline uint64_t HashInit(uint64_t seed) noexcept {
  return HashInit64(seed);
}

[[nodiscard]] inline uint64_t HashFinalize(uint64_t h, uint64_t seed) noexcept {
  return HashFinalize64(h, seed);
}

inline void MixU64(uint64_t* h, uint64_t v) noexcept {
  HashCombine64(h, v);
}

inline void MixNull(uint64_t* h, size_t col_idx) noexcept {
  MixU64(h, kNullMixTag ^ (static_cast<uint64_t>(col_idx) * kHashInitConstant));
}

inline void MixBytes(uint64_t* h, std::string_view sv) noexcept {
  // Mix exact length first so adjacent column boundaries ("a","bc") vs
  // ("ab","c") can never collide, then fold the SIMD XXH3 byte hash into the
  // rolling 64-bit state.
  MixU64(h, static_cast<uint64_t>(sv.size()));
  if (!sv.empty()) {
    HashCombine64(h, HashRawBytes64(sv.data(), sv.size(), *h));
  }
}

inline void MixJsonb(uint64_t* h, std::string_view binary_jsonb,
                     std::string* scratch) {
  // Encode via MemComparable `EncodeJsonbAsc` so numerically equal JSONB values
  // with distinct display text (e.g., `1` vs `1.0` vs `1e0`) hash identically.
  std::string local_buf;
  std::string* target = (scratch != nullptr) ? scratch : &local_buf;
  target->clear();
  jsonb::EncodeJsonbAsc(binary_jsonb, target);
  MixBytes(h, *target);
}

inline void MixGeometry(uint64_t* h, std::string_view rsg1) noexcept {
  // Hash canonical `(srid, wkb)` strictly (skipping `version_flags` and the
  // 32-byte `BBox2D` header so `-0.0` vs `+0.0` float sign bits can never
  // cause equal geometries to hash differently).
  if (rsg1.size() >= kGeomHeaderBytes) {
    const uint32_t srid = binary_codec::DecodeU32Le(rsg1.data() + 4);
    MixU64(h, static_cast<uint64_t>(srid));
    MixBytes(h, geometry_codec::WkbSlice(rsg1));
  } else {
    MixBytes(h, rsg1);
  }
}

// Generic fixed-width helpers parameterized by `TypeId T` so all comparison,
// equality, hashing, vector I/O, and spill serialization paths share one
// source of truth with zero repeated 17-arm `switch (TypeId)` ladders.

template <TypeId T>
inline void MixNonNullFixed(
    uint64_t* h, typename TypeTraits<T>::VectorStorageType val) noexcept {
  RowLayout::MixNonNullFixedValue<T>(h, val);
}

// Recursively hashes a non-null `ARRAY` or `STRUCT` value using PostgreSQL
// canonical `IS NOT DISTINCT FROM` semantics so `HashVectorTuple` and
// `HashCompactRow` produce bit-for-bit identical 64-bit hashes.
void MixCompositeValue(uint64_t* h, const Value& val,
                       std::string* jsonb_scratch) {
  const std::vector<Value>& items =
      (val.Type().id == TypeId::ARRAY) ? val.GetArray() : val.GetStruct();
  MixU64(h, static_cast<uint64_t>(items.size()));

  for (size_t i = 0; i < items.size(); ++i) {
    const Value& elem = items[i];
    if (elem.IsNull()) {
      MixNull(h, i);
      continue;
    }

    MixU64(h, kNonNullMixTag);
    VisitType(elem.Type().id, [&]<TypeId T>(TypeTag<T>) {
      using Traits = TypeTraits<T>;
      if constexpr (Traits::kIsFixedWidth) {
        MixNonNullFixed<T>(h, Traits::ReadFromValue(elem));
      } else if constexpr (T == TypeId::TEXT || T == TypeId::BYTEA ||
                           T == TypeId::VECTOR || T == TypeId::JSONPATH) {
        MixBytes(h, Traits::ReadFromValue(elem));
      } else if constexpr (T == TypeId::JSONB) {
        MixJsonb(h, elem.GetJsonb(), jsonb_scratch);
      } else if constexpr (T == TypeId::GEOMETRY) {
        MixGeometry(h, elem.GetGeometryBytes());
      } else if constexpr (Traits::kIsComposite) {
        MixCompositeValue(h, elem, jsonb_scratch);
      }
    });
  }
}

// Mixes one non-NULL `Vector` cell at `row_idx` into rolling hash `*h`.
void MixVectorCell(uint64_t* h, const LogicalType& type, const Vector& vec,
                   size_t row_idx, std::string* jsonb_scratch) {
  VisitType(type.id, [&]<TypeId T>(TypeTag<T>) {
    using Traits = TypeTraits<T>;
    if constexpr (Traits::kIsFixedWidth) {
      MixNonNullFixed<T>(h,
                         tuple_data_detail::ReadVectorFixed<T>(vec, row_idx));
    } else if constexpr (T == TypeId::TEXT || T == TypeId::BYTEA ||
                         T == TypeId::VECTOR || T == TypeId::JSONPATH) {
      MixBytes(h, tuple_data_detail::ReadVectorVarLen(vec, row_idx));
    } else if constexpr (T == TypeId::JSONB) {
      MixJsonb(h, tuple_data_detail::ReadVectorVarLen(vec, row_idx),
               jsonb_scratch);
    } else if constexpr (T == TypeId::GEOMETRY) {
      MixGeometry(h, tuple_data_detail::ReadVectorVarLen(vec, row_idx));
    } else if constexpr (Traits::kIsComposite) {
      MixCompositeValue(h, vec.GetValue(row_idx), jsonb_scratch);
    }
  });
}

// Mixes one non-NULL compact row cell at `col` into rolling hash `*h`.
void MixCompactCell(uint64_t* h, const RowLayout& layout, const uint8_t* row,
                    size_t col, std::string* jsonb_scratch) {
  const LogicalType& type = layout.types()[col];
  const uint8_t* cell = row + layout.column_offset(col);
  VisitType(type.id, [&]<TypeId T>(TypeTag<T>) {
    using Traits = TypeTraits<T>;
    if constexpr (Traits::kIsFixedWidth) {
      using StorageT = typename Traits::VectorStorageType;
      MixNonNullFixed<T>(h, tuple_data_detail::ReadPod<StorageT>(cell));
    } else if constexpr (T == TypeId::TEXT || T == TypeId::BYTEA ||
                         T == TypeId::VECTOR || T == TypeId::JSONPATH) {
      MixBytes(h, CompactStringSlot::ReadView(cell));
    } else if constexpr (T == TypeId::JSONB) {
      MixJsonb(h, CompactStringSlot::ReadView(cell), jsonb_scratch);
    } else if constexpr (T == TypeId::GEOMETRY) {
      MixGeometry(h, CompactStringSlot::ReadView(cell));
    } else if constexpr (Traits::kIsComposite) {
      const Value decoded = tuple_data_detail::DecodeCompactComposite(
          type, CompactStringSlot::ReadView(cell));
      MixCompositeValue(h, decoded, jsonb_scratch);
    }
  });
}

// Fused single-pass fast path for single-column fixed-width `FLAT && all_valid`
// keys: precomputes `pre_mix` (`HashInit64(seed)` + `kNonNullMixTag`) once and
// executes ONE sequential pass over `data[0..count-1]` and `out_hashes[0..count-1]`
// with zero `sel[r]` indirection (cutting memory passes over `out_hashes` from
// 3 to 1 while staying bit-for-bit identical to `HashSingleFixedValue<T>`).
[[nodiscard]] bool TryHashSingleFixedFlatBatch(TypeId tid,
                                               const UnifiedVectorFormat& fmt,
                                               size_t count, uint64_t seed,
                                               uint64_t* out_hashes) noexcept {
  if (tid == TypeId::SQL_NULL || tid == TypeId::INVALID ||
      fmt.type.id == TypeId::SQL_NULL || fmt.type.id == TypeId::INVALID ||
      fmt.validity == nullptr || fmt.data == nullptr ||
      fmt.vector_type != VectorType::FLAT || !fmt.all_valid) {
    return false;
  }

  uint64_t pre_mix = HashInit(seed);
  MixU64(&pre_mix, kNonNullMixTag);

  return VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) noexcept {
    using StorageT = typename TypeTraits<T>::VectorStorageType;
    const auto* data = fmt.GetData<StorageT>();
    for (size_t r = 0; r < count; ++r) {
      uint64_t h = pre_mix;
      MixNonNullFixed<T>(&h, data[r]);
      out_hashes[r] = HashFinalize(h, seed);
    }
  });
}

// Mixes a single column `col` (already unpacked into `fmt`) into the rolling
// hash array `out_hashes[0..count-1]`. Branches on `FLAT` layout so contiguous
// columns read `data[r]` directly without `sel[r]` indirection.
void HashColumnIntoBatch(size_t col, TypeId tid, const Vector& vec,
                         const UnifiedVectorFormat& fmt, size_t count,
                         uint64_t* out_hashes, std::string* jsonb_scratch) {
  if (tid == TypeId::SQL_NULL || tid == TypeId::INVALID ||
      fmt.type.id == TypeId::SQL_NULL || fmt.type.id == TypeId::INVALID ||
      fmt.validity == nullptr ||
      (fmt.vector_type == VectorType::CONSTANT && !fmt.all_valid)) {
    const uint64_t null_tag =
        kNullMixTag ^ (static_cast<uint64_t>(col) * kHashInitConstant);
    for (size_t r = 0; r < count; ++r) {
      MixU64(&out_hashes[r], null_tag);
    }
    return;
  }

  const uint32_t* sel = fmt.sel;
  const bool all_valid = fmt.all_valid;
  const bool is_flat = (fmt.vector_type == VectorType::FLAT);

  auto hash_typed_column = [&]<typename ElemT, typename MixFn>(MixFn mix_fn) {
    const auto* data = fmt.GetData<ElemT>();
    if (all_valid) {
      if (is_flat) {
        for (size_t r = 0; r < count; ++r) {
          MixU64(&out_hashes[r], kNonNullMixTag);
          mix_fn(&out_hashes[r], data[r]);
        }
      } else {
        for (size_t r = 0; r < count; ++r) {
          MixU64(&out_hashes[r], kNonNullMixTag);
          mix_fn(&out_hashes[r], data[sel[r]]);
        }
      }
    } else if (is_flat) {
      for (size_t r = 0; r < count; ++r) {
        if (!fmt.IsValid(r)) {
          MixNull(&out_hashes[r], col);
          continue;
        }
        MixU64(&out_hashes[r], kNonNullMixTag);
        mix_fn(&out_hashes[r], data[r]);
      }
    } else {
      for (size_t r = 0; r < count; ++r) {
        const uint32_t phys = sel[r];
        if (!fmt.IsValid(phys)) {
          MixNull(&out_hashes[r], col);
          continue;
        }
        MixU64(&out_hashes[r], kNonNullMixTag);
        mix_fn(&out_hashes[r], data[phys]);
      }
    }
  };

  VisitType(tid, [&]<TypeId T>(TypeTag<T>) {
    using Traits = TypeTraits<T>;
    if constexpr (Traits::kIsFixedWidth) {
      using StorageT = typename Traits::VectorStorageType;
      hash_typed_column.template operator()<StorageT>(
          [](uint64_t* h, const StorageT& v) noexcept {
            MixNonNullFixed<T>(h, v);
          });
    } else if constexpr (T == TypeId::TEXT || T == TypeId::BYTEA ||
                         T == TypeId::VECTOR || T == TypeId::JSONPATH) {
      hash_typed_column.template operator()<std::string_view>(
          [](uint64_t* h, std::string_view sv) noexcept { MixBytes(h, sv); });
    } else if constexpr (T == TypeId::JSONB) {
      hash_typed_column.template operator()<std::string_view>(
          [jsonb_scratch](uint64_t* h, std::string_view sv) {
            MixJsonb(h, sv, jsonb_scratch);
          });
    } else if constexpr (T == TypeId::GEOMETRY) {
      hash_typed_column.template operator()<std::string_view>(
          [](uint64_t* h, std::string_view sv) noexcept {
            MixGeometry(h, sv);
          });
    } else if constexpr (Traits::kIsComposite) {
      // Composite `GetValue` expects the *logical* row index `r` (not `phys`)
      // so `DICTIONARY`-sliced `ARRAY`/`STRUCT` vectors apply `sel_` once.
      for (size_t r = 0; r < count; ++r) {
        if (!fmt.IsValid(sel[r])) {
          MixNull(&out_hashes[r], col);
          continue;
        }
        MixU64(&out_hashes[r], kNonNullMixTag);
        MixCompositeValue(&out_hashes[r], vec.GetValue(r), jsonb_scratch);
      }
    }
  });
}

}  // namespace

namespace tuple_data_detail {

// Writes a single raw fixed-width or varlen value from `src` into a `Vector`
// at `dst_row`.
void WriteCompactCellToVector(const RowLayout& layout, const uint8_t* row,
                              size_t col, Vector* dst_vec, size_t dst_row) {
  if (RowLayout::IsNull(row, col)) {
    dst_vec->SetNull(dst_row);
    return;
  }

  const LogicalType& col_type = layout.types()[col];
  const uint8_t* cell = row + layout.column_offset(col);

  if (VisitFixedType(col_type.id, [&]<TypeId T>(TypeTag<T>) {
        using StorageT = typename TypeTraits<T>::VectorStorageType;
        tuple_data_detail::WriteVectorFixed<T>(
            dst_vec, dst_row, tuple_data_detail::ReadPod<StorageT>(cell));
      })) {
    return;
  }

  if (col_type.IsVarLenBytes()) {
    const std::string_view sv = CompactStringSlot::ReadView(cell);
    auto* data = dst_vec->GetData<std::string_view>();
    const size_t phys = dst_vec->PhysicalIndex(dst_row);
    data[phys] = dst_vec->AddString(sv);
    dst_vec->validity().SetValid(phys);
    return;
  }

  if (col_type.IsComposite()) {
    const Value decoded = tuple_data_detail::DecodeCompactComposite(
        col_type, CompactStringSlot::ReadView(cell));
    dst_vec->SetValue(dst_row, decoded);
    return;
  }

  dst_vec->SetNull(dst_row);
}

}  // namespace tuple_data_detail

// =============================================================================
// Vector Packing, Chunk Transfer & Row Hashing
// =============================================================================

void RowLayout::PackVectorTupleToBuffer(std::span<const Vector> vecs,
                                        size_t row_idx, RowBuffer* dst) const {
  assert(dst != nullptr);
  assert(vecs.size() == types_.size());

  dst->fixed_slot.assign(row_width_, 0);
  dst->varlen_arena.clear();

  // Pass 1: measure total out-of-line varlen bytes so `varlen_arena` allocates
  // once without reallocation invalidating `CompactStringSlot` pointers.
  size_t total_varlen_bytes = 0;
  std::vector<std::string> composite_bufs;
  if (has_varlen_) {
    for (size_t c = 0; c < types_.size(); ++c) {
      if (!types_[c].UsesCompactSlot() || vecs[c].IsNull(row_idx)) {
        continue;
      }
      size_t sz = 0;
      if (types_[c].IsComposite()) {
        if (composite_bufs.empty()) {
          composite_bufs.resize(types_.size());
        }
        EncodeCompositeCell(vecs[c].GetValue(row_idx), &composite_bufs[c]);
        sz = composite_bufs[c].size();
      } else {
        const std::string_view sv =
            tuple_data_detail::ReadVectorVarLen(vecs[c], row_idx);
        sz = sv.size();
      }
      if (sz > CompactStringSlot::kInlineMaxBytes) {
        total_varlen_bytes += sz;
      }
    }
    if (total_varlen_bytes > 0) {
      dst->varlen_arena.resize(total_varlen_bytes);
    }
  }

  // Pass 2: populate null bitmap, fixed-width cells, and inline/out-of-line
  // varlen/composite slots.
  uint8_t* row = dst->fixed_slot.data();
  size_t arena_offset = 0;

  for (size_t c = 0; c < types_.size(); ++c) {
    const TypeId tid = types_[c].id;
    const Vector& vec = vecs[c];
    if (tid == TypeId::SQL_NULL || vec.IsNull(row_idx)) {
      SetNull(row, c);
      continue;
    }

    uint8_t* cell = row + col_offsets_[c];
    if (VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
          using StorageT = typename TypeTraits<T>::VectorStorageType;
          StorageT val = tuple_data_detail::ReadVectorFixed<T>(vec, row_idx);
          if constexpr (T == TypeId::BOOLEAN) {
            val = (val != 0) ? uint8_t{1} : uint8_t{0};
          }
          tuple_data_detail::WritePod<StorageT>(cell, val);
        })) {
      continue;
    }

    if (types_[c].UsesCompactSlot()) {
      const std::string_view sv =
          types_[c].IsComposite()
              ? std::string_view(composite_bufs[c])
              : tuple_data_detail::ReadVectorVarLen(vec, row_idx);
      if (sv.size() <= CompactStringSlot::kInlineMaxBytes) {
        CompactStringSlot::WriteInline(cell, sv);
      } else {
        char* heap_dst = dst->varlen_arena.data() + arena_offset;
        std::memcpy(heap_dst, sv.data(), sv.size());
        CompactStringSlot::WriteOutOfLine(cell, sv, heap_dst);
        arena_offset += sv.size();
      }
    }
  }

  dst->valid = true;
}

uint64_t RowLayout::HashChunkRow(const DataChunk& chunk, size_t row_idx,
                                 uint64_t seed,
                                 std::string* jsonb_scratch) const {
  return HashChunkRowRange(chunk, row_idx, 0, types_.size(), seed,
                           jsonb_scratch);
}

uint64_t RowLayout::HashChunkRowRange(const DataChunk& chunk, size_t row_idx,
                                      size_t start_col, size_t col_count,
                                      uint64_t seed,
                                      std::string* jsonb_scratch) const {
  uint64_t h = HashInit(seed);

  for (size_t i = 0; i < col_count; ++i) {
    const size_t col = start_col + i;
    const Vector& vec = chunk.data(col);

    if (types_[col].id == TypeId::SQL_NULL || vec.IsNull(row_idx)) {
      MixNull(&h, i);
      continue;
    }

    MixU64(&h, kNonNullMixTag);
    MixVectorCell(&h, types_[col], vec, row_idx, jsonb_scratch);
  }

  return HashFinalize(h, seed);
}

uint64_t RowLayout::HashVectorTuple(std::span<const Vector> vecs,
                                    size_t row_idx, uint64_t seed,
                                    std::string* jsonb_scratch) const {
  assert(vecs.size() <= types_.size());
  uint64_t h = HashInit(seed);

  for (size_t i = 0; i < vecs.size(); ++i) {
    const Vector& vec = vecs[i];
    if (types_[i].id == TypeId::SQL_NULL || vec.IsNull(row_idx)) {
      MixNull(&h, i);
      continue;
    }

    MixU64(&h, kNonNullMixTag);
    MixVectorCell(&h, types_[i], vec, row_idx, jsonb_scratch);
  }

  return HashFinalize(h, seed);
}

uint64_t RowLayout::HashVectorTuple(std::span<const Vector* const> vecs,
                                    size_t row_idx, uint64_t seed,
                                    std::string* jsonb_scratch) const {
  assert(vecs.size() <= types_.size());
  uint64_t h = HashInit(seed);

  for (size_t i = 0; i < vecs.size(); ++i) {
    const Vector* vec = vecs[i];
    if (vec == nullptr || types_[i].id == TypeId::SQL_NULL ||
        vec->IsNull(row_idx)) {
      MixNull(&h, i);
      continue;
    }

    MixU64(&h, kNonNullMixTag);
    MixVectorCell(&h, types_[i], *vec, row_idx, jsonb_scratch);
  }

  return HashFinalize(h, seed);
}

void RowLayout::HashVectorTupleBatch(std::span<const Vector> vecs, size_t count,
                                     uint64_t seed, uint64_t* out_hashes,
                                     std::string* jsonb_scratch,
                                     UnifiedVectorFormat* fmt_scratch) const {
  assert(vecs.size() <= types_.size());
  if (count == 0) {
    return;
  }

  assert(out_hashes != nullptr);

  UnifiedVectorFormat local_fmt;
  UnifiedVectorFormat* fmt =
      (fmt_scratch != nullptr) ? fmt_scratch : &local_fmt;

  // Single-column fast path: unpack column 0 before initializing `out_hashes`
  // so `FLAT && all_valid` fixed-width keys complete in ONE pass.
  if (vecs.size() == 1) {
    const Vector& vec = vecs[0];
    const TypeId tid = types_[0].id;
    if (tid == TypeId::SQL_NULL || vec.type().id == TypeId::SQL_NULL ||
        (vec.vector_type() == VectorType::CONSTANT && vec.IsNull(0))) {
      uint64_t h = HashInit(seed);
      MixNull(&h, 0);
      h = HashFinalize(h, seed);
      std::fill_n(out_hashes, count, h);
      return;
    }

    vec.ToUnifiedFormat(count, fmt);
    if (TryHashSingleFixedFlatBatch(tid, *fmt, count, seed, out_hashes)) {
      return;
    }

    const uint64_t init_hash = HashInit(seed);
    std::fill_n(out_hashes, count, init_hash);
    HashColumnIntoBatch(0, tid, vec, *fmt, count, out_hashes, jsonb_scratch);
    for (size_t r = 0; r < count; ++r) {
      out_hashes[r] = HashFinalize(out_hashes[r], seed);
    }
    return;
  }

  // Step 1: Seed every row's rolling hash state identically to
  // `HashVectorTuple` / `HashCompactRowRange`.
  const uint64_t init_hash = HashInit(seed);
  for (size_t r = 0; r < count; ++r) {
    out_hashes[r] = init_hash;
  }

  // Step 2: Column-major hash mixing. Hoisting `ToUnifiedFormat` and `TypeId`
  // dispatch outside the row loop eliminates per-row `std::variant` visits and
  // layout branches while staying bit-for-bit identical to `HashVectorTuple`.
  for (size_t col = 0; col < vecs.size(); ++col) {
    const Vector& vec = vecs[col];
    const TypeId tid = types_[col].id;

    // Fast path for unconditionally NULL columns (`SQL_NULL` type or broadcast
    // `CONSTANT` NULL): skip `ToUnifiedFormat` and mix the exact column null
    // tag across all rows in a tight auto-vectorizable loop.
    if (tid == TypeId::SQL_NULL || vec.type().id == TypeId::SQL_NULL ||
        (vec.vector_type() == VectorType::CONSTANT && vec.IsNull(0))) {
      const uint64_t null_tag =
          kNullMixTag ^ (static_cast<uint64_t>(col) * kHashInitConstant);
      for (size_t r = 0; r < count; ++r) {
        MixU64(&out_hashes[r], null_tag);
      }
      continue;
    }

    vec.ToUnifiedFormat(count, fmt);
    HashColumnIntoBatch(col, tid, vec, *fmt, count, out_hashes, jsonb_scratch);
  }

  // Step 3: Final avalanche pass matching `HashVectorTuple`.
  for (size_t r = 0; r < count; ++r) {
    out_hashes[r] = HashFinalize(out_hashes[r], seed);
  }
}

void RowLayout::HashVectorTupleBatchUnified(
    std::span<const Vector> vecs, std::span<const UnifiedVectorFormat> fmts,
    size_t count, uint64_t seed, uint64_t* out_hashes,
    std::string* jsonb_scratch) const {
  assert(vecs.size() <= types_.size());
  assert(fmts.size() == vecs.size());
  if (count == 0) {
    return;
  }

  assert(out_hashes != nullptr);

  if (vecs.size() == 1 && TryHashSingleFixedFlatBatch(
                              types_[0].id, fmts[0], count, seed, out_hashes)) {
    return;
  }

  const uint64_t init_hash = HashInit(seed);
  for (size_t r = 0; r < count; ++r) {
    out_hashes[r] = init_hash;
  }

  for (size_t col = 0; col < vecs.size(); ++col) {
    HashColumnIntoBatch(col, types_[col].id, vecs[col], fmts[col], count,
                        out_hashes, jsonb_scratch);
  }

  for (size_t r = 0; r < count; ++r) {
    out_hashes[r] = HashFinalize(out_hashes[r], seed);
  }
}

uint64_t RowLayout::HashCompactRow(const uint8_t* row, uint64_t seed,
                                   std::string* jsonb_scratch) const {
  return HashCompactRowRange(row, 0, types_.size(), seed, jsonb_scratch);
}

uint64_t RowLayout::HashCompactRowRange(const uint8_t* row, size_t start_col,
                                        size_t col_count, uint64_t seed,
                                        std::string* jsonb_scratch) const {
  uint64_t h = HashInit(seed);

  for (size_t i = 0; i < col_count; ++i) {
    const size_t col = start_col + i;

    if (types_[col].id == TypeId::SQL_NULL || IsNull(row, col)) {
      MixNull(&h, i);
      continue;
    }

    MixU64(&h, kNonNullMixTag);
    MixCompactCell(&h, *this, row, col, jsonb_scratch);
  }

  return HashFinalize(h, seed);
}

uint64_t RowLayout::HashCompactRowCols(const uint8_t* row,
                                       std::span<const size_t> col_indices,
                                       uint64_t seed,
                                       std::string* jsonb_scratch) const {
  uint64_t h = HashInit(seed);

  for (size_t i = 0; i < col_indices.size(); ++i) {
    const size_t col = col_indices[i];

    if (types_[col].id == TypeId::SQL_NULL || IsNull(row, col)) {
      MixNull(&h, i);
      continue;
    }

    MixU64(&h, kNonNullMixTag);
    MixCompactCell(&h, *this, row, col, jsonb_scratch);
  }

  return HashFinalize(h, seed);
}

// =============================================================================
// Chunk Materialization & Binary Spill Serialization
// =============================================================================

void RowLayout::WriteCompactRowToChunk(const uint8_t* row, size_t col_offset,
                                       size_t col_count, DataChunk* dst,
                                       size_t dst_row) const {
  WriteCompactRowToChunkAt(row, col_offset, col_count, dst, dst_row, 0);
}

void RowLayout::WriteCompactRowToChunkAt(const uint8_t* row,
                                         size_t src_col_offset,
                                         size_t col_count, DataChunk* dst,
                                         size_t dst_row,
                                         size_t dst_col_offset) const {
  assert(dst != nullptr);
  assert(src_col_offset + col_count <= types_.size());
  assert(dst_col_offset + col_count <= dst->column_count());

  for (size_t i = 0; i < col_count; ++i) {
    tuple_data_detail::WriteCompactCellToVector(*this, row, src_col_offset + i,
                                                &dst->data(dst_col_offset + i),
                                                dst_row);
  }
}

Status RowLayout::SerializeRow(const uint8_t* row, std::string* out) const {
  assert(out != nullptr);
  out->clear();

  if (bitmap_bytes_ > 0) {
    out->append(reinterpret_cast<const char*>(row), bitmap_bytes_);
  }

  for (size_t c = 0; c < types_.size(); ++c) {
    if (types_[c].id == TypeId::SQL_NULL || IsNull(row, c)) {
      continue;
    }

    const TypeId tid = types_[c].id;
    if (types_[c].UsesCompactSlot()) {
      const std::string_view sv = GetStringView(row, c);
      if (sv.size() > std::numeric_limits<uint32_t>::max()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "spill column value exceeds uint32 length limit");
      }
      tuple_data_detail::AppendU32Le(static_cast<uint32_t>(sv.size()), out);
      if (!sv.empty()) {
        out->append(sv.data(), sv.size());
      }
    } else {
      const size_t sz = FixedColumnSize(tid);
      if (sz > 0) {
        out->append(reinterpret_cast<const char*>(row + col_offsets_[c]), sz);
      }
    }
  }

  return Status::Ok();
}

Status RowLayout::SerializeChunkRow(const DataChunk& chunk, size_t row_idx,
                                    std::string* out) const {
  return SerializeVectorTuple(chunk.columns(), row_idx, out);
}

Status RowLayout::SerializeVectorTuple(std::span<const Vector> vecs,
                                       size_t row_idx, std::string* out) const {
  assert(out != nullptr);
  assert(vecs.size() == types_.size());
  out->clear();

  if (bitmap_bytes_ > 0) {
    out->assign(bitmap_bytes_, '\0');
    auto* bitmap = reinterpret_cast<uint8_t*>(out->data());
    for (size_t c = 0; c < types_.size(); ++c) {
      if (types_[c].id == TypeId::SQL_NULL || vecs[c].IsNull(row_idx)) {
        SetNull(bitmap, c);
      }
    }
  }

  for (size_t c = 0; c < types_.size(); ++c) {
    const TypeId tid = types_[c].id;
    const Vector& vec = vecs[c];
    if (tid == TypeId::SQL_NULL || vec.IsNull(row_idx)) {
      continue;
    }

    if (VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
          using StorageT = typename TypeTraits<T>::VectorStorageType;
          StorageT v = tuple_data_detail::ReadVectorFixed<T>(vec, row_idx);
          if constexpr (T == TypeId::BOOLEAN) {
            v = (v != 0) ? uint8_t{1} : uint8_t{0};
          }
          out->append(reinterpret_cast<const char*>(&v), sizeof(v));
        })) {
      continue;
    }

    if (types_[c].UsesCompactSlot()) {
      std::string composite_buf;
      std::string_view sv;
      if (types_[c].IsComposite()) {
        EncodeCompositeCell(vec.GetValue(row_idx), &composite_buf);
        sv = composite_buf;
      } else {
        sv = tuple_data_detail::ReadVectorVarLen(vec, row_idx);
      }
      if (sv.size() > std::numeric_limits<uint32_t>::max()) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "spill column value exceeds uint32 length limit");
      }
      tuple_data_detail::AppendU32Le(static_cast<uint32_t>(sv.size()), out);
      if (!sv.empty()) {
        out->append(sv.data(), sv.size());
      }
    }
  }

  return Status::Ok();
}

Status RowLayout::DeserializeRowToBuffer(std::string_view bytes,
                                         RowBuffer* dst) const {
  assert(dst != nullptr);
  dst->valid = false;

  if (bytes.size() < bitmap_bytes_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupt spill row: truncated null bitmap");
  }

  const auto* base = reinterpret_cast<const uint8_t*>(bytes.data());

  // Pass 1: validate record bounds and compute total out-of-line varlen bytes
  // so `dst->varlen_arena` is resized ONCE before any `const char*` pointers
  // are written into `dst->fixed_slot`.
  size_t pos = bitmap_bytes_;
  size_t total_out_of_line = 0;

  for (size_t c = 0; c < types_.size(); ++c) {
    const TypeId tid = types_[c].id;
    if (tid == TypeId::SQL_NULL || IsNull(base, c)) {
      continue;
    }

    if (types_[c].UsesCompactSlot()) {
      if (bytes.size() - pos < 4) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt spill row: truncated varlen header");
      }
      const uint32_t len = tuple_data_detail::ReadU32Le(base + pos);
      pos += 4;
      if (bytes.size() - pos < len) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt spill row: truncated varlen payload");
      }
      if (len > CompactStringSlot::kInlineMaxBytes) {
        total_out_of_line += len;
      }
      pos += len;
    } else {
      const size_t sz = FixedColumnSize(tid);
      if (bytes.size() - pos < sz) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt spill row: truncated fixed column");
      }
      pos += sz;
    }
  }

  if (pos != bytes.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupt spill row: trailing unread bytes");
  }

  // Pass 2: materialize fixed slot + pre-sized varlen arena.
  dst->fixed_slot.assign(row_width_, 0);
  dst->varlen_arena.resize(total_out_of_line);

  uint8_t* slot_base = dst->fixed_slot.data();
  if (bitmap_bytes_ > 0) {
    std::memcpy(slot_base, base, bitmap_bytes_);
  }

  pos = bitmap_bytes_;
  size_t arena_pos = 0;

  for (size_t c = 0; c < types_.size(); ++c) {
    const TypeId tid = types_[c].id;
    if (tid == TypeId::SQL_NULL) {
      SetNull(slot_base, c);
      continue;
    }
    if (IsNull(slot_base, c)) {
      continue;
    }

    if (types_[c].UsesCompactSlot()) {
      const uint32_t len = tuple_data_detail::ReadU32Le(base + pos);
      pos += 4;
      const std::string_view sv(reinterpret_cast<const char*>(base + pos), len);
      pos += len;

      uint8_t* col_dst = slot_base + col_offsets_[c];
      if (len <= CompactStringSlot::kInlineMaxBytes) {
        CompactStringSlot::WriteInline(col_dst, sv);
      } else {
        char* heap_dst = dst->varlen_arena.data() + arena_pos;
        std::memcpy(heap_dst, sv.data(), len);
        arena_pos += len;
        CompactStringSlot::WriteOutOfLine(col_dst, sv, heap_dst);
      }
    } else {
      const size_t sz = FixedColumnSize(tid);
      if (sz > 0) {
        std::memcpy(slot_base + col_offsets_[c], base + pos, sz);
        pos += sz;
      }
    }
  }

  dst->valid = true;
  return Status::Ok();
}

Status RowLayout::DeserializeRowToChunk(std::string_view bytes,
                                        size_t col_offset, size_t col_count,
                                        DataChunk* dst, size_t dst_row) const {
  return DeserializeRowToChunkAt(bytes, col_offset, col_count, dst, dst_row, 0);
}

Status RowLayout::DeserializeRowToChunkAt(std::string_view bytes,
                                          size_t src_col_offset,
                                          size_t col_count, DataChunk* dst,
                                          size_t dst_row,
                                          size_t dst_col_offset) const {
  assert(dst != nullptr);
  assert(src_col_offset + col_count <= types_.size());
  assert(dst_col_offset + col_count <= dst->column_count());

  if (bytes.size() < bitmap_bytes_) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupt spill row: truncated null bitmap");
  }

  const auto* base = reinterpret_cast<const uint8_t*>(bytes.data());
  size_t pos = bitmap_bytes_;

  for (size_t c = 0; c < types_.size(); ++c) {
    const bool in_target =
        (c >= src_col_offset && c < src_col_offset + col_count);
    const TypeId tid = types_[c].id;

    if (tid == TypeId::SQL_NULL || IsNull(base, c)) {
      if (in_target) {
        const size_t out_c = dst_col_offset + (c - src_col_offset);
        dst->data(out_c).SetNull(dst_row);
      }
      continue;
    }

    if (types_[c].UsesCompactSlot()) {
      if (bytes.size() - pos < 4) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt spill row: truncated varlen header");
      }
      const uint32_t len = tuple_data_detail::ReadU32Le(base + pos);
      pos += 4;
      if (bytes.size() - pos < len) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt spill row: truncated varlen payload");
      }

      if (in_target) {
        const size_t out_c = dst_col_offset + (c - src_col_offset);
        const std::string_view sv(reinterpret_cast<const char*>(base + pos),
                                  len);
        if (tid == TypeId::TEXT) {
          dst->data(out_c).SetText(dst_row, sv);
        } else if (tid == TypeId::BYTEA) {
          dst->data(out_c).SetBytea(dst_row, sv);
        } else if (tid == TypeId::JSONB) {
          dst->data(out_c).SetJsonb(dst_row, sv);
        } else if (tid == TypeId::JSONPATH) {
          dst->data(out_c).SetJsonpath(dst_row, sv);
        } else if (tid == TypeId::VECTOR) {
          dst->data(out_c).SetVectorBytes(dst_row, sv);
        } else if (tid == TypeId::GEOMETRY) {
          dst->data(out_c).SetGeometryBytes(dst_row, sv);
        } else {
          auto decoded = DecodeCompositeCell(types_[c], sv);
          if (!decoded.ok()) {
            return decoded.status();
          }
          dst->data(out_c).SetValue(dst_row, decoded.value());
        }
      }
      pos += len;
      continue;
    }

    const size_t sz = FixedColumnSize(tid);
    if (bytes.size() - pos < sz) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "corrupt spill row: truncated fixed column");
    }

    if (in_target) {
      const size_t out_c = dst_col_offset + (c - src_col_offset);
      const uint8_t* ptr = base + pos;
      VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
        using StorageT = typename TypeTraits<T>::VectorStorageType;
        tuple_data_detail::WriteVectorFixed<T>(
            &dst->data(out_c), dst_row,
            tuple_data_detail::ReadPod<StorageT>(ptr));
      });
    }

    pos += sz;
  }

  if (pos != bytes.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupt spill row: trailing unread bytes");
  }

  return Status::Ok();
}

// =============================================================================
// TupleDataCollection
// =============================================================================

}  // namespace rocksql
