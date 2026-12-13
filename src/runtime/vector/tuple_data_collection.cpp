// =============================================================================
// runtime/vector/tuple_data_collection.cpp — Compact Row Layout & Block Tuple Store
// =============================================================================

#include "runtime/vector/tuple_data_collection.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
#include <utility>

#include "common/types/composite_codec.hpp"
#include "common/base/hash_utils.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/value_compare.hpp"
#include "runtime/vector/type_traits.hpp"

namespace rocksql {
namespace {

// Rounds `value` up to a multiple of `alignment` (power of two).
[[nodiscard]] constexpr size_t AlignUp(size_t value, size_t alignment) noexcept {
  return (value + (alignment - 1)) & ~(alignment - 1);
}

// Strict-aliasing and unaligned-access safe POD readers/writers.
template <typename T>
[[nodiscard]] inline T ReadPod(const uint8_t* ptr) noexcept {
  T value;
  std::memcpy(&value, ptr, sizeof(T));
  return value;
}

template <typename T>
inline void WritePod(uint8_t* ptr, const T& value) noexcept {
  std::memcpy(ptr, &value, sizeof(T));
}

// Encodes/decodes little-endian `uint32_t` for binary spill serialization.
inline void AppendU32Le(uint32_t value, std::string* out) {
  char buf[4];
  buf[0] = static_cast<char>(value & 0xFFU);
  buf[1] = static_cast<char>((value >> 8) & 0xFFU);
  buf[2] = static_cast<char>((value >> 16) & 0xFFU);
  buf[3] = static_cast<char>((value >> 24) & 0xFFU);
  out->append(buf, sizeof(buf));
}

[[nodiscard]] inline uint32_t ReadU32Le(const uint8_t* src) noexcept {
  return static_cast<uint32_t>(src[0]) |
         (static_cast<uint32_t>(src[1]) << 8) |
         (static_cast<uint32_t>(src[2]) << 16) |
         (static_cast<uint32_t>(src[3]) << 24);
}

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

inline void MixU64(uint64_t* h, uint64_t v) noexcept { HashCombine64(h, v); }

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

// Generic fixed-width helpers parameterized by `TypeId T` so all comparison,
// equality, hashing, vector I/O, and spill serialization paths share one
// source of truth with zero repeated 17-arm `switch (TypeId)` ladders.

template <TypeId T>
inline void MixNonNullFixed(
    uint64_t* h, typename TypeTraits<T>::VectorStorageType val) noexcept {
  RowLayout::MixNonNullFixedValue<T>(h, val);
}

template <TypeId T>
[[nodiscard]] inline int CompareNonNullFixed(
    typename TypeTraits<T>::VectorStorageType a,
    typename TypeTraits<T>::VectorStorageType b) noexcept {
  if constexpr (T == TypeId::BOOLEAN) {
    const bool ba = (a != 0);
    const bool bb = (b != 0);
    return (ba < bb) ? -1 : ((ba > bb) ? 1 : 0);
  } else if constexpr (T == TypeId::FLOAT8) {
    return CompareFloat8Pg(a, b);
  } else if constexpr (T == TypeId::INTERVAL) {
    return ComparePgInterval(a, b);
  } else if constexpr (T == TypeId::UUID) {
    return ComparePgUuid(a, b);
  } else {
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
  }
}

template <TypeId T>
[[nodiscard]] inline bool EqualNonNullFixed(
    typename TypeTraits<T>::VectorStorageType a,
    typename TypeTraits<T>::VectorStorageType b) noexcept {
  if constexpr (T == TypeId::BOOLEAN) {
    return (a != 0) == (b != 0);
  } else if constexpr (T == TypeId::FLOAT8) {
    return CompareFloat8Pg(a, b) == 0;
  } else if constexpr (T == TypeId::INTERVAL) {
    return ComparePgInterval(a, b) == 0;
  } else {
    return a == b;
  }
}

template <TypeId T>
[[nodiscard]] inline typename TypeTraits<T>::VectorStorageType ReadVectorFixed(
    const Vector& vec, size_t row_idx) noexcept {
  using StorageT = typename TypeTraits<T>::VectorStorageType;
  return vec.GetData<StorageT>()[vec.PhysicalIndex(row_idx)];
}

template <TypeId T>
inline void WriteVectorFixed(
    Vector* dst_vec, size_t dst_row,
    typename TypeTraits<T>::VectorStorageType val) {
  using StorageT = typename TypeTraits<T>::VectorStorageType;
  if constexpr (T == TypeId::BOOLEAN) {
    dst_vec->SetBool(dst_row, val != 0);
  } else {
    StorageT* data = dst_vec->GetData<StorageT>();
    const size_t phys = dst_vec->PhysicalIndex(dst_row);
    data[phys] = val;
    dst_vec->validity().SetValid(phys);
  }
}

[[nodiscard]] inline std::string_view ReadVectorVarLen(
    const Vector& vec, size_t row_idx) noexcept {
  return vec.GetData<std::string_view>()[vec.PhysicalIndex(row_idx)];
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
      } else if constexpr (T == TypeId::TEXT || T == TypeId::BYTEA) {
        MixBytes(h, Traits::ReadFromValue(elem));
      } else if constexpr (T == TypeId::JSONB) {
        MixJsonb(h, elem.GetJsonb(), jsonb_scratch);
      } else if constexpr (Traits::kIsComposite) {
        MixCompositeValue(h, elem, jsonb_scratch);
      }
    });
  }
}

[[nodiscard]] Value DecodeCompactComposite(const LogicalType& type,
                                           std::string_view bytes) {
  auto res = DecodeCompositeCell(type, bytes);
  assert(res.ok() && "Corrupt composite cell in compact row");
  return res.ok() ? std::move(res).value() : Value::Null(type);
}

// Mixes one non-NULL `Vector` cell at `row_idx` into rolling hash `*h`.
void MixVectorCell(uint64_t* h, const LogicalType& type, const Vector& vec,
                   size_t row_idx, std::string* jsonb_scratch) {
  VisitType(type.id, [&]<TypeId T>(TypeTag<T>) {
    using Traits = TypeTraits<T>;
    if constexpr (Traits::kIsFixedWidth) {
      MixNonNullFixed<T>(h, ReadVectorFixed<T>(vec, row_idx));
    } else if constexpr (T == TypeId::TEXT || T == TypeId::BYTEA) {
      MixBytes(h, ReadVectorVarLen(vec, row_idx));
    } else if constexpr (T == TypeId::JSONB) {
      MixJsonb(h, ReadVectorVarLen(vec, row_idx), jsonb_scratch);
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
      MixNonNullFixed<T>(h, ReadPod<StorageT>(cell));
    } else if constexpr (T == TypeId::TEXT || T == TypeId::BYTEA) {
      MixBytes(h, CompactStringSlot::ReadView(cell));
    } else if constexpr (T == TypeId::JSONB) {
      MixJsonb(h, CompactStringSlot::ReadView(cell), jsonb_scratch);
    } else if constexpr (Traits::kIsComposite) {
      const Value decoded =
          DecodeCompactComposite(type, CompactStringSlot::ReadView(cell));
      MixCompositeValue(h, decoded, jsonb_scratch);
    }
  });
}

[[nodiscard]] inline int CompareUnsignedBytes(std::string_view a,
                                              std::string_view b) noexcept {
  const size_t min_len = std::min(a.size(), b.size());
  if (min_len > 0) {
    const int cmp = std::memcmp(a.data(), b.data(), min_len);
    if (cmp != 0) {
      return (cmp < 0) ? -1 : 1;
    }
  }
  return (a.size() < b.size()) ? -1 : ((a.size() > b.size()) ? 1 : 0);
}

// Fused single-pass fast path for single-column fixed-width `FLAT && all_valid`
// keys: precomputes `pre_mix` (`HashInit64(seed)` + `kNonNullMixTag`) once and
// executes ONE sequential pass over `data[0..count-1]` and `out_hashes[0..count-1]`
// with zero `sel[r]` indirection (cutting memory passes over `out_hashes` from
// 3 to 1 while staying bit-for-bit identical to `HashSingleFixedValue<T>`).
[[nodiscard]] bool TryHashSingleFixedFlatBatch(
    TypeId tid, const UnifiedVectorFormat& fmt, size_t count, uint64_t seed,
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
    } else if constexpr (T == TypeId::TEXT || T == TypeId::BYTEA) {
      hash_typed_column.template operator()<std::string_view>(
          [](uint64_t* h, std::string_view sv) noexcept { MixBytes(h, sv); });
    } else if constexpr (T == TypeId::JSONB) {
      hash_typed_column.template operator()<std::string_view>(
          [jsonb_scratch](uint64_t* h, std::string_view sv) {
            MixJsonb(h, sv, jsonb_scratch);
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
        WriteVectorFixed<T>(dst_vec, dst_row, ReadPod<StorageT>(cell));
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
    const Value decoded =
        DecodeCompactComposite(col_type, CompactStringSlot::ReadView(cell));
    dst_vec->SetValue(dst_row, decoded);
    return;
  }

  dst_vec->SetNull(dst_row);
}

}  // namespace

// =============================================================================
// CompactStringSlot
// =============================================================================

void CompactStringSlot::WriteInline(uint8_t* dst,
                                    std::string_view sv) noexcept {
  assert(sv.size() <= kInlineMaxBytes);
  const auto len = static_cast<uint32_t>(sv.size());
  WritePod<uint32_t>(dst, len);

  if (len > 0) {
    std::memcpy(dst + 4, sv.data(), len);
  }

  // Zero-fill unused tail bytes `[4 + len .. 15]` so raw slot bytes stay
  // deterministic and uninitialized padding can never leak or confuse readers.
  const size_t tail_bytes = kSlotBytes - 4 - len;
  if (tail_bytes > 0) {
    std::memset(dst + 4 + len, 0, tail_bytes);
  }
}

void CompactStringSlot::WriteOutOfLine(uint8_t* dst, std::string_view sv,
                                       const char* heap_ptr) noexcept {
  assert(sv.size() > kInlineMaxBytes);
  const auto len = static_cast<uint32_t>(sv.size());
  WritePod<uint32_t>(dst, len);
  std::memcpy(dst + 4, sv.data(), 4);
  WritePod<const char*>(dst + 8, heap_ptr);
}

uint32_t CompactStringSlot::ReadLength(const uint8_t* src) noexcept {
  return ReadPod<uint32_t>(src);
}

std::string_view CompactStringSlot::ReadView(const uint8_t* src) noexcept {
  const uint32_t len = ReadLength(src);
  if (len <= kInlineMaxBytes) {
    return std::string_view(reinterpret_cast<const char*>(src + 4), len);
  }

  const char* ptr = ReadPod<const char*>(src + 8);
  return std::string_view(ptr, len);
}

// =============================================================================
// RowLayout
// =============================================================================

size_t RowLayout::FixedColumnSize(TypeId id) noexcept {
  return VisitType(id, []<TypeId T>(TypeTag<T>) noexcept -> size_t {
    return TypeTraits<T>::kCompactSlotBytes;
  });
}

RowLayout::RowLayout(std::vector<LogicalType> types)
    : types_(std::move(types)) {
  bitmap_bytes_ = (types_.size() + 7) / 8;
  col_offsets_.resize(types_.size(), 0);

  size_t offset = bitmap_bytes_;
  for (size_t c = 0; c < types_.size(); ++c) {
    col_offsets_[c] = offset;
    offset += FixedColumnSize(types_[c].id);
    if (types_[c].UsesCompactSlot()) {
      has_varlen_ = true;
    }
  }

  // Pad every row to an 8-byte multiple (minimum 8 bytes even for 0-column
  // pruned schemas so block addressing math never divides by zero).
  row_width_ = std::max<size_t>(8, AlignUp(offset, 8));
}

bool RowLayout::GetBool(const uint8_t* row, size_t col) const noexcept {
  return row[col_offsets_[col]] != 0;
}

int32_t RowLayout::GetInt4(const uint8_t* row, size_t col) const noexcept {
  return ReadPod<int32_t>(row + col_offsets_[col]);
}

int64_t RowLayout::GetInt8(const uint8_t* row, size_t col) const noexcept {
  return ReadPod<int64_t>(row + col_offsets_[col]);
}

double RowLayout::GetFloat8(const uint8_t* row, size_t col) const noexcept {
  return ReadPod<double>(row + col_offsets_[col]);
}

Int128 RowLayout::GetNumeric(const uint8_t* row, size_t col) const noexcept {
  return ReadPod<Int128>(row + col_offsets_[col]);
}

int32_t RowLayout::GetDate(const uint8_t* row, size_t col) const noexcept {
  return ReadPod<int32_t>(row + col_offsets_[col]);
}

int64_t RowLayout::GetTimestamp(const uint8_t* row, size_t col) const noexcept {
  return ReadPod<int64_t>(row + col_offsets_[col]);
}

int64_t RowLayout::GetTimestampTz(const uint8_t* row,
                                  size_t col) const noexcept {
  return ReadPod<int64_t>(row + col_offsets_[col]);
}

PgInterval RowLayout::GetInterval(const uint8_t* row,
                                  size_t col) const noexcept {
  return ReadPod<PgInterval>(row + col_offsets_[col]);
}

PgUuid RowLayout::GetUuid(const uint8_t* row, size_t col) const noexcept {
  return ReadPod<PgUuid>(row + col_offsets_[col]);
}

std::string_view RowLayout::GetStringView(const uint8_t* row,
                                          size_t col) const noexcept {
  return CompactStringSlot::ReadView(row + col_offsets_[col]);
}

int RowLayout::CompareColumn(const uint8_t* lhs, const uint8_t* rhs, size_t col,
                             bool is_desc, bool nulls_first) const {
  const bool lhs_null = IsNull(lhs, col);
  const bool rhs_null = IsNull(rhs, col);

  // NULL placement is controlled solely by `nulls_first` and is never inverted
  // by `is_desc` (matching PostgreSQL `ORDER BY ... NULLS FIRST/LAST`).
  if (lhs_null && rhs_null) {
    return 0;
  }
  if (lhs_null) {
    return nulls_first ? -1 : 1;
  }
  if (rhs_null) {
    return nulls_first ? 1 : -1;
  }

  int cmp = 0;
  const TypeId tid = types_[col].id;
  const uint8_t* lhs_cell = lhs + col_offsets_[col];
  const uint8_t* rhs_cell = rhs + col_offsets_[col];

  if (VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
        using StorageT = typename TypeTraits<T>::VectorStorageType;
        cmp = CompareNonNullFixed<T>(ReadPod<StorageT>(lhs_cell),
                                     ReadPod<StorageT>(rhs_cell));
      })) {
    return is_desc ? -cmp : cmp;
  }

  if (tid == TypeId::TEXT || tid == TypeId::BYTEA) {
    const uint32_t lhs_len = CompactStringSlot::ReadLength(lhs_cell);
    const uint32_t rhs_len = CompactStringSlot::ReadLength(rhs_cell);

    // Fast-path 4-byte unsigned prefix check using `std::memcmp` (endian-safe)
    // avoids dereferencing out-of-line heap pointers on early mismatches.
    if (lhs_len >= 4 && rhs_len >= 4) {
      const int prefix_cmp = std::memcmp(lhs_cell + 4, rhs_cell + 4, 4);
      if (prefix_cmp != 0) {
        cmp = (prefix_cmp < 0) ? -1 : 1;
        return is_desc ? -cmp : cmp;
      }
    }

    cmp = CompareUnsignedBytes(CompactStringSlot::ReadView(lhs_cell),
                               CompactStringSlot::ReadView(rhs_cell));
  } else if (tid == TypeId::JSONB) {
    // Never short-circuit JSONB on raw byte length or prefix because `1` and
    // `1.0` have distinct raw bytes/lengths yet compare equal.
    cmp = jsonb::CompareBinary(CompactStringSlot::ReadView(lhs_cell),
                               CompactStringSlot::ReadView(rhs_cell));
  } else if (types_[col].IsComposite()) {
    const std::string_view lhs_sv = CompactStringSlot::ReadView(lhs_cell);
    const std::string_view rhs_sv = CompactStringSlot::ReadView(rhs_cell);
    if (lhs_sv != rhs_sv) {
      const Value a = DecodeCompactComposite(types_[col], lhs_sv);
      const Value b = DecodeCompactComposite(types_[col], rhs_sv);
      cmp = CompareNonNullPgValues(a, b);
    }
  }

  return is_desc ? -cmp : cmp;
}

int RowLayout::CompareNonNullCells(const RowLayout& rhs_layout,
                                   const uint8_t* lhs, size_t lhs_col,
                                   const uint8_t* rhs, size_t rhs_col) const {
  const TypeId tid = types_[lhs_col].id;
  const uint8_t* lhs_cell = lhs + col_offsets_[lhs_col];
  const uint8_t* rhs_cell = rhs + rhs_layout.col_offsets_[rhs_col];

  int cmp = 0;
  if (VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
        using StorageT = typename TypeTraits<T>::VectorStorageType;
        cmp = CompareNonNullFixed<T>(ReadPod<StorageT>(lhs_cell),
                                     ReadPod<StorageT>(rhs_cell));
      })) {
    return cmp;
  }

  if (tid == TypeId::TEXT || tid == TypeId::BYTEA) {
    return CompareUnsignedBytes(CompactStringSlot::ReadView(lhs_cell),
                                CompactStringSlot::ReadView(rhs_cell));
  }
  if (tid == TypeId::JSONB) {
    return jsonb::CompareBinary(CompactStringSlot::ReadView(lhs_cell),
                                CompactStringSlot::ReadView(rhs_cell));
  }
  if (types_[lhs_col].IsComposite()) {
    const std::string_view lhs_sv = CompactStringSlot::ReadView(lhs_cell);
    const std::string_view rhs_sv = CompactStringSlot::ReadView(rhs_cell);
    if (lhs_sv == rhs_sv) {
      return 0;
    }
    const Value a = DecodeCompactComposite(types_[lhs_col], lhs_sv);
    const Value b =
        DecodeCompactComposite(rhs_layout.types_[rhs_col], rhs_sv);
    return CompareNonNullPgValues(a, b);
  }
  return 0;
}

int RowLayout::CompareRows(const uint8_t* lhs, const uint8_t* rhs,
                           std::span<const SortOrderSpec> order_specs) const {
  for (size_t c = 0; c < order_specs.size(); ++c) {
    const int cmp = CompareColumn(lhs, rhs, c, order_specs[c].is_desc,
                                  order_specs[c].nulls_first);
    if (cmp != 0) {
      return cmp;
    }
  }
  return 0;
}

SortPrefixPlan RowLayout::BuildSortPrefixPlan(
    std::span<const SortOrderSpec> order_specs) const noexcept {
  SortPrefixPlan plan;
  plan.encoded_cols = 0;
  plan.active_bytes = 0;
  plan.prefix_exact = true;

  const size_t n_cols = std::min(order_specs.size(), types_.size());
  size_t pos = 0;

  for (size_t c = 0; c < n_cols; ++c) {
    const TypeId tid = types_[c].id;

    // Check `SQL_NULL` strictly BEFORE `pos >= 16`: all rows are equal on a
    // `SQL_NULL` key column, so trailing `SQL_NULL` columns consume 0 bytes
    // and never invalidate `prefix_exact`.
    if (tid == TypeId::SQL_NULL || tid == TypeId::INVALID) {
      plan.encoded_cols = c + 1;
      continue;
    }

    if (pos >= SortKeyEntry::kPrefixBytes) {
      plan.prefix_exact = false;
      break;
    }

    const size_t rem = SortKeyEntry::kPrefixBytes - pos;

    switch (tid) {
      case TypeId::BOOLEAN: {
        constexpr size_t kWidth = 2;  // 1B NULL tag + 1B payload
        if (rem >= kWidth) {
          pos += kWidth;
          plan.encoded_cols = c + 1;
        } else {
          // Only 1 byte left: encode NULL tag only and stop.
          pos += 1;
          plan.encoded_cols = c + 1;
          plan.prefix_exact = false;
          c = n_cols;
        }
        break;
      }

      case TypeId::INT4:
      case TypeId::DATE: {
        constexpr size_t kWidth = 5;  // 1B NULL tag + 4B BE32
        if (rem >= kWidth) {
          pos += kWidth;
          plan.encoded_cols = c + 1;
        } else if (rem >= 2) {
          pos = SortKeyEntry::kPrefixBytes;
          plan.encoded_cols = c + 1;
          plan.prefix_exact = false;
          c = n_cols;
        } else {
          plan.prefix_exact = false;
          c = n_cols;
        }
        break;
      }

      case TypeId::INT8:
      case TypeId::TIMESTAMP:
      case TypeId::TIMESTAMPTZ:
      case TypeId::FLOAT8: {
        constexpr size_t kWidth = 9;  // 1B NULL tag + 8B BE64
        if (rem >= kWidth) {
          pos += kWidth;
          plan.encoded_cols = c + 1;
        } else if (rem >= 2) {
          pos = SortKeyEntry::kPrefixBytes;
          plan.encoded_cols = c + 1;
          plan.prefix_exact = false;
          c = n_cols;
        } else {
          plan.prefix_exact = false;
          c = n_cols;
        }
        break;
      }

      case TypeId::NUMERIC:
      case TypeId::INTERVAL:
      case TypeId::UUID:
      case TypeId::TEXT:
      case TypeId::BYTEA: {
        // 16-byte fixed or variable-length keys consume all remaining bytes
        // (`1B NULL tag + (rem - 1) payload prefix bytes`) and always require
        // leaf `CompareRows` tie-breaking when prefixes match.
        if (rem >= 2) {
          pos = SortKeyEntry::kPrefixBytes;
          plan.encoded_cols = c + 1;
        }
        plan.prefix_exact = false;
        c = n_cols;
        break;
      }

      case TypeId::JSONB:
      case TypeId::ARRAY:
      case TypeId::STRUCT: {
        // Semantic ordering cannot be inferred from raw bytes; encode only the
        // 1-byte NULL tag so NULLs partition cleanly in radix pass 0.
        pos += 1;
        plan.encoded_cols = c + 1;
        plan.prefix_exact = false;
        c = n_cols;
        break;
      }

      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        break;
    }
  }

  plan.active_bytes = pos;
  return plan;
}

void RowLayout::EncodeSortPrefix16(
    const uint8_t* row, std::span<const SortOrderSpec> order_specs,
    const SortPrefixPlan& plan,
    uint8_t out_prefix[SortKeyEntry::kPrefixBytes]) const noexcept {
  // Zero-fill all 16 bytes upfront so NULL payload slots, short strings, and
  // inactive trailing bytes `[plan.active_bytes .. 16)` are deterministic.
  std::memset(out_prefix, 0, SortKeyEntry::kPrefixBytes);

  const size_t limit =
      std::min({plan.encoded_cols, order_specs.size(), types_.size()});
  size_t pos = 0;

  auto write_be_bytes = [&](const uint8_t* be_src, size_t payload_bytes,
                            bool is_desc) noexcept {
    if (is_desc) {
      for (size_t i = 0; i < payload_bytes; ++i) {
        out_prefix[pos + i] = static_cast<uint8_t>(be_src[i] ^ 0xFFU);
      }
    } else {
      std::memcpy(out_prefix + pos, be_src, payload_bytes);
    }
    pos += payload_bytes;
  };

  for (size_t c = 0; c < limit; ++c) {
    const TypeId tid = types_[c].id;
    if (tid == TypeId::SQL_NULL || tid == TypeId::INVALID) {
      continue;
    }

    if (pos >= SortKeyEntry::kPrefixBytes) {
      break;
    }

    const bool is_desc = order_specs[c].is_desc;
    const bool nulls_first = order_specs[c].nulls_first;
    const bool is_null = IsNull(row, c);
    const size_t rem = SortKeyEntry::kPrefixBytes - pos;

    // NULL tag is NEVER inverted by `is_desc` (matching PostgreSQL's
    // independent `ASC`/`DESC` and `NULLS FIRST`/`NULLS LAST` semantics).
    out_prefix[pos++] = is_null ? (nulls_first ? uint8_t{0x00} : uint8_t{0x01})
                                : (nulls_first ? uint8_t{0x01} : uint8_t{0x00});
    const size_t rem_payload = rem - 1;

    switch (tid) {
      case TypeId::BOOLEAN: {
        if (rem_payload == 0) {
          break;
        }
        if (!is_null) {
          const uint8_t v = GetBool(row, c) ? uint8_t{0x01} : uint8_t{0x00};
          out_prefix[pos] = is_desc ? static_cast<uint8_t>(v ^ 0xFFU) : v;
        }
        pos += 1;
        break;
      }

      case TypeId::INT4:
      case TypeId::DATE: {
        const size_t take = std::min<size_t>(4, rem_payload);
        if (!is_null) {
          const uint32_t u =
              static_cast<uint32_t>(GetInt4(row, c)) ^ 0x80000000U;
          const uint8_t be[4] = {
              static_cast<uint8_t>((u >> 24) & 0xFFU),
              static_cast<uint8_t>((u >> 16) & 0xFFU),
              static_cast<uint8_t>((u >> 8) & 0xFFU),
              static_cast<uint8_t>(u & 0xFFU),
          };
          write_be_bytes(be, take, is_desc);
        } else {
          pos += take;
        }
        break;
      }

      case TypeId::INT8:
      case TypeId::TIMESTAMP:
      case TypeId::TIMESTAMPTZ: {
        const size_t take = std::min<size_t>(8, rem_payload);
        if (!is_null) {
          const uint64_t u =
              static_cast<uint64_t>(GetInt8(row, c)) ^ 0x8000000000000000ULL;
          const uint8_t be[8] = {
              static_cast<uint8_t>((u >> 56) & 0xFFU),
              static_cast<uint8_t>((u >> 48) & 0xFFU),
              static_cast<uint8_t>((u >> 40) & 0xFFU),
              static_cast<uint8_t>((u >> 32) & 0xFFU),
              static_cast<uint8_t>((u >> 24) & 0xFFU),
              static_cast<uint8_t>((u >> 16) & 0xFFU),
              static_cast<uint8_t>((u >> 8) & 0xFFU),
              static_cast<uint8_t>(u & 0xFFU),
          };
          write_be_bytes(be, take, is_desc);
        } else {
          pos += take;
        }
        break;
      }

      case TypeId::FLOAT8: {
        const size_t take = std::min<size_t>(8, rem_payload);
        if (!is_null) {
          const double d = GetFloat8(row, c);
          uint64_t u = 0;
          if (std::isnan(d)) {
            // PG total order places all NaNs equal and strictly > +Inf.
            u = ~uint64_t{0};
          } else if (d == 0.0) {
            // Normalize -0.0 and +0.0 to the exact same canonical zero key.
            u = uint64_t{1} << 63;
          } else {
            uint64_t bits = 0;
            std::memcpy(&bits, &d, sizeof(bits));
            u = ((bits >> 63) != 0) ? ~bits : (bits ^ (uint64_t{1} << 63));
          }
          const uint8_t be[8] = {
              static_cast<uint8_t>((u >> 56) & 0xFFU),
              static_cast<uint8_t>((u >> 48) & 0xFFU),
              static_cast<uint8_t>((u >> 40) & 0xFFU),
              static_cast<uint8_t>((u >> 32) & 0xFFU),
              static_cast<uint8_t>((u >> 24) & 0xFFU),
              static_cast<uint8_t>((u >> 16) & 0xFFU),
              static_cast<uint8_t>((u >> 8) & 0xFFU),
              static_cast<uint8_t>(u & 0xFFU),
          };
          write_be_bytes(be, take, is_desc);
        } else {
          pos += take;
        }
        break;
      }

      case TypeId::NUMERIC:
      case TypeId::INTERVAL: {
        const size_t take = std::min<size_t>(16, rem_payload);
        if (!is_null) {
          const Int128 signed_v = (tid == TypeId::NUMERIC)
                                      ? GetNumeric(row, c)
                                      : IntervalTotalUsecs(GetInterval(row, c));
          const UInt128 u =
              static_cast<UInt128>(signed_v) ^ (UInt128{1} << 127);
          uint8_t be[16];
          for (size_t i = 0; i < 16; ++i) {
            be[i] = static_cast<uint8_t>((u >> (120 - i * 8)) & 0xFFU);
          }
          write_be_bytes(be, take, is_desc);
        } else {
          pos += take;
        }
        break;
      }

      case TypeId::UUID: {
        const size_t take = std::min<size_t>(16, rem_payload);
        if (!is_null) {
          const PgUuid uuid = GetUuid(row, c);
          write_be_bytes(uuid.bytes.data(), take, is_desc);
        } else {
          pos += take;
        }
        break;
      }

      case TypeId::TEXT:
      case TypeId::BYTEA: {
        // Copy first `min(len, rem_payload)` unsigned bytes; remaining bytes
        // stay zero-padded. For `DESC`, XOR ALL `rem_payload` bytes (including
        // the zero-padded tail, never flipping the NULL tag at `pos - 1`) so
        // `"ab"` strictly precedes `"a"` while preserving embedded `\0` safety.
        if (!is_null && rem_payload > 0) {
          const std::string_view sv = GetStringView(row, c);
          const size_t copy_len = std::min(sv.size(), rem_payload);
          if (copy_len > 0) {
            std::memcpy(out_prefix + pos, sv.data(), copy_len);
          }
          if (is_desc) {
            for (size_t i = 0; i < rem_payload; ++i) {
              out_prefix[pos + i] ^= 0xFFU;
            }
          }
        }
        pos += rem_payload;
        break;
      }

      case TypeId::JSONB:
      case TypeId::ARRAY:
      case TypeId::STRUCT:
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        break;
    }
  }
}

int RowLayout::CompareVectorsToCompactRow(
    std::span<const Vector> key_vecs, size_t row_idx,
    const uint8_t* compact_row,
    std::span<const SortOrderSpec> order_specs, size_t col_offset) const {
  for (size_t c = 0; c < order_specs.size(); ++c) {
    const size_t col = col_offset + c;
    const TypeId tid = types_[col].id;
    const bool lhs_null = (tid == TypeId::SQL_NULL) || key_vecs[c].IsNull(row_idx);
    const bool rhs_null = (tid == TypeId::SQL_NULL) || IsNull(compact_row, col);
    if (lhs_null && rhs_null) {
      continue;
    }
    if (lhs_null != rhs_null) {
      if (order_specs[c].nulls_first) {
        return lhs_null ? -1 : 1;
      }
      return lhs_null ? 1 : -1;
    }

    int cmp = 0;
    const Vector& v = key_vecs[c];
    const uint8_t* rhs_cell = compact_row + col_offsets_[col];

    if (!VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
          using StorageT = typename TypeTraits<T>::VectorStorageType;
          cmp = CompareNonNullFixed<T>(ReadVectorFixed<T>(v, row_idx),
                                       ReadPod<StorageT>(rhs_cell));
        })) {
      if (tid == TypeId::TEXT || tid == TypeId::BYTEA) {
        cmp = CompareUnsignedBytes(ReadVectorVarLen(v, row_idx),
                                   CompactStringSlot::ReadView(rhs_cell));
      } else if (tid == TypeId::JSONB) {
        cmp = jsonb::CompareBinary(ReadVectorVarLen(v, row_idx),
                                   CompactStringSlot::ReadView(rhs_cell));
      } else if (types_[col].IsComposite()) {
        const Value a = v.GetValue(row_idx);
        const Value b =
            DecodeCompactComposite(types_[col],
                                   CompactStringSlot::ReadView(rhs_cell));
        cmp = CompareNonNullPgValues(a, b);
      }
    }

    if (cmp != 0) {
      return order_specs[c].is_desc ? -cmp : cmp;
    }
  }
  return 0;
}

int RowLayout::CompareVectorColumns(const Vector& lhs, size_t lhs_row,
                                    const Vector& rhs, size_t rhs_row,
                                    bool is_desc, bool nulls_first) {
  const TypeId tid = lhs.type().id;
  const bool lhs_null = (tid == TypeId::SQL_NULL) || lhs.IsNull(lhs_row);
  const bool rhs_null = (rhs.type().id == TypeId::SQL_NULL) || rhs.IsNull(rhs_row);
  if (lhs_null && rhs_null) {
    return 0;
  }
  if (lhs_null != rhs_null) {
    if (nulls_first) {
      return lhs_null ? -1 : 1;
    }
    return lhs_null ? 1 : -1;
  }

  int cmp = 0;
  if (!VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
        cmp = CompareNonNullFixed<T>(ReadVectorFixed<T>(lhs, lhs_row),
                                     ReadVectorFixed<T>(rhs, rhs_row));
      })) {
    if (tid == TypeId::TEXT || tid == TypeId::BYTEA) {
      cmp = CompareUnsignedBytes(ReadVectorVarLen(lhs, lhs_row),
                                 ReadVectorVarLen(rhs, rhs_row));
    } else if (tid == TypeId::JSONB) {
      cmp = jsonb::CompareBinary(ReadVectorVarLen(lhs, lhs_row),
                                 ReadVectorVarLen(rhs, rhs_row));
    } else if (tid == TypeId::ARRAY || tid == TypeId::STRUCT) {
      cmp = CompareNonNullPgValues(lhs.GetValue(lhs_row),
                                   rhs.GetValue(rhs_row));
    }
  }

  return is_desc ? -cmp : cmp;
}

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
      const TypeId tid = types_[c].id;
      size_t sz = 0;
      if (types_[c].IsComposite()) {
        if (composite_bufs.empty()) {
          composite_bufs.resize(types_.size());
        }
        EncodeCompositeCell(vecs[c].GetValue(row_idx),
                                      &composite_bufs[c]);
        sz = composite_bufs[c].size();
      } else {
        const std::string_view sv =
            (tid == TypeId::TEXT)
                ? vecs[c].GetText(row_idx)
                : ((tid == TypeId::BYTEA) ? vecs[c].GetBytea(row_idx)
                                          : vecs[c].GetJsonb(row_idx));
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
          StorageT val = ReadVectorFixed<T>(vec, row_idx);
          if constexpr (T == TypeId::BOOLEAN) {
            val = (val != 0) ? uint8_t{1} : uint8_t{0};
          }
          WritePod<StorageT>(cell, val);
        })) {
      continue;
    }

    if (types_[c].UsesCompactSlot()) {
      const std::string_view sv = types_[c].IsComposite()
                                      ? std::string_view(composite_bufs[c])
                                      : ReadVectorVarLen(vec, row_idx);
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
  UnifiedVectorFormat* fmt = (fmt_scratch != nullptr) ? fmt_scratch : &local_fmt;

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

  if (vecs.size() == 1 &&
      TryHashSingleFixedFlatBatch(types_[0].id, fmts[0], count, seed,
                                  out_hashes)) {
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

bool RowLayout::EqualCompactRowToChunk(const uint8_t* compact_row,
                                       const DataChunk& chunk,
                                       size_t chunk_row) const {
  return EqualCompactRowRangeToVectors(compact_row, 0, chunk.columns(),
                                       chunk_row);
}

bool RowLayout::EqualCompactRowRangeToVectors(const uint8_t* compact_row,
                                              size_t start_col,
                                              std::span<const Vector> vecs,
                                              size_t vec_row) const {
  assert(start_col + vecs.size() <= types_.size());

  for (size_t i = 0; i < vecs.size(); ++i) {
    const size_t c = start_col + i;
    const TypeId tid = types_[c].id;
    const Vector& vec = vecs[i];
    const bool lhs_null = (tid == TypeId::SQL_NULL) || IsNull(compact_row, c);
    const bool rhs_null = (tid == TypeId::SQL_NULL) || vec.IsNull(vec_row);

    if (lhs_null || rhs_null) {
      if (lhs_null != rhs_null) {
        return false;
      }
      continue;
    }

    const uint8_t* slot = compact_row + col_offsets_[c];
    bool eq = true;
    if (VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
          using StorageT = typename TypeTraits<T>::VectorStorageType;
          eq = EqualNonNullFixed<T>(ReadPod<StorageT>(slot),
                                    ReadVectorFixed<T>(vec, vec_row));
        })) {
      if (!eq) {
        return false;
      }
      continue;
    }

    if (tid == TypeId::TEXT || tid == TypeId::BYTEA) {
      const std::string_view rhs_sv = ReadVectorVarLen(vec, vec_row);
      const uint32_t lhs_len = CompactStringSlot::ReadLength(slot);
      if (lhs_len != rhs_sv.size()) {
        return false;
      }
      if (lhs_len == 0) {
        continue;
      }
      if (lhs_len > CompactStringSlot::kInlineMaxBytes &&
          std::memcmp(slot + 4, rhs_sv.data(), 4) != 0) {
        return false;
      }
      const std::string_view lhs_sv = CompactStringSlot::ReadView(slot);
      if (std::memcmp(lhs_sv.data(), rhs_sv.data(), lhs_len) != 0) {
        return false;
      }
    } else if (tid == TypeId::JSONB) {
      if (jsonb::CompareBinary(CompactStringSlot::ReadView(slot),
                               ReadVectorVarLen(vec, vec_row)) != 0) {
        return false;
      }
    } else if (types_[c].IsComposite()) {
      const Value a =
          DecodeCompactComposite(types_[c], CompactStringSlot::ReadView(slot));
      const Value b = vec.GetValue(vec_row);
      if (CompareNonNullPgValues(a, b) != 0) {
        return false;
      }
    }
  }

  return true;
}

bool RowLayout::EqualCompactRowRangeToUnified(
    const uint8_t* compact_row, size_t start_col, std::span<const Vector> vecs,
    std::span<const UnifiedVectorFormat> fmts, size_t vec_row) const {
  assert(start_col + vecs.size() <= types_.size());
  assert(fmts.size() == vecs.size());

  for (size_t i = 0; i < vecs.size(); ++i) {
    const size_t c = start_col + i;
    const TypeId tid = types_[c].id;
    const UnifiedVectorFormat& fmt = fmts[i];
    const uint32_t phys = fmt.get_index(vec_row);

    const bool lhs_null = (tid == TypeId::SQL_NULL) || IsNull(compact_row, c);
    const bool rhs_null = (tid == TypeId::SQL_NULL) || !fmt.IsValid(phys);

    if (lhs_null || rhs_null) {
      if (lhs_null != rhs_null) {
        return false;
      }
      continue;
    }

    const uint8_t* slot = compact_row + col_offsets_[c];
    bool eq = true;
    if (VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
          using StorageT = typename TypeTraits<T>::VectorStorageType;
          eq = EqualNonNullFixed<T>(ReadPod<StorageT>(slot),
                                    fmt.GetData<StorageT>()[phys]);
        })) {
      if (!eq) {
        return false;
      }
      continue;
    }

    if (tid == TypeId::TEXT || tid == TypeId::BYTEA) {
      const std::string_view rhs_sv = fmt.GetData<std::string_view>()[phys];
      const uint32_t lhs_len = CompactStringSlot::ReadLength(slot);
      if (lhs_len != rhs_sv.size()) {
        return false;
      }
      if (lhs_len == 0) {
        continue;
      }
      if (lhs_len > CompactStringSlot::kInlineMaxBytes &&
          std::memcmp(slot + 4, rhs_sv.data(), 4) != 0) {
        return false;
      }
      const std::string_view lhs_sv = CompactStringSlot::ReadView(slot);
      if (std::memcmp(lhs_sv.data(), rhs_sv.data(), lhs_len) != 0) {
        return false;
      }
    } else if (tid == TypeId::JSONB) {
      if (jsonb::CompareBinary(CompactStringSlot::ReadView(slot),
                               fmt.GetData<std::string_view>()[phys]) != 0) {
        return false;
      }
    } else if (types_[c].IsComposite()) {
      const Value a =
          DecodeCompactComposite(types_[c], CompactStringSlot::ReadView(slot));
      // `Vector::GetValue` expects the *logical* row index `vec_row` (not
      // `phys`) so `DICTIONARY`-sliced `ARRAY`/`STRUCT` vectors apply `sel_`
      // exactly once.
      const Value b = vecs[i].GetValue(vec_row);
      if (CompareNonNullPgValues(a, b) != 0) {
        return false;
      }
    }
  }

  return true;
}

bool RowLayout::EqualCompactRows(const uint8_t* lhs, const uint8_t* rhs) const {
  return EqualCompactRowRanges(lhs, rhs, 0, types_.size());
}

bool RowLayout::EqualCompactRowRanges(const uint8_t* lhs, const uint8_t* rhs,
                                      size_t start_col,
                                      size_t col_count) const {
  assert(start_col + col_count <= types_.size());

  for (size_t i = 0; i < col_count; ++i) {
    const size_t c = start_col + i;
    const TypeId tid = types_[c].id;
    const bool lhs_null = (tid == TypeId::SQL_NULL) || IsNull(lhs, c);
    const bool rhs_null = (tid == TypeId::SQL_NULL) || IsNull(rhs, c);

    if (lhs_null || rhs_null) {
      if (lhs_null != rhs_null) {
        return false;
      }
      continue;
    }

    const uint8_t* lhs_slot = lhs + col_offsets_[c];
    const uint8_t* rhs_slot = rhs + col_offsets_[c];
    bool eq = true;
    if (VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
          using StorageT = typename TypeTraits<T>::VectorStorageType;
          eq = EqualNonNullFixed<T>(ReadPod<StorageT>(lhs_slot),
                                    ReadPod<StorageT>(rhs_slot));
        })) {
      if (!eq) {
        return false;
      }
      continue;
    }

    if (tid == TypeId::TEXT || tid == TypeId::BYTEA) {
      const uint32_t lhs_len = CompactStringSlot::ReadLength(lhs_slot);
      const uint32_t rhs_len = CompactStringSlot::ReadLength(rhs_slot);
      if (lhs_len != rhs_len) {
        return false;
      }
      if (lhs_len == 0) {
        continue;
      }
      if (lhs_len <= CompactStringSlot::kInlineMaxBytes) {
        if (std::memcmp(lhs_slot + 4, rhs_slot + 4, lhs_len) != 0) {
          return false;
        }
        continue;
      }
      if (std::memcmp(lhs_slot + 4, rhs_slot + 4, 4) != 0) {
        return false;
      }
      const std::string_view a = CompactStringSlot::ReadView(lhs_slot);
      const std::string_view b = CompactStringSlot::ReadView(rhs_slot);
      if (std::memcmp(a.data(), b.data(), lhs_len) != 0) {
        return false;
      }
    } else if (tid == TypeId::JSONB) {
      if (jsonb::CompareBinary(CompactStringSlot::ReadView(lhs_slot),
                               CompactStringSlot::ReadView(rhs_slot)) != 0) {
        return false;
      }
    } else if (types_[c].IsComposite()) {
      const std::string_view lhs_sv = CompactStringSlot::ReadView(lhs_slot);
      const std::string_view rhs_sv = CompactStringSlot::ReadView(rhs_slot);
      if (lhs_sv != rhs_sv) {
        const Value a = DecodeCompactComposite(types_[c], lhs_sv);
        const Value b = DecodeCompactComposite(types_[c], rhs_sv);
        if (CompareNonNullPgValues(a, b) != 0) {
          return false;
        }
      }
    }
  }

  return true;
}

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
    WriteCompactCellToVector(*this, row, src_col_offset + i,
                             &dst->data(dst_col_offset + i), dst_row);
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
      AppendU32Le(static_cast<uint32_t>(sv.size()), out);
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
          StorageT v = ReadVectorFixed<T>(vec, row_idx);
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
        sv = ReadVectorVarLen(vec, row_idx);
      }
      if (sv.size() > std::numeric_limits<uint32_t>::max()) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "spill column value exceeds uint32 length limit");
      }
      AppendU32Le(static_cast<uint32_t>(sv.size()), out);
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
      const uint32_t len = ReadU32Le(base + pos);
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
      const uint32_t len = ReadU32Le(base + pos);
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
      const uint32_t len = ReadU32Le(base + pos);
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
        WriteVectorFixed<T>(&dst->data(out_c), dst_row, ReadPod<StorageT>(ptr));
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

TupleDataCollection::TupleDataCollection(std::vector<LogicalType> types,
                                         OperatorMemoryPool* tracker)
    : TupleDataCollection(RowLayout(std::move(types)), tracker) {}

TupleDataCollection::TupleDataCollection(RowLayout layout,
                                         OperatorMemoryPool* tracker)
    : layout_(std::move(layout)), tracker_(tracker) {
  // Scale block granularity down (to min 4 KiB) when either per-operator
  // `work_mem` OR instance-wide `max_query_memory_bytes` is tight (e.g.,
  // 64 KiB) so a single initial data + heap block does not immediately exceed
  // the effective memory budget and trigger false spills or recursive splits.
  size_t target_data = kDataBlockBytes;
  size_t target_heap = kHeapBlockBytes;
  uint64_t effective_budget = 0;
  if (tracker_ != nullptr) {
    effective_budget = tracker_->EffectiveWorkMemBytes();
    if (tracker_->Root() != nullptr &&
        tracker_->Root()->MaxQueryMemoryBytes() > 0) {
      const uint64_t global_cap = tracker_->Root()->MaxQueryMemoryBytes();
      effective_budget = (effective_budget == 0)
                             ? global_cap
                             : std::min(effective_budget, global_cap);
    }
  }
  if (effective_budget > 0) {
    const uint64_t quarter = effective_budget / 4ULL;
    const size_t adaptive = static_cast<size_t>(
        std::clamp<uint64_t>(quarter, 4096ULL, kDataBlockBytes));
    target_data = adaptive;
    target_heap = adaptive;
  }

  // Round `rows_per_block_` down to a power of two so `RowPtr(row_id)` and
  // slot allocation use shift + mask instead of 64-bit integer division, and
  // shrink `block_bytes_` to `rows_per_block_ * row_width_` so trailing block
  // RAM past the last addressable row is never allocated or billed.
  row_width_ = layout_.row_width();
  const size_t raw_block_bytes = std::max(target_data, row_width_);
  const size_t raw_rows = raw_block_bytes / row_width_;
  assert(raw_rows >= 1);
  rows_per_block_ = std::bit_floor(raw_rows);
  rows_per_block_shift_ =
      static_cast<uint32_t>(std::countr_zero(rows_per_block_));
  rows_per_block_mask_ = static_cast<uint64_t>(rows_per_block_ - 1u);
  block_bytes_ = rows_per_block_ * row_width_;
  heap_block_bytes_ = target_heap;
}

TupleDataCollection::~TupleDataCollection() noexcept { Reset(); }

TupleDataCollection::TupleDataCollection(TupleDataCollection&& other) noexcept
    : layout_(std::move(other.layout_)),
      tracker_(other.tracker_),
      block_bytes_(other.block_bytes_),
      heap_block_bytes_(other.heap_block_bytes_),
      rows_per_block_(other.rows_per_block_),
      rows_per_block_shift_(other.rows_per_block_shift_),
      rows_per_block_mask_(other.rows_per_block_mask_),
      row_width_(other.row_width_),
      row_count_(std::exchange(other.row_count_, 0)),
      data_blocks_(std::move(other.data_blocks_)),
      heap_blocks_(std::move(other.heap_blocks_)),
      large_heap_blocks_(std::move(other.large_heap_blocks_)),
      tracked_bytes_(std::exchange(other.tracked_bytes_, 0)) {}

TupleDataCollection& TupleDataCollection::operator=(
    TupleDataCollection&& other) noexcept {
  if (this == &other) {
    return *this;
  }

  Reset();
  layout_ = std::move(other.layout_);
  tracker_ = other.tracker_;
  block_bytes_ = other.block_bytes_;
  heap_block_bytes_ = other.heap_block_bytes_;
  rows_per_block_ = other.rows_per_block_;
  rows_per_block_shift_ = other.rows_per_block_shift_;
  rows_per_block_mask_ = other.rows_per_block_mask_;
  row_width_ = other.row_width_;
  row_count_ = std::exchange(other.row_count_, 0);
  data_blocks_ = std::move(other.data_blocks_);
  heap_blocks_ = std::move(other.heap_blocks_);
  large_heap_blocks_ = std::move(other.large_heap_blocks_);
  tracked_bytes_ = std::exchange(other.tracked_bytes_, 0);
  return *this;
}

Status TupleDataCollection::TryTrackAdditionalBytes(uint64_t bytes) noexcept {
  if (bytes == 0u) {
    return Status::Ok();
  }
  if (tracker_ != nullptr) {
    const bool ok = tracker_->IsSpillable()
                        ? tracker_->TryReserve(bytes)
                        : tracker_->TryReserveNonSpillable(bytes);
    if (!ok) {
      return Status::Errorf(
          SqlState::OUT_OF_MEMORY,
          "TupleDataCollection exceeded memory pool limit reserving {} bytes",
          bytes);
    }
  }
  tracked_bytes_ += bytes;
  return Status::Ok();
}

void TupleDataCollection::TrackAdditionalBytes(uint64_t bytes) noexcept {
  tracked_bytes_ += bytes;
  if (tracker_ != nullptr) {
    tracker_->Reserve(bytes);
  }
}

Status TupleDataCollection::AllocateRowSlotImpl(bool enforce_cap,
                                                uint8_t** out_slot) {
  const size_t block_idx =
      static_cast<size_t>(row_count_ >> rows_per_block_shift_);
  const size_t offset_in_block =
      static_cast<size_t>(row_count_ & rows_per_block_mask_) * row_width_;

  if (block_idx >= data_blocks_.size()) {
    if (enforce_cap) {
      if (Status st = TryTrackAdditionalBytes(static_cast<uint64_t>(block_bytes_));
          !st.ok()) {
        return st;
      }
      std::unique_ptr<uint8_t[]> block(new (std::nothrow) uint8_t[block_bytes_]);
      if (!block) {
        tracked_bytes_ -= static_cast<uint64_t>(block_bytes_);
        if (tracker_ != nullptr) {
          tracker_->Release(static_cast<uint64_t>(block_bytes_));
        }
        return Status::Error(SqlState::OUT_OF_MEMORY,
                             "TupleDataCollection data block allocation failed");
      }
      data_blocks_.push_back(std::move(block));
    } else {
      auto block = std::make_unique<uint8_t[]>(block_bytes_);
      data_blocks_.push_back(std::move(block));
      TrackAdditionalBytes(static_cast<uint64_t>(block_bytes_));
    }
  }

  uint8_t* slot = data_blocks_[block_idx].get() + offset_in_block;
  std::memset(slot, 0, row_width_);
  *out_slot = slot;
  return Status::Ok();
}

Status TupleDataCollection::CopyVarLenToArenaImpl(bool enforce_cap,
                                                  std::string_view sv,
                                                  const char** out_ptr) {
  assert(sv.size() > CompactStringSlot::kInlineMaxBytes);

  // Oversized single values (> `heap_block_bytes_`) get a dedicated allocation
  // so standard heap blocks never waste trailing space.
  if (sv.size() > heap_block_bytes_) {
    if (enforce_cap) {
      if (Status st = TryTrackAdditionalBytes(static_cast<uint64_t>(sv.size()));
          !st.ok()) {
        return st;
      }
      std::unique_ptr<char[]> buf(new (std::nothrow) char[sv.size()]);
      if (!buf) {
        tracked_bytes_ -= static_cast<uint64_t>(sv.size());
        if (tracker_ != nullptr) {
          tracker_->Release(static_cast<uint64_t>(sv.size()));
        }
        return Status::Error(SqlState::OUT_OF_MEMORY,
                             "TupleDataCollection varlen block allocation failed");
      }
      std::memcpy(buf.get(), sv.data(), sv.size());
      *out_ptr = buf.get();
      large_heap_blocks_.push_back(std::move(buf));
      return Status::Ok();
    }

    auto buf = std::make_unique<char[]>(sv.size());
    std::memcpy(buf.get(), sv.data(), sv.size());
    const char* ptr = buf.get();
    large_heap_blocks_.push_back(std::move(buf));
    TrackAdditionalBytes(static_cast<uint64_t>(sv.size()));
    *out_ptr = ptr;
    return Status::Ok();
  }

  if (heap_blocks_.empty() ||
      heap_blocks_.back().capacity - heap_blocks_.back().used < sv.size()) {
    if (enforce_cap) {
      if (Status st =
              TryTrackAdditionalBytes(static_cast<uint64_t>(heap_block_bytes_));
          !st.ok()) {
        return st;
      }
      std::unique_ptr<char[]> data(new (std::nothrow) char[heap_block_bytes_]);
      if (!data) {
        tracked_bytes_ -= static_cast<uint64_t>(heap_block_bytes_);
        if (tracker_ != nullptr) {
          tracker_->Release(static_cast<uint64_t>(heap_block_bytes_));
        }
        return Status::Error(SqlState::OUT_OF_MEMORY,
                             "TupleDataCollection heap block allocation failed");
      }
      HeapBlock block;
      block.data = std::move(data);
      block.capacity = heap_block_bytes_;
      block.used = 0;
      heap_blocks_.push_back(std::move(block));
    } else {
      HeapBlock block;
      block.data = std::make_unique<char[]>(heap_block_bytes_);
      block.capacity = heap_block_bytes_;
      block.used = 0;
      heap_blocks_.push_back(std::move(block));
      TrackAdditionalBytes(static_cast<uint64_t>(heap_block_bytes_));
    }
  }

  HeapBlock& active = heap_blocks_.back();
  char* dst = active.data.get() + active.used;
  std::memcpy(dst, sv.data(), sv.size());
  active.used += sv.size();
  *out_ptr = dst;
  return Status::Ok();
}

Status TupleDataCollection::WriteVectorCellImpl(bool enforce_cap,
                                                uint8_t* row_ptr, size_t col,
                                                const Vector& vec,
                                                size_t row_idx) {
  const TypeId tid = layout_.types()[col].id;
  if (tid == TypeId::SQL_NULL || vec.IsNull(row_idx)) {
    RowLayout::SetNull(row_ptr, col);
    return Status::Ok();
  }

  uint8_t* col_ptr = row_ptr + layout_.column_offset(col);
  if (VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
        using StorageT = typename TypeTraits<T>::VectorStorageType;
        StorageT v = ReadVectorFixed<T>(vec, row_idx);
        if constexpr (T == TypeId::BOOLEAN) {
          v = (v != 0) ? uint8_t{1} : uint8_t{0};
        }
        WritePod<StorageT>(col_ptr, v);
      })) {
    return Status::Ok();
  }

  if (layout_.types()[col].UsesCompactSlot()) {
    std::string composite_buf;
    std::string_view sv;
    if (layout_.types()[col].IsComposite()) {
      EncodeCompositeCell(vec.GetValue(row_idx), &composite_buf);
      sv = composite_buf;
    } else {
      sv = ReadVectorVarLen(vec, row_idx);
    }
    if (sv.size() <= CompactStringSlot::kInlineMaxBytes) {
      CompactStringSlot::WriteInline(col_ptr, sv);
    } else {
      const char* heap_ptr = nullptr;
      if (Status st = CopyVarLenToArenaImpl(enforce_cap, sv, &heap_ptr);
          !st.ok()) {
        return st;
      }
      CompactStringSlot::WriteOutOfLine(col_ptr, sv, heap_ptr);
    }
    return Status::Ok();
  }

  RowLayout::SetNull(row_ptr, col);
  return Status::Ok();
}

uint64_t TupleDataCollection::AppendRow(const DataChunk& chunk,
                                        size_t chunk_row) {
  assert(chunk.column_count() == layout_.column_count());
  uint8_t* slot = nullptr;
  (void)AllocateRowSlotImpl(/*enforce_cap=*/false, &slot);
  const uint64_t row_id = row_count_++;

  for (size_t c = 0; c < layout_.column_count(); ++c) {
    (void)WriteVectorCellImpl(/*enforce_cap=*/false, slot, c, chunk.data(c),
                              chunk_row);
  }

  return row_id;
}

Status TupleDataCollection::TryAppendRow(const DataChunk& chunk,
                                         size_t chunk_row) {
  if (chunk.column_count() != layout_.column_count()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TupleDataCollection::TryAppendRow column count mismatch");
  }

  uint8_t* slot = nullptr;
  if (Status st = AllocateRowSlotImpl(/*enforce_cap=*/true, &slot); !st.ok()) {
    return st;
  }

  for (size_t c = 0; c < layout_.column_count(); ++c) {
    if (Status st = WriteVectorCellImpl(/*enforce_cap=*/true, slot, c,
                                        chunk.data(c), chunk_row);
        !st.ok()) {
      return st;
    }
  }

  ++row_count_;
  return Status::Ok();
}

uint64_t TupleDataCollection::AppendRowFromVectors(std::span<const Vector> cols,
                                                   size_t row_idx) {
  assert(cols.size() == layout_.column_count());
  uint8_t* slot = nullptr;
  (void)AllocateRowSlotImpl(/*enforce_cap=*/false, &slot);
  const uint64_t row_id = row_count_++;

  for (size_t c = 0; c < cols.size(); ++c) {
    (void)WriteVectorCellImpl(/*enforce_cap=*/false, slot, c, cols[c], row_idx);
  }

  return row_id;
}

uint64_t TupleDataCollection::AppendRowFromUnified(
    std::span<const Vector> cols, std::span<const UnifiedVectorFormat> fmts,
    size_t row_idx) {
  assert(cols.size() == layout_.column_count());
  assert(fmts.size() == cols.size());

  uint8_t* slot = nullptr;
  (void)AllocateRowSlotImpl(/*enforce_cap=*/false, &slot);
  const uint64_t row_id = row_count_++;

  for (size_t c = 0; c < cols.size(); ++c) {
    const TypeId tid = layout_.types()[c].id;
    const UnifiedVectorFormat& fmt = fmts[c];
    const uint32_t phys = fmt.get_index(row_idx);

    if (tid == TypeId::SQL_NULL || !fmt.IsValid(phys)) {
      RowLayout::SetNull(slot, c);
      continue;
    }

    uint8_t* col_ptr = slot + layout_.column_offset(c);
    if (VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
          using StorageT = typename TypeTraits<T>::VectorStorageType;
          StorageT v = fmt.GetData<StorageT>()[phys];
          if constexpr (T == TypeId::BOOLEAN) {
            v = (v != 0) ? uint8_t{1} : uint8_t{0};
          }
          WritePod<StorageT>(col_ptr, v);
        })) {
      continue;
    }

    if (layout_.types()[c].UsesCompactSlot()) {
      std::string composite_buf;
      std::string_view sv;
      if (layout_.types()[c].IsComposite()) {
        // `Vector::GetValue` expects the *logical* row index `row_idx` so
        // `DICTIONARY`-sliced `ARRAY`/`STRUCT` vectors apply `sel_` once.
        EncodeCompositeCell(cols[c].GetValue(row_idx), &composite_buf);
        sv = composite_buf;
      } else {
        sv = fmt.GetData<std::string_view>()[phys];
      }

      if (sv.size() <= CompactStringSlot::kInlineMaxBytes) {
        CompactStringSlot::WriteInline(col_ptr, sv);
      } else {
        const char* heap_ptr = nullptr;
        (void)CopyVarLenToArenaImpl(/*enforce_cap=*/false, sv, &heap_ptr);
        CompactStringSlot::WriteOutOfLine(col_ptr, sv, heap_ptr);
      }
      continue;
    }

    RowLayout::SetNull(slot, c);
  }

  return row_id;
}

Status TupleDataCollection::AppendChunkImpl(bool enforce_cap,
                                            const DataChunk& chunk) {
  if (chunk.column_count() != layout_.column_count()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TupleDataCollection::TryAppendChunk column count mismatch");
  }

  const size_t n = chunk.size();
  if (n == 0) {
    return Status::Ok();
  }

  // Snapshot all mutable collection state BEFORE allocating any data/heap
  // blocks so a mid-chunk `OUT_OF_MEMORY` in `TryAppendChunk` rolls back
  // atomically with zero leaked blocks, reservations, or partial rows.
  const size_t prev_data_blocks = data_blocks_.size();
  const size_t prev_heap_blocks = heap_blocks_.size();
  const size_t prev_large_heap_blocks = large_heap_blocks_.size();
  const size_t prev_heap_used =
      heap_blocks_.empty() ? 0u : heap_blocks_.back().used;
  const uint64_t prev_tracked_bytes = tracked_bytes_;
  const uint64_t prev_row_count = row_count_;

  auto rollback = [&]() noexcept {
    if (data_blocks_.size() > prev_data_blocks) {
      data_blocks_.resize(prev_data_blocks);
    }
    if (heap_blocks_.size() > prev_heap_blocks) {
      heap_blocks_.resize(prev_heap_blocks);
    }
    if (!heap_blocks_.empty()) {
      heap_blocks_.back().used = prev_heap_used;
    }
    if (large_heap_blocks_.size() > prev_large_heap_blocks) {
      large_heap_blocks_.resize(prev_large_heap_blocks);
    }
    if (tracked_bytes_ > prev_tracked_bytes) {
      const uint64_t delta = tracked_bytes_ - prev_tracked_bytes;
      if (tracker_ != nullptr) {
        tracker_->Release(delta);
      }
      tracked_bytes_ = prev_tracked_bytes;
    }
    row_count_ = prev_row_count;
  };

  // Phase 1: Ensure enough `DataBlock`s exist to hold `[prev_row_count ..
  // prev_row_count + n)` (supporting arbitrary multi-block spans including
  // wide rows where `rows_per_block_ < n`).
  const uint64_t last_row_id = prev_row_count + static_cast<uint64_t>(n - 1u);
  const size_t required_blocks =
      static_cast<size_t>(last_row_id >> rows_per_block_shift_) + 1u;
  const size_t new_blocks = (required_blocks > data_blocks_.size())
                                ? (required_blocks - data_blocks_.size())
                                : 0u;

  if (new_blocks > 0) {
    const uint64_t per_block = static_cast<uint64_t>(block_bytes_);
    if (enforce_cap) {
      if (static_cast<uint64_t>(new_blocks) >
          std::numeric_limits<uint64_t>::max() / per_block) {
        return Status::Error(SqlState::OUT_OF_MEMORY,
                             "TupleDataCollection data block size overflow");
      }
      const uint64_t total_new_bytes =
          static_cast<uint64_t>(new_blocks) * per_block;
      if (Status st = TryTrackAdditionalBytes(total_new_bytes); !st.ok()) {
        return st;
      }
      data_blocks_.reserve(required_blocks);
      for (size_t b = 0; b < new_blocks; ++b) {
        std::unique_ptr<uint8_t[]> block(
            new (std::nothrow) uint8_t[block_bytes_]);
        if (!block) {
          rollback();
          return Status::Error(
              SqlState::OUT_OF_MEMORY,
              "TupleDataCollection data block allocation failed");
        }
        data_blocks_.push_back(std::move(block));
      }
    } else {
      data_blocks_.reserve(required_blocks);
      for (size_t b = 0; b < new_blocks; ++b) {
        data_blocks_.push_back(std::make_unique<uint8_t[]>(block_bytes_));
      }
      TrackAdditionalBytes(static_cast<uint64_t>(new_blocks) * per_block);
    }
  }

  // Helper visiting contiguous single-block segments `[seg_start .. seg_end)`
  // across the target rows so inner column loops perform pure strided stores
  // (`row_ptr += row_width_`) without per-row block-pointer lookups.
  auto for_each_segment = [&](auto&& fn) -> Status {
    size_t seg_start = 0;
    while (seg_start < n) {
      const uint64_t first_id =
          prev_row_count + static_cast<uint64_t>(seg_start);
      const size_t block_idx =
          static_cast<size_t>(first_id >> rows_per_block_shift_);
      const size_t row_in_block =
          static_cast<size_t>(first_id & rows_per_block_mask_);
      const size_t seg_len =
          std::min(n - seg_start, rows_per_block_ - row_in_block);
      uint8_t* seg_base =
          data_blocks_[block_idx].get() + row_in_block * row_width_;
      if (Status st = fn(seg_start, seg_len, seg_base); !st.ok()) {
        return st;
      }
      seg_start += seg_len;
    }
    return Status::Ok();
  };

  // Phase 2: Bulk zero-initialize target row slots across each contiguous block
  // segment so null bitmaps start cleared and padding bytes stay deterministic.
  (void)for_each_segment(
      [&](size_t /*seg_start*/, size_t seg_len, uint8_t* seg_base) -> Status {
        std::memset(seg_base, 0, seg_len * row_width_);
        return Status::Ok();
      });

  // Phase 3: Column-major batch writes. Hoist `ToUnifiedFormat` and `TypeId`
  // dispatch once per column across all `n` rows.
  UnifiedVectorFormat fmt;
  std::string composite_buf;

  for (size_t c = 0; c < layout_.column_count(); ++c) {
    const TypeId tid = layout_.types()[c].id;
    const Vector& vec = chunk.data(c);
    const size_t null_byte = c >> 3;
    const uint8_t null_mask = static_cast<uint8_t>(1U << (c & 7U));
    const size_t col_off = layout_.column_offset(c);

    auto mark_column_all_null = [&]() {
      (void)for_each_segment([&](size_t /*seg_start*/, size_t seg_len,
                                 uint8_t* seg_base) -> Status {
        uint8_t* row_ptr = seg_base;
        for (size_t i = 0; i < seg_len; ++i) {
          row_ptr[null_byte] |= null_mask;
          row_ptr += row_width_;
        }
        return Status::Ok();
      });
    };

    if (tid == TypeId::SQL_NULL || tid == TypeId::INVALID ||
        vec.type().id == TypeId::SQL_NULL ||
        (vec.vector_type() == VectorType::CONSTANT && vec.IsNull(0))) {
      mark_column_all_null();
      continue;
    }

    vec.ToUnifiedFormat(n, &fmt);
    if (fmt.type.id == TypeId::SQL_NULL || fmt.type.id == TypeId::INVALID ||
        fmt.validity == nullptr) {
      mark_column_all_null();
      continue;
    }

    const uint32_t* sel = fmt.sel;
    const bool all_valid = fmt.all_valid;
    const bool is_flat = (fmt.vector_type == VectorType::FLAT);

    if (VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
          using StorageT = typename TypeTraits<T>::VectorStorageType;
          const auto* data = fmt.GetData<StorageT>();
          auto write_val = [&](uint8_t* row_ptr, StorageT v) noexcept {
            if constexpr (T == TypeId::BOOLEAN) {
              v = (v != 0) ? uint8_t{1} : uint8_t{0};
            }
            WritePod<StorageT>(row_ptr + col_off, v);
          };

          (void)for_each_segment([&](size_t seg_start, size_t seg_len,
                                     uint8_t* seg_base) -> Status {
            uint8_t* row_ptr = seg_base;
            if (all_valid) {
              if (is_flat) {
                for (size_t i = 0; i < seg_len; ++i) {
                  write_val(row_ptr, data[seg_start + i]);
                  row_ptr += row_width_;
                }
              } else {
                for (size_t i = 0; i < seg_len; ++i) {
                  write_val(row_ptr, data[sel[seg_start + i]]);
                  row_ptr += row_width_;
                }
              }
            } else if (is_flat) {
              for (size_t i = 0; i < seg_len; ++i) {
                const size_t r = seg_start + i;
                if (!fmt.IsValid(r)) {
                  row_ptr[null_byte] |= null_mask;
                } else {
                  write_val(row_ptr, data[r]);
                }
                row_ptr += row_width_;
              }
            } else {
              for (size_t i = 0; i < seg_len; ++i) {
                const uint32_t phys = sel[seg_start + i];
                if (!fmt.IsValid(phys)) {
                  row_ptr[null_byte] |= null_mask;
                } else {
                  write_val(row_ptr, data[phys]);
                }
                row_ptr += row_width_;
              }
            }
            return Status::Ok();
          });
        })) {
      continue;
    }

    if (layout_.types()[c].IsVarLenBytes()) {
      const auto* data = fmt.GetData<std::string_view>();
      Status st = for_each_segment([&](size_t seg_start, size_t seg_len,
                                       uint8_t* seg_base) -> Status {
        uint8_t* row_ptr = seg_base;
        for (size_t i = 0; i < seg_len; ++i) {
          const size_t r = seg_start + i;
          const uint32_t phys = is_flat ? static_cast<uint32_t>(r) : sel[r];
          if (!all_valid && !fmt.IsValid(phys)) {
            row_ptr[null_byte] |= null_mask;
            row_ptr += row_width_;
            continue;
          }
          const std::string_view sv = data[phys];
          uint8_t* col_ptr = row_ptr + col_off;
          if (sv.size() <= CompactStringSlot::kInlineMaxBytes) {
            CompactStringSlot::WriteInline(col_ptr, sv);
          } else {
            const char* heap_ptr = nullptr;
            if (Status copy_st =
                    CopyVarLenToArenaImpl(enforce_cap, sv, &heap_ptr);
                !copy_st.ok()) {
              return copy_st;
            }
            CompactStringSlot::WriteOutOfLine(col_ptr, sv, heap_ptr);
          }
          row_ptr += row_width_;
        }
        return Status::Ok();
      });
      if (!st.ok()) {
        if (enforce_cap) {
          rollback();
        }
        return st;
      }
      continue;
    }

    if (layout_.types()[c].IsComposite()) {
      Status st = for_each_segment([&](size_t seg_start, size_t seg_len,
                                       uint8_t* seg_base) -> Status {
        uint8_t* row_ptr = seg_base;
        for (size_t i = 0; i < seg_len; ++i) {
          const size_t r = seg_start + i;
          const uint32_t phys = is_flat ? static_cast<uint32_t>(r) : sel[r];
          if (!all_valid && !fmt.IsValid(phys)) {
            row_ptr[null_byte] |= null_mask;
            row_ptr += row_width_;
            continue;
          }
          composite_buf.clear();
          // Pass *logical* row index `r` to `GetValue` so `DICTIONARY`-sliced
          // `ARRAY`/`STRUCT` vectors apply `sel_` once.
          EncodeCompositeCell(vec.GetValue(r), &composite_buf);
          const std::string_view sv(composite_buf);
          uint8_t* col_ptr = row_ptr + col_off;
          if (sv.size() <= CompactStringSlot::kInlineMaxBytes) {
            CompactStringSlot::WriteInline(col_ptr, sv);
          } else {
            const char* heap_ptr = nullptr;
            if (Status copy_st =
                    CopyVarLenToArenaImpl(enforce_cap, sv, &heap_ptr);
                !copy_st.ok()) {
              return copy_st;
            }
            CompactStringSlot::WriteOutOfLine(col_ptr, sv, heap_ptr);
          }
          row_ptr += row_width_;
        }
        return Status::Ok();
      });
      if (!st.ok()) {
        if (enforce_cap) {
          rollback();
        }
        return st;
      }
      continue;
    }

    mark_column_all_null();
  }

  // Phase 4: All columns succeeded; publish the newly appended rows atomically.
  row_count_ = prev_row_count + static_cast<uint64_t>(n);
  return Status::Ok();
}

void TupleDataCollection::AppendChunk(const DataChunk& chunk) {
  assert(chunk.column_count() == layout_.column_count());
  (void)AppendChunkImpl(/*enforce_cap=*/false, chunk);
}

Status TupleDataCollection::TryAppendChunk(const DataChunk& chunk) {
  return AppendChunkImpl(/*enforce_cap=*/true, chunk);
}

uint64_t TupleDataCollection::AppendCompactRow(const uint8_t* src_row) {
  const uint64_t row_id = row_count_;
  uint8_t* dst = nullptr;
  (void)AllocateRowSlotImpl(/*enforce_cap=*/false, &dst);
  std::memcpy(dst, src_row, layout_.row_width());

  if (layout_.has_varlen()) {
    for (size_t c = 0; c < layout_.column_count(); ++c) {
      if (layout_.types()[c].UsesCompactSlot() &&
          !RowLayout::IsNull(src_row, c)) {
        const std::string_view sv = layout_.GetStringView(src_row, c);
        if (sv.size() > CompactStringSlot::kInlineMaxBytes) {
          const char* heap_ptr = nullptr;
          (void)CopyVarLenToArenaImpl(/*enforce_cap=*/false, sv, &heap_ptr);
          CompactStringSlot::WriteOutOfLine(dst + layout_.column_offset(c), sv,
                                            heap_ptr);
        }
      }
    }
  }

  ++row_count_;
  return row_id;
}

uint64_t TupleDataCollection::EstimateSerializedRowAdditionalBytes(
    std::string_view bytes) const noexcept {
  uint64_t additional = 0u;
  const size_t block_idx =
      static_cast<size_t>(row_count_ >> rows_per_block_shift_);
  if (block_idx >= data_blocks_.size()) {
    additional += static_cast<uint64_t>(block_bytes_);
  }
  if (!layout_.has_varlen()) {
    return additional;
  }

  const size_t bitmap_bytes = layout_.bitmap_bytes();
  if (bytes.size() < bitmap_bytes) {
    return additional;
  }
  const auto* base = reinterpret_cast<const uint8_t*>(bytes.data());
  size_t pos = bitmap_bytes;
  size_t rem_heap =
      heap_blocks_.empty()
          ? 0u
          : (heap_blocks_.back().capacity - heap_blocks_.back().used);

  for (size_t c = 0; c < layout_.column_count(); ++c) {
    const TypeId tid = layout_.types()[c].id;
    if (tid == TypeId::SQL_NULL || RowLayout::IsNull(base, c)) {
      continue;
    }
    if (layout_.types()[c].UsesCompactSlot()) {
      if (bytes.size() - pos < 4u) {
        break;
      }
      const uint32_t len = ReadU32Le(base + pos);
      pos += 4u;
      if (bytes.size() - pos < len) {
        break;
      }
      pos += len;
      if (len > CompactStringSlot::kInlineMaxBytes) {
        if (len > heap_block_bytes_) {
          additional += static_cast<uint64_t>(len);
        } else if (len <= rem_heap) {
          rem_heap -= len;
        } else {
          additional += static_cast<uint64_t>(heap_block_bytes_);
          rem_heap = heap_block_bytes_ - len;
        }
      }
    } else {
      const size_t col_bytes = RowLayout::FixedColumnSize(tid);
      if (bytes.size() - pos < col_bytes) {
        break;
      }
      pos += col_bytes;
    }
  }
  return additional;
}

Result<uint64_t> TupleDataCollection::AppendSerializedRow(
    std::string_view bytes) {
  const size_t bitmap_bytes = layout_.bitmap_bytes();
  if (bytes.size() < bitmap_bytes) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupt spill row: truncated null bitmap");
  }

  const auto* base = reinterpret_cast<const uint8_t*>(bytes.data());

  // Pre-validate exact record boundaries before allocating a row slot so a
  // corrupt spill record never leaves a half-populated row in the collection.
  size_t pos = bitmap_bytes;
  for (size_t c = 0; c < layout_.column_count(); ++c) {
    const TypeId tid = layout_.types()[c].id;
    if (tid == TypeId::SQL_NULL || RowLayout::IsNull(base, c)) {
      continue;
    }

    if (layout_.types()[c].UsesCompactSlot()) {
      if (bytes.size() - pos < 4) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt spill row: truncated varlen header");
      }
      const uint32_t len = ReadU32Le(base + pos);
      pos += 4;
      if (bytes.size() - pos < len) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt spill row: truncated varlen payload");
      }
      pos += len;
    } else {
      const size_t col_bytes = RowLayout::FixedColumnSize(tid);
      if (bytes.size() - pos < col_bytes) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "corrupt spill row: truncated fixed column");
      }
      pos += col_bytes;
    }
  }

  if (pos != bytes.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "corrupt spill row: trailing unread bytes");
  }

  uint8_t* slot = nullptr;
  (void)AllocateRowSlotImpl(/*enforce_cap=*/false, &slot);
  const uint64_t row_id = row_count_++;
  if (bitmap_bytes > 0) {
    std::memcpy(slot, base, bitmap_bytes);
  }

  pos = bitmap_bytes;
  for (size_t c = 0; c < layout_.column_count(); ++c) {
    const TypeId tid = layout_.types()[c].id;
    if (tid == TypeId::SQL_NULL) {
      RowLayout::SetNull(slot, c);
      continue;
    }
    if (RowLayout::IsNull(slot, c)) {
      continue;
    }

    uint8_t* col_dst = slot + layout_.column_offset(c);
    if (layout_.types()[c].UsesCompactSlot()) {
      const uint32_t len = ReadU32Le(base + pos);
      pos += 4;
      const std::string_view sv(reinterpret_cast<const char*>(base + pos), len);
      pos += len;

      if (len <= CompactStringSlot::kInlineMaxBytes) {
        CompactStringSlot::WriteInline(col_dst, sv);
      } else {
        const char* heap_ptr = nullptr;
        (void)CopyVarLenToArenaImpl(/*enforce_cap=*/false, sv, &heap_ptr);
        CompactStringSlot::WriteOutOfLine(col_dst, sv, heap_ptr);
      }
    } else {
      const size_t col_bytes = RowLayout::FixedColumnSize(tid);
      if (col_bytes > 0) {
        std::memcpy(col_dst, base + pos, col_bytes);
        pos += col_bytes;
      }
    }
  }

  return row_id;
}

void TupleDataCollection::GatherToChunk(std::span<const uint64_t> row_ids,
                                        size_t col_offset, size_t col_count,
                                        DataChunk* out) const {
  assert(out != nullptr);
  out->Reset();

  GatherColumns(row_ids, col_offset, col_count, out, /*dst_row_offset=*/0,
                /*dst_col_offset=*/0);
  out->SetCardinality(row_ids.size());
}

void TupleDataCollection::GatherRangeToChunk(uint64_t start_row_id,
                                             size_t count, size_t col_offset,
                                             size_t col_count,
                                             DataChunk* out) const {
  assert(out != nullptr);
  assert(start_row_id + count <= row_count_);
  out->Reset();

  if (count == 0) {
    out->SetCardinality(0);
    return;
  }

  uint64_t stack_ids[kStandardVectorSize];
  std::vector<uint64_t> heap_ids;
  uint64_t* ids = stack_ids;
  if (count > kStandardVectorSize) {
    heap_ids.resize(count);
    ids = heap_ids.data();
  }
  for (size_t i = 0; i < count; ++i) {
    ids[i] = start_row_id + i;
  }

  GatherColumns(std::span<const uint64_t>(ids, count), col_offset, col_count,
                out, /*dst_row_offset=*/0, /*dst_col_offset=*/0);
  out->SetCardinality(count);
}

void TupleDataCollection::GatherColumns(
    std::span<const uint64_t> row_ids, size_t src_col_offset, size_t col_count,
    DataChunk* dst, size_t dst_row_offset, size_t dst_col_offset,
    std::vector<const uint8_t*>* ptr_scratch) const {
  assert(dst != nullptr);
  assert(src_col_offset + col_count <= layout_.column_count());
  assert(dst_col_offset + col_count <= dst->column_count());

  const size_t n = row_ids.size();
  if (n == 0 || col_count == 0) {
    return;
  }

  // Phase 1: Resolve all compact row pointers once up front so the inner
  // column loops avoid repeated integer division (`row_id / rows_per_block_`)
  // and modulo arithmetic. `kNullRowId` entries resolve to `nullptr`.
  //
  // Use the caller's reusable `ptr_scratch` when supplied, a stack array for
  // standard batches (`n <= kStandardVectorSize`), and a heap vector fallback
  // for oversized batches when `ptr_scratch == nullptr`.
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
    ptrs[i] = (rid == kNullRowId) ? nullptr : RowPtr(rid);
  }

  GatherColumnsFromRowPtrs(layout_, std::span<const uint8_t* const>(ptrs, n),
                           src_col_offset, col_count, dst, dst_row_offset,
                           dst_col_offset);
}

void TupleDataCollection::GatherColumnsFromRowPtrs(
    const RowLayout& layout, std::span<const uint8_t* const> row_ptrs,
    size_t src_col_offset, size_t col_count, DataChunk* dst,
    size_t dst_row_offset, size_t dst_col_offset) {
  assert(dst != nullptr);
  assert(src_col_offset + col_count <= layout.column_count());
  assert(dst_col_offset + col_count <= dst->column_count());

  const size_t n = row_ptrs.size();
  if (n == 0 || col_count == 0) {
    return;
  }

  const uint8_t* const* ptrs = row_ptrs.data();

  // Column-major materialization into `FLAT` destination vectors. Hoisting
  // column metadata (`null_byte`, `null_mask`, `byte_off`, `TypeId`) outside
  // the row loop turns per-cell dispatch into sequential typed writes.
  for (size_t k = 0; k < col_count; ++k) {
    const size_t src_col = src_col_offset + k;
    const size_t dst_col = dst_col_offset + k;
    Vector& dst_vec = dst->data(dst_col);

    assert(dst_vec.vector_type() == VectorType::FLAT &&
           "TupleDataCollection::GatherColumnsFromRowPtrs requires FLAT "
           "destination vectors");

    // Grow destination storage strictly BEFORE extracting raw `GetData<T>()`
    // or `validity()` pointers so reallocation can never invalidate them.
    dst_vec.EnsureCapacity(dst_row_offset + n);

    const size_t null_byte = src_col >> 3;
    const uint8_t null_mask = static_cast<uint8_t>(1U << (src_col & 7U));
    const size_t byte_off = layout.column_offset(src_col);
    const TypeId tid = layout.types()[src_col].id;

    // Typed fixed-width gather helper. `GetData<T>()` detaches shared buffers
    // first so `dst_data` and `dst_val` are guaranteed to alias the same
    // privately owned `VectorBuffer`. Always sets `SetValid(dst_row_offset + i)`
    // on non-NULL writes so overwriting previously NULL rows at non-zero
    // offsets stays valid.
    auto gather_fixed = [&]<typename T>() {
      T* dst_data = dst_vec.GetData<T>();
      ValidityMask& dst_val = dst_vec.validity();
      for (size_t i = 0; i < n; ++i) {
        const uint8_t* row = ptrs[i];
        if (row == nullptr || (row[null_byte] & null_mask) != 0) {
          dst_val.SetInvalid(dst_row_offset + i);
          continue;
        }
        std::memcpy(&dst_data[dst_row_offset + i], row + byte_off, sizeof(T));
        dst_val.SetValid(dst_row_offset + i);
      }
    };

    VisitType(tid, [&]<TypeId T>(TypeTag<T>) {
      using Traits = TypeTraits<T>;
      if constexpr (T == TypeId::BOOLEAN) {
        uint8_t* dst_data = dst_vec.GetData<uint8_t>();
        ValidityMask& dst_val = dst_vec.validity();
        for (size_t i = 0; i < n; ++i) {
          const uint8_t* row = ptrs[i];
          if (row == nullptr || (row[null_byte] & null_mask) != 0) {
            dst_val.SetInvalid(dst_row_offset + i);
            continue;
          }
          uint8_t raw = 0;
          std::memcpy(&raw, row + byte_off, sizeof(raw));
          dst_data[dst_row_offset + i] = (raw != 0) ? 1U : 0U;
          dst_val.SetValid(dst_row_offset + i);
        }
      } else if constexpr (Traits::kIsFixedWidth) {
        using StorageT = typename Traits::VectorStorageType;
        gather_fixed.template operator()<StorageT>();
      } else if constexpr (Traits::kIsVarLenBytes) {
        // Detach once via `GetData<std::string_view>()` so subsequent
        // `AddString` calls mutate the same owned `VectorBuffer::string_heap`
        // without triggering CoW reallocation.
        auto* dst_data = dst_vec.GetData<std::string_view>();
        ValidityMask& dst_val = dst_vec.validity();
        for (size_t i = 0; i < n; ++i) {
          const uint8_t* row = ptrs[i];
          if (row == nullptr || (row[null_byte] & null_mask) != 0) {
            dst_val.SetInvalid(dst_row_offset + i);
            continue;
          }
          const std::string_view sv =
              CompactStringSlot::ReadView(row + byte_off);
          dst_data[dst_row_offset + i] = dst_vec.AddString(sv);
          dst_val.SetValid(dst_row_offset + i);
        }
      } else if constexpr (Traits::kIsComposite) {
        for (size_t i = 0; i < n; ++i) {
          const uint8_t* row = ptrs[i];
          if (row == nullptr || (row[null_byte] & null_mask) != 0) {
            dst_vec.SetNull(dst_row_offset + i);
            continue;
          }
          WriteCompactCellToVector(layout, row, src_col, &dst_vec,
                                   dst_row_offset + i);
        }
      } else {
        ValidityMask& dst_val = dst_vec.validity();
        for (size_t i = 0; i < n; ++i) {
          dst_val.SetInvalid(dst_row_offset + i);
        }
      }
    });
  }
}

void TupleDataCollection::RebindTracker(
    OperatorMemoryPool* new_tracker) noexcept {
  if (tracker_ == new_tracker) {
    return;
  }

  if (tracked_bytes_ > 0) {
    if (tracker_ != nullptr && new_tracker != nullptr) {
      // Zero-spike in-place byte handoff when both pools share the same
      // `RootMemoryPool`, avoiding 2x `QueryPeakBytes()` inflation during
      // parallel finalize transfers.
      tracker_->TransferTo(*new_tracker, tracked_bytes_);
    } else if (new_tracker != nullptr) {
      new_tracker->Reserve(tracked_bytes_);
    } else if (tracker_ != nullptr) {
      tracker_->Release(tracked_bytes_);
    }
  }

  tracker_ = new_tracker;
}

void TupleDataCollection::Reset() noexcept {
  data_blocks_.clear();
  heap_blocks_.clear();
  large_heap_blocks_.clear();
  row_count_ = 0;

  if (tracked_bytes_ > 0) {
    if (tracker_ != nullptr) {
      tracker_->Release(tracked_bytes_);
    }
    tracked_bytes_ = 0;
  }
}

}  // namespace rocksql
