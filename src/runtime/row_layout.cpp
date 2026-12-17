// =============================================================================
// runtime/row_layout.cpp — Compact Row Layout, Comparison & Sort Prefix
// =============================================================================
//
// Implements:
//   - `CompactStringSlot` inline/out-of-line 16-byte varlen string slots.
//   - `RowLayout` column layout calculation and typed field accessors.
//   - Compact-row and vector-to-row comparison, normalized 16-byte sort-prefix
//     encoding (`BuildSortPrefixPlan`, `EncodeSortPrefix16`), and row equality.
// =============================================================================

#include "runtime/tuple_data_collection.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/types/composite_codec.hpp"
#include "common/types/geometry_codec.hpp"
#include "common/types/jsonb_utils.hpp"
#include "common/types/value_compare.hpp"
#include "common/types/vector_codec.hpp"
#include "common/vector/type_traits.hpp"
#include "runtime/tuple_data_internal.hpp"

namespace rocksql {

// =============================================================================
// CompactStringSlot
// =============================================================================

void CompactStringSlot::WriteInline(uint8_t* dst,
                                    std::string_view sv) noexcept {
  assert(sv.size() <= kInlineMaxBytes);
  const auto len = static_cast<uint32_t>(sv.size());
  tuple_data_detail::WritePod<uint32_t>(dst, len);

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
  tuple_data_detail::WritePod<uint32_t>(dst, len);
  std::memcpy(dst + 4, sv.data(), 4);
  tuple_data_detail::WritePod<const char*>(dst + 8, heap_ptr);
}

uint32_t CompactStringSlot::ReadLength(const uint8_t* src) noexcept {
  return tuple_data_detail::ReadPod<uint32_t>(src);
}

std::string_view CompactStringSlot::ReadView(const uint8_t* src) noexcept {
  const uint32_t len = ReadLength(src);
  if (len <= kInlineMaxBytes) {
    return std::string_view(reinterpret_cast<const char*>(src + 4), len);
  }

  const char* ptr = tuple_data_detail::ReadPod<const char*>(src + 8);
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
  row_width_ = std::max<size_t>(8, tuple_data_detail::AlignUp(offset, 8));
}

bool RowLayout::GetBool(const uint8_t* row, size_t col) const noexcept {
  return row[col_offsets_[col]] != 0;
}

int32_t RowLayout::GetInt4(const uint8_t* row, size_t col) const noexcept {
  return tuple_data_detail::ReadPod<int32_t>(row + col_offsets_[col]);
}

int64_t RowLayout::GetInt8(const uint8_t* row, size_t col) const noexcept {
  return tuple_data_detail::ReadPod<int64_t>(row + col_offsets_[col]);
}

double RowLayout::GetFloat8(const uint8_t* row, size_t col) const noexcept {
  return tuple_data_detail::ReadPod<double>(row + col_offsets_[col]);
}

Int128 RowLayout::GetNumeric(const uint8_t* row, size_t col) const noexcept {
  return tuple_data_detail::ReadPod<Int128>(row + col_offsets_[col]);
}

int32_t RowLayout::GetDate(const uint8_t* row, size_t col) const noexcept {
  return tuple_data_detail::ReadPod<int32_t>(row + col_offsets_[col]);
}

int64_t RowLayout::GetTimestamp(const uint8_t* row, size_t col) const noexcept {
  return tuple_data_detail::ReadPod<int64_t>(row + col_offsets_[col]);
}

int64_t RowLayout::GetTimestampTz(const uint8_t* row,
                                  size_t col) const noexcept {
  return tuple_data_detail::ReadPod<int64_t>(row + col_offsets_[col]);
}

PgInterval RowLayout::GetInterval(const uint8_t* row,
                                  size_t col) const noexcept {
  return tuple_data_detail::ReadPod<PgInterval>(row + col_offsets_[col]);
}

PgUuid RowLayout::GetUuid(const uint8_t* row, size_t col) const noexcept {
  return tuple_data_detail::ReadPod<PgUuid>(row + col_offsets_[col]);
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
        cmp = tuple_data_detail::CompareNonNullFixed<T>(
            tuple_data_detail::ReadPod<StorageT>(lhs_cell),
            tuple_data_detail::ReadPod<StorageT>(rhs_cell));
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

    cmp = tuple_data_detail::CompareUnsignedBytes(
        CompactStringSlot::ReadView(lhs_cell),
        CompactStringSlot::ReadView(rhs_cell));
  } else if (tid == TypeId::JSONB) {
    // Never short-circuit JSONB on raw byte length or prefix because `1` and
    // `1.0` have distinct raw bytes/lengths yet compare equal.
    cmp = jsonb::CompareBinary(CompactStringSlot::ReadView(lhs_cell),
                               CompactStringSlot::ReadView(rhs_cell));
  } else if (tid == TypeId::VECTOR) {
    cmp =
        vector_codec::CompareVectorBytes(CompactStringSlot::ReadView(lhs_cell),
                                         CompactStringSlot::ReadView(rhs_cell));
  } else if (tid == TypeId::GEOMETRY) {
    cmp = geometry_codec::CompareGeometryBytes(
        CompactStringSlot::ReadView(lhs_cell),
        CompactStringSlot::ReadView(rhs_cell));
  } else if (types_[col].IsComposite()) {
    const std::string_view lhs_sv = CompactStringSlot::ReadView(lhs_cell);
    const std::string_view rhs_sv = CompactStringSlot::ReadView(rhs_cell);
    if (lhs_sv != rhs_sv) {
      const Value a =
          tuple_data_detail::DecodeCompactComposite(types_[col], lhs_sv);
      const Value b =
          tuple_data_detail::DecodeCompactComposite(types_[col], rhs_sv);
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
        cmp = tuple_data_detail::CompareNonNullFixed<T>(
            tuple_data_detail::ReadPod<StorageT>(lhs_cell),
            tuple_data_detail::ReadPod<StorageT>(rhs_cell));
      })) {
    return cmp;
  }

  if (tid == TypeId::TEXT || tid == TypeId::BYTEA) {
    return tuple_data_detail::CompareUnsignedBytes(
        CompactStringSlot::ReadView(lhs_cell),
        CompactStringSlot::ReadView(rhs_cell));
  }
  if (tid == TypeId::JSONB) {
    return jsonb::CompareBinary(CompactStringSlot::ReadView(lhs_cell),
                                CompactStringSlot::ReadView(rhs_cell));
  }
  if (tid == TypeId::VECTOR) {
    return vector_codec::CompareVectorBytes(
        CompactStringSlot::ReadView(lhs_cell),
        CompactStringSlot::ReadView(rhs_cell));
  }
  if (tid == TypeId::GEOMETRY) {
    return geometry_codec::CompareGeometryBytes(
        CompactStringSlot::ReadView(lhs_cell),
        CompactStringSlot::ReadView(rhs_cell));
  }
  if (types_[lhs_col].IsComposite()) {
    const std::string_view lhs_sv = CompactStringSlot::ReadView(lhs_cell);
    const std::string_view rhs_sv = CompactStringSlot::ReadView(rhs_cell);
    if (lhs_sv == rhs_sv) {
      return 0;
    }
    const Value a =
        tuple_data_detail::DecodeCompactComposite(types_[lhs_col], lhs_sv);
    const Value b = tuple_data_detail::DecodeCompactComposite(
        rhs_layout.types_[rhs_col], rhs_sv);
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
      case TypeId::JSONPATH:
      case TypeId::VECTOR:
      case TypeId::GEOMETRY:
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
      case TypeId::JSONPATH:
      case TypeId::VECTOR:
      case TypeId::GEOMETRY:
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
    const uint8_t* compact_row, std::span<const SortOrderSpec> order_specs,
    size_t col_offset) const {
  for (size_t c = 0; c < order_specs.size(); ++c) {
    const size_t col = col_offset + c;
    const TypeId tid = types_[col].id;
    const bool lhs_null =
        (tid == TypeId::SQL_NULL) || key_vecs[c].IsNull(row_idx);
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
          cmp = tuple_data_detail::CompareNonNullFixed<T>(
              tuple_data_detail::ReadVectorFixed<T>(v, row_idx),
              tuple_data_detail::ReadPod<StorageT>(rhs_cell));
        })) {
      if (tid == TypeId::TEXT || tid == TypeId::BYTEA) {
        cmp = tuple_data_detail::CompareUnsignedBytes(
            tuple_data_detail::ReadVectorVarLen(v, row_idx),
            CompactStringSlot::ReadView(rhs_cell));
      } else if (tid == TypeId::JSONB) {
        cmp = jsonb::CompareBinary(
            tuple_data_detail::ReadVectorVarLen(v, row_idx),
            CompactStringSlot::ReadView(rhs_cell));
      } else if (tid == TypeId::VECTOR) {
        cmp = vector_codec::CompareVectorBytes(
            tuple_data_detail::ReadVectorVarLen(v, row_idx),
            CompactStringSlot::ReadView(rhs_cell));
      } else if (tid == TypeId::GEOMETRY) {
        cmp = geometry_codec::CompareGeometryBytes(
            tuple_data_detail::ReadVectorVarLen(v, row_idx),
            CompactStringSlot::ReadView(rhs_cell));
      } else if (types_[col].IsComposite()) {
        const Value a = v.GetValue(row_idx);
        const Value b = tuple_data_detail::DecodeCompactComposite(
            types_[col], CompactStringSlot::ReadView(rhs_cell));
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
  const bool rhs_null =
      (rhs.type().id == TypeId::SQL_NULL) || rhs.IsNull(rhs_row);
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
        cmp = tuple_data_detail::CompareNonNullFixed<T>(
            tuple_data_detail::ReadVectorFixed<T>(lhs, lhs_row),
            tuple_data_detail::ReadVectorFixed<T>(rhs, rhs_row));
      })) {
    if (tid == TypeId::TEXT || tid == TypeId::BYTEA) {
      cmp = tuple_data_detail::CompareUnsignedBytes(
          tuple_data_detail::ReadVectorVarLen(lhs, lhs_row),
          tuple_data_detail::ReadVectorVarLen(rhs, rhs_row));
    } else if (tid == TypeId::JSONB) {
      cmp = jsonb::CompareBinary(
          tuple_data_detail::ReadVectorVarLen(lhs, lhs_row),
          tuple_data_detail::ReadVectorVarLen(rhs, rhs_row));
    } else if (tid == TypeId::VECTOR) {
      cmp = vector_codec::CompareVectorBytes(
          tuple_data_detail::ReadVectorVarLen(lhs, lhs_row),
          tuple_data_detail::ReadVectorVarLen(rhs, rhs_row));
    } else if (tid == TypeId::GEOMETRY) {
      cmp = geometry_codec::CompareGeometryBytes(
          tuple_data_detail::ReadVectorVarLen(lhs, lhs_row),
          tuple_data_detail::ReadVectorVarLen(rhs, rhs_row));
    } else if (tid == TypeId::ARRAY || tid == TypeId::STRUCT) {
      cmp =
          CompareNonNullPgValues(lhs.GetValue(lhs_row), rhs.GetValue(rhs_row));
    }
  }

  return is_desc ? -cmp : cmp;
}

// =============================================================================
// RowLayout Equality (Vector-to-Compact & Compact-to-Compact)
// =============================================================================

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
          eq = tuple_data_detail::EqualNonNullFixed<T>(
              tuple_data_detail::ReadPod<StorageT>(slot),
              tuple_data_detail::ReadVectorFixed<T>(vec, vec_row));
        })) {
      if (!eq) {
        return false;
      }
      continue;
    }

    if (tid == TypeId::TEXT || tid == TypeId::BYTEA || tid == TypeId::VECTOR ||
        tid == TypeId::JSONPATH) {
      const std::string_view rhs_sv =
          tuple_data_detail::ReadVectorVarLen(vec, vec_row);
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
      if (jsonb::CompareBinary(
              CompactStringSlot::ReadView(slot),
              tuple_data_detail::ReadVectorVarLen(vec, vec_row)) != 0) {
        return false;
      }
    } else if (tid == TypeId::GEOMETRY) {
      if (geometry_codec::CompareGeometryBytes(
              CompactStringSlot::ReadView(slot),
              tuple_data_detail::ReadVectorVarLen(vec, vec_row)) != 0) {
        return false;
      }
    } else if (types_[c].IsComposite()) {
      const Value a = tuple_data_detail::DecodeCompactComposite(
          types_[c], CompactStringSlot::ReadView(slot));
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
          eq = tuple_data_detail::EqualNonNullFixed<T>(
              tuple_data_detail::ReadPod<StorageT>(slot),
              fmt.GetData<StorageT>()[phys]);
        })) {
      if (!eq) {
        return false;
      }
      continue;
    }

    if (tid == TypeId::TEXT || tid == TypeId::BYTEA || tid == TypeId::VECTOR ||
        tid == TypeId::JSONPATH) {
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
    } else if (tid == TypeId::GEOMETRY) {
      if (geometry_codec::CompareGeometryBytes(
              CompactStringSlot::ReadView(slot),
              fmt.GetData<std::string_view>()[phys]) != 0) {
        return false;
      }
    } else if (types_[c].IsComposite()) {
      const Value a = tuple_data_detail::DecodeCompactComposite(
          types_[c], CompactStringSlot::ReadView(slot));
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
          eq = tuple_data_detail::EqualNonNullFixed<T>(
              tuple_data_detail::ReadPod<StorageT>(lhs_slot),
              tuple_data_detail::ReadPod<StorageT>(rhs_slot));
        })) {
      if (!eq) {
        return false;
      }
      continue;
    }

    if (tid == TypeId::TEXT || tid == TypeId::BYTEA || tid == TypeId::VECTOR ||
        tid == TypeId::JSONPATH) {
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
    } else if (tid == TypeId::GEOMETRY) {
      if (geometry_codec::CompareGeometryBytes(
              CompactStringSlot::ReadView(lhs_slot),
              CompactStringSlot::ReadView(rhs_slot)) != 0) {
        return false;
      }
    } else if (types_[c].IsComposite()) {
      const std::string_view lhs_sv = CompactStringSlot::ReadView(lhs_slot);
      const std::string_view rhs_sv = CompactStringSlot::ReadView(rhs_slot);
      if (lhs_sv != rhs_sv) {
        const Value a =
            tuple_data_detail::DecodeCompactComposite(types_[c], lhs_sv);
        const Value b =
            tuple_data_detail::DecodeCompactComposite(types_[c], rhs_sv);
        if (CompareNonNullPgValues(a, b) != 0) {
          return false;
        }
      }
    }
  }

  return true;
}

}  // namespace rocksql
