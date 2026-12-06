// =============================================================================
// execution/tuple_data_collection.cpp — Compact Row Layout & Block Tuple Store
// =============================================================================

#include "execution/tuple_data_collection.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <utility>

#include "common/composite_codec.hpp"
#include "common/hash_utils.hpp"
#include "common/jsonb_utils.hpp"
#include "execution/tuple_utils.hpp"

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
// Canonical SIMD XXH3_64bits Hashing Helpers
// -----------------------------------------------------------------------------
//
// All five `RowLayout` hash paths (`HashChunkRowRange`, `HashVectorTuple`,
// `HashVectorTupleBatch`, `HashCompactRowRange`, `HashCompactRowCols`) and
// `MixCompositeValue` funnel through these exact helpers so vector-side and
// compact-row-side 64-bit hashes remain bit-for-bit identical while providing
// full 64-bit avalanche for SwissTable salt (`hash >> 57`), spill partitioning
// (`(hash >> 32) % P`), and `BlockedBloomFilter`.

constexpr uint64_t kHashInitConstant = 0x517cc1b727220a95ULL;
constexpr uint64_t kNullMixTag = 0x9e3779b97f4a7c15ULL;
constexpr uint64_t kNonNullMixTag = 0x2545f4914f6cdd1dULL;

[[nodiscard]] inline uint64_t HashInit(uint64_t seed) noexcept {
  return HashRawBytes64(&kHashInitConstant, sizeof(kHashInitConstant), seed);
}

[[nodiscard]] inline uint64_t HashFinalize(uint64_t h, uint64_t seed) noexcept {
  return HashRawBytes64(&h, sizeof(h), seed);
}

inline void MixU64(uint64_t* h, uint64_t v) noexcept {
  *h = HashRawBytes64(&v, sizeof(v), *h);
}

inline void MixNull(uint64_t* h, size_t col_idx) noexcept {
  MixU64(h, kNullMixTag ^ (static_cast<uint64_t>(col_idx) * kHashInitConstant));
}

inline void MixFloat8(uint64_t* h, double val) noexcept {
  uint64_t bits = 0;
  if (std::isnan(val)) {
    // Canonical quiet NaN bit pattern so all NaN representations hash identically.
    bits = 0x7ff8000000000000ULL;
  } else if (val == 0.0) {
    // Normalize -0.0 and +0.0 to identical canonical zero bits.
    bits = 0ULL;
  } else {
    std::memcpy(&bits, &val, sizeof(bits));
  }
  MixU64(h, bits);
}

inline void MixInt128(uint64_t* h, Int128 val) noexcept {
  const UInt128 u = static_cast<UInt128>(val);
  const uint64_t words[2] = {static_cast<uint64_t>(u),
                             static_cast<uint64_t>(u >> 64)};
  *h = HashRawBytes64(words, sizeof(words), *h);
}

inline void MixInterval(uint64_t* h, const PgInterval& iv) noexcept {
  // Hash PostgreSQL's canonical 128-bit total-microsecond representation so
  // `INTERVAL '1 mon'` and `INTERVAL '30 days'` always produce identical hashes.
  MixInt128(h, IntervalTotalUsecs(iv));
}

inline void MixUuid(uint64_t* h, const PgUuid& uuid) noexcept {
  *h = HashRawBytes64(uuid.bytes.data(), uuid.bytes.size(), *h);
}

inline void MixBytes(uint64_t* h, std::string_view sv) noexcept {
  // Mix exact length first so adjacent column boundaries ("a","bc") vs
  // ("ab","c") can never collide, then hash payload in one SIMD XXH3 pass.
  MixU64(h, static_cast<uint64_t>(sv.size()));
  if (!sv.empty()) {
    *h = HashRawBytes64(sv.data(), sv.size(), *h);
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
    switch (elem.Type().id) {
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        break;
      case TypeId::BOOLEAN:
        MixU64(h, elem.GetBool() ? 1ULL : 0ULL);
        break;
      case TypeId::INT4:
        MixU64(h, static_cast<uint64_t>(static_cast<uint32_t>(elem.GetInt4())));
        break;
      case TypeId::DATE:
        MixU64(h, static_cast<uint64_t>(static_cast<uint32_t>(elem.GetDate())));
        break;
      case TypeId::INT8:
        MixU64(h, static_cast<uint64_t>(elem.GetInt8()));
        break;
      case TypeId::TIMESTAMP:
        MixU64(h, static_cast<uint64_t>(elem.GetTimestamp()));
        break;
      case TypeId::TIMESTAMPTZ:
        MixU64(h, static_cast<uint64_t>(elem.GetTimestampTz()));
        break;
      case TypeId::FLOAT8:
        MixFloat8(h, elem.GetFloat8());
        break;
      case TypeId::NUMERIC:
        MixInt128(h, elem.GetNumeric());
        break;
      case TypeId::INTERVAL:
        MixInterval(h, elem.GetInterval());
        break;
      case TypeId::UUID:
        MixUuid(h, elem.GetUuid());
        break;
      case TypeId::TEXT:
        MixBytes(h, elem.GetText());
        break;
      case TypeId::BYTEA:
        MixBytes(h, elem.GetBytea());
        break;
      case TypeId::JSONB:
        MixJsonb(h, elem.GetJsonb(), jsonb_scratch);
        break;
      case TypeId::ARRAY:
      case TypeId::STRUCT:
        MixCompositeValue(h, elem, jsonb_scratch);
        break;
    }
  }
}

[[nodiscard]] Value DecodeCompactComposite(const LogicalType& type,
                                           std::string_view bytes) {
  auto res = DecodeCompositeCell(type, bytes);
  assert(res.ok() && "Corrupt composite cell in compact row");
  return res.ok() ? std::move(res).value() : Value::Null(type);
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

// Writes a single raw fixed-width or varlen value from `src` into a `Vector`
// at `dst_row`.
void WriteCompactCellToVector(const RowLayout& layout, const uint8_t* row,
                              size_t col, Vector* dst_vec, size_t dst_row) {
  if (RowLayout::IsNull(row, col)) {
    dst_vec->SetNull(dst_row);
    return;
  }

  switch (layout.types()[col].id) {
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      dst_vec->SetNull(dst_row);
      return;
    case TypeId::BOOLEAN:
      dst_vec->SetBool(dst_row, layout.GetBool(row, col));
      return;
    case TypeId::INT4:
      dst_vec->SetInt4(dst_row, layout.GetInt4(row, col));
      return;
    case TypeId::INT8:
      dst_vec->SetInt8(dst_row, layout.GetInt8(row, col));
      return;
    case TypeId::FLOAT8:
      dst_vec->SetFloat8(dst_row, layout.GetFloat8(row, col));
      return;
    case TypeId::TEXT:
      dst_vec->SetText(dst_row, layout.GetStringView(row, col));
      return;
    case TypeId::NUMERIC:
      dst_vec->SetNumeric(dst_row, layout.GetNumeric(row, col));
      return;
    case TypeId::DATE:
      dst_vec->SetDate(dst_row, layout.GetDate(row, col));
      return;
    case TypeId::TIMESTAMP:
      dst_vec->SetTimestamp(dst_row, layout.GetTimestamp(row, col));
      return;
    case TypeId::TIMESTAMPTZ:
      dst_vec->SetTimestampTz(dst_row, layout.GetTimestampTz(row, col));
      return;
    case TypeId::INTERVAL:
      dst_vec->SetInterval(dst_row, layout.GetInterval(row, col));
      return;
    case TypeId::UUID:
      dst_vec->SetUuid(dst_row, layout.GetUuid(row, col));
      return;
    case TypeId::BYTEA:
      dst_vec->SetBytea(dst_row, layout.GetStringView(row, col));
      return;
    case TypeId::JSONB:
      dst_vec->SetJsonb(dst_row, layout.GetStringView(row, col));
      return;
    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      const Value decoded = DecodeCompactComposite(
          layout.types()[col], layout.GetStringView(row, col));
      dst_vec->SetValue(dst_row, decoded);
      return;
    }
  }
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
  switch (id) {
    case TypeId::INVALID:
    case TypeId::SQL_NULL:
      return 0;
    case TypeId::BOOLEAN:
      return 1;
    case TypeId::INT4:
    case TypeId::DATE:
      return 4;
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      return 8;
    case TypeId::NUMERIC:
    case TypeId::INTERVAL:
    case TypeId::UUID:
      return 16;
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      return CompactStringSlot::kSlotBytes;
  }
  return 0;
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
  switch (types_[col].id) {
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      cmp = 0;
      break;

    case TypeId::BOOLEAN: {
      const bool a = GetBool(lhs, col);
      const bool b = GetBool(rhs, col);
      cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
      break;
    }

    case TypeId::INT4:
    case TypeId::DATE: {
      const int32_t a = GetInt4(lhs, col);
      const int32_t b = GetInt4(rhs, col);
      cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
      break;
    }

    case TypeId::INT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ: {
      const int64_t a = GetInt8(lhs, col);
      const int64_t b = GetInt8(rhs, col);
      cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
      break;
    }

    case TypeId::NUMERIC: {
      const Int128 a = GetNumeric(lhs, col);
      const Int128 b = GetNumeric(rhs, col);
      cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
      break;
    }

    case TypeId::FLOAT8: {
      // PostgreSQL total order for float8: `-Inf < finite < +Inf < NaN`,
      // `-0.0 == +0.0`, and `NaN == NaN`.
      const double a = GetFloat8(lhs, col);
      const double b = GetFloat8(rhs, col);
      const bool a_nan = std::isnan(a);
      const bool b_nan = std::isnan(b);
      if (a_nan || b_nan) {
        cmp = (a_nan && b_nan) ? 0 : (a_nan ? 1 : -1);
      } else {
        cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
      }
      break;
    }

    case TypeId::INTERVAL:
      cmp = ComparePgInterval(GetInterval(lhs, col), GetInterval(rhs, col));
      break;

    case TypeId::UUID:
      cmp = ComparePgUuid(GetUuid(lhs, col), GetUuid(rhs, col));
      break;

    case TypeId::TEXT:
    case TypeId::BYTEA: {
      const uint8_t* lhs_slot = lhs + col_offsets_[col];
      const uint8_t* rhs_slot = rhs + col_offsets_[col];
      const uint32_t lhs_len = CompactStringSlot::ReadLength(lhs_slot);
      const uint32_t rhs_len = CompactStringSlot::ReadLength(rhs_slot);

      // Fast-path 4-byte unsigned prefix check using `std::memcmp` (endian-safe)
      // avoids dereferencing out-of-line heap pointers on early mismatches.
      if (lhs_len >= 4 && rhs_len >= 4) {
        const int prefix_cmp = std::memcmp(lhs_slot + 4, rhs_slot + 4, 4);
        if (prefix_cmp != 0) {
          cmp = (prefix_cmp < 0) ? -1 : 1;
          break;
        }
      }

      cmp = CompareUnsignedBytes(CompactStringSlot::ReadView(lhs_slot),
                                 CompactStringSlot::ReadView(rhs_slot));
      break;
    }

    case TypeId::JSONB:
      // Never short-circuit JSONB on raw byte length or prefix because
      // `1` and `1.0` have distinct raw bytes/lengths yet compare equal.
      cmp = jsonb::CompareBinary(GetStringView(lhs, col),
                                    GetStringView(rhs, col));
      break;

    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      const std::string_view lhs_sv = GetStringView(lhs, col);
      const std::string_view rhs_sv = GetStringView(rhs, col);
      if (lhs_sv == rhs_sv) {
        cmp = 0;
      } else {
        const Value a = DecodeCompactComposite(types_[col], lhs_sv);
        const Value b = DecodeCompactComposite(types_[col], rhs_sv);
        cmp = CompareNonNullPgValues(a, b);
      }
      break;
    }
  }

  return is_desc ? -cmp : cmp;
}

int RowLayout::CompareNonNullCells(const RowLayout& rhs_layout,
                                   const uint8_t* lhs, size_t lhs_col,
                                   const uint8_t* rhs, size_t rhs_col) const {
  switch (types_[lhs_col].id) {
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return 0;

    case TypeId::BOOLEAN: {
      const bool a = GetBool(lhs, lhs_col);
      const bool b = rhs_layout.GetBool(rhs, rhs_col);
      return (a < b) ? -1 : ((a > b) ? 1 : 0);
    }

    case TypeId::INT4:
    case TypeId::DATE: {
      const int32_t a = GetInt4(lhs, lhs_col);
      const int32_t b = rhs_layout.GetInt4(rhs, rhs_col);
      return (a < b) ? -1 : ((a > b) ? 1 : 0);
    }

    case TypeId::INT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ: {
      const int64_t a = GetInt8(lhs, lhs_col);
      const int64_t b = rhs_layout.GetInt8(rhs, rhs_col);
      return (a < b) ? -1 : ((a > b) ? 1 : 0);
    }

    case TypeId::NUMERIC: {
      const Int128 a = GetNumeric(lhs, lhs_col);
      const Int128 b = rhs_layout.GetNumeric(rhs, rhs_col);
      return (a < b) ? -1 : ((a > b) ? 1 : 0);
    }

    case TypeId::FLOAT8: {
      const double a = GetFloat8(lhs, lhs_col);
      const double b = rhs_layout.GetFloat8(rhs, rhs_col);
      const bool a_nan = std::isnan(a);
      const bool b_nan = std::isnan(b);
      if (a_nan || b_nan) {
        return (a_nan && b_nan) ? 0 : (a_nan ? 1 : -1);
      }
      return (a < b) ? -1 : ((a > b) ? 1 : 0);
    }

    case TypeId::INTERVAL:
      return ComparePgInterval(GetInterval(lhs, lhs_col),
                               rhs_layout.GetInterval(rhs, rhs_col));

    case TypeId::UUID:
      return ComparePgUuid(GetUuid(lhs, lhs_col),
                           rhs_layout.GetUuid(rhs, rhs_col));

    case TypeId::TEXT:
    case TypeId::BYTEA:
      return CompareUnsignedBytes(GetStringView(lhs, lhs_col),
                                  rhs_layout.GetStringView(rhs, rhs_col));

    case TypeId::JSONB:
      return jsonb::CompareBinary(GetStringView(lhs, lhs_col),
                                     rhs_layout.GetStringView(rhs, rhs_col));

    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      const std::string_view lhs_sv = GetStringView(lhs, lhs_col);
      const std::string_view rhs_sv = rhs_layout.GetStringView(rhs, rhs_col);
      if (lhs_sv == rhs_sv) {
        return 0;
      }
      const Value a = DecodeCompactComposite(types_[lhs_col], lhs_sv);
      const Value b =
          DecodeCompactComposite(rhs_layout.types_[rhs_col], rhs_sv);
      return CompareNonNullPgValues(a, b);
    }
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
    switch (tid) {
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        break;
      case TypeId::BOOLEAN: {
        const bool a = v.GetBool(row_idx);
        const bool b = GetBool(compact_row, col);
        cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
        break;
      }
      case TypeId::INT4: {
        const int32_t a = v.GetInt4(row_idx);
        const int32_t b = GetInt4(compact_row, col);
        cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
        break;
      }
      case TypeId::DATE: {
        const int32_t a = v.GetDate(row_idx);
        const int32_t b = GetDate(compact_row, col);
        cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
        break;
      }
      case TypeId::INT8: {
        const int64_t a = v.GetInt8(row_idx);
        const int64_t b = GetInt8(compact_row, col);
        cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
        break;
      }
      case TypeId::TIMESTAMP: {
        const int64_t a = v.GetTimestamp(row_idx);
        const int64_t b = GetTimestamp(compact_row, col);
        cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
        break;
      }
      case TypeId::TIMESTAMPTZ: {
        const int64_t a = v.GetTimestampTz(row_idx);
        const int64_t b = GetTimestampTz(compact_row, col);
        cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
        break;
      }
      case TypeId::NUMERIC: {
        const Int128 a = v.GetNumeric(row_idx);
        const Int128 b = GetNumeric(compact_row, col);
        cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
        break;
      }
      case TypeId::FLOAT8: {
        const double a = v.GetFloat8(row_idx);
        const double b = GetFloat8(compact_row, col);
        const bool a_nan = std::isnan(a);
        const bool b_nan = std::isnan(b);
        if (a_nan || b_nan) {
          cmp = (a_nan && b_nan) ? 0 : (a_nan ? 1 : -1);
        } else {
          cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
        }
        break;
      }
      case TypeId::INTERVAL:
        cmp = ComparePgInterval(v.GetInterval(row_idx),
                                GetInterval(compact_row, col));
        break;
      case TypeId::UUID:
        cmp = ComparePgUuid(v.GetUuid(row_idx), GetUuid(compact_row, col));
        break;
      case TypeId::TEXT:
        cmp = CompareUnsignedBytes(v.GetText(row_idx),
                                   GetStringView(compact_row, col));
        break;
      case TypeId::BYTEA:
        cmp = CompareUnsignedBytes(v.GetBytea(row_idx),
                                   GetStringView(compact_row, col));
        break;
      case TypeId::JSONB:
        cmp = jsonb::CompareBinary(v.GetJsonb(row_idx),
                                      GetStringView(compact_row, col));
        break;
      case TypeId::ARRAY:
      case TypeId::STRUCT: {
        const Value a = v.GetValue(row_idx);
        const Value b =
            DecodeCompactComposite(types_[col], GetStringView(compact_row, col));
        cmp = CompareNonNullPgValues(a, b);
        break;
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
  switch (tid) {
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      break;
    case TypeId::BOOLEAN: {
      const bool a = lhs.GetBool(lhs_row);
      const bool b = rhs.GetBool(rhs_row);
      cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
      break;
    }
    case TypeId::INT4: {
      const int32_t a = lhs.GetInt4(lhs_row);
      const int32_t b = rhs.GetInt4(rhs_row);
      cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
      break;
    }
    case TypeId::DATE: {
      const int32_t a = lhs.GetDate(lhs_row);
      const int32_t b = rhs.GetDate(rhs_row);
      cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
      break;
    }
    case TypeId::INT8: {
      const int64_t a = lhs.GetInt8(lhs_row);
      const int64_t b = rhs.GetInt8(rhs_row);
      cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
      break;
    }
    case TypeId::TIMESTAMP: {
      const int64_t a = lhs.GetTimestamp(lhs_row);
      const int64_t b = rhs.GetTimestamp(rhs_row);
      cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
      break;
    }
    case TypeId::TIMESTAMPTZ: {
      const int64_t a = lhs.GetTimestampTz(lhs_row);
      const int64_t b = rhs.GetTimestampTz(rhs_row);
      cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
      break;
    }
    case TypeId::NUMERIC: {
      const Int128 a = lhs.GetNumeric(lhs_row);
      const Int128 b = rhs.GetNumeric(rhs_row);
      cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
      break;
    }
    case TypeId::FLOAT8: {
      const double a = lhs.GetFloat8(lhs_row);
      const double b = rhs.GetFloat8(rhs_row);
      const bool a_nan = std::isnan(a);
      const bool b_nan = std::isnan(b);
      if (a_nan || b_nan) {
        cmp = (a_nan && b_nan) ? 0 : (a_nan ? 1 : -1);
      } else {
        cmp = (a < b) ? -1 : ((a > b) ? 1 : 0);
      }
      break;
    }
    case TypeId::INTERVAL:
      cmp = ComparePgInterval(lhs.GetInterval(lhs_row),
                              rhs.GetInterval(rhs_row));
      break;
    case TypeId::UUID:
      cmp = ComparePgUuid(lhs.GetUuid(lhs_row), rhs.GetUuid(rhs_row));
      break;
    case TypeId::TEXT:
      cmp = CompareUnsignedBytes(lhs.GetText(lhs_row), rhs.GetText(rhs_row));
      break;
    case TypeId::BYTEA:
      cmp = CompareUnsignedBytes(lhs.GetBytea(lhs_row), rhs.GetBytea(rhs_row));
      break;
    case TypeId::JSONB:
      cmp = jsonb::CompareBinary(lhs.GetJsonb(lhs_row),
                                    rhs.GetJsonb(rhs_row));
      break;
    case TypeId::ARRAY:
    case TypeId::STRUCT:
      cmp = CompareNonNullPgValues(lhs.GetValue(lhs_row),
                                   rhs.GetValue(rhs_row));
      break;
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
    switch (tid) {
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        break;
      case TypeId::BOOLEAN:
        WritePod<uint8_t>(cell, vec.GetBool(row_idx) ? uint8_t{1} : uint8_t{0});
        break;
      case TypeId::INT4:
        WritePod<int32_t>(cell, vec.GetInt4(row_idx));
        break;
      case TypeId::DATE:
        WritePod<int32_t>(cell, vec.GetDate(row_idx));
        break;
      case TypeId::INT8:
        WritePod<int64_t>(cell, vec.GetInt8(row_idx));
        break;
      case TypeId::TIMESTAMP:
        WritePod<int64_t>(cell, vec.GetTimestamp(row_idx));
        break;
      case TypeId::TIMESTAMPTZ:
        WritePod<int64_t>(cell, vec.GetTimestampTz(row_idx));
        break;
      case TypeId::FLOAT8:
        WritePod<double>(cell, vec.GetFloat8(row_idx));
        break;
      case TypeId::NUMERIC:
        WritePod<Int128>(cell, vec.GetNumeric(row_idx));
        break;
      case TypeId::INTERVAL:
        WritePod<PgInterval>(cell, vec.GetInterval(row_idx));
        break;
      case TypeId::UUID:
        WritePod<PgUuid>(cell, vec.GetUuid(row_idx));
        break;
      case TypeId::TEXT:
      case TypeId::BYTEA:
      case TypeId::JSONB:
      case TypeId::ARRAY:
      case TypeId::STRUCT: {
        const std::string_view sv =
            types_[c].IsComposite()
                ? std::string_view(composite_bufs[c])
                : ((tid == TypeId::TEXT)
                       ? vec.GetText(row_idx)
                       : ((tid == TypeId::BYTEA) ? vec.GetBytea(row_idx)
                                                 : vec.GetJsonb(row_idx)));
        if (sv.size() <= CompactStringSlot::kInlineMaxBytes) {
          CompactStringSlot::WriteInline(cell, sv);
        } else {
          char* heap_dst = dst->varlen_arena.data() + arena_offset;
          std::memcpy(heap_dst, sv.data(), sv.size());
          CompactStringSlot::WriteOutOfLine(cell, sv, heap_dst);
          arena_offset += sv.size();
        }
        break;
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
    switch (types_[col].id) {
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        break;
      case TypeId::BOOLEAN:
        MixU64(&h, vec.GetBool(row_idx) ? 1ULL : 0ULL);
        break;
      case TypeId::INT4:
        MixU64(&h, static_cast<uint64_t>(static_cast<uint32_t>(
                       vec.GetInt4(row_idx))));
        break;
      case TypeId::DATE:
        MixU64(&h, static_cast<uint64_t>(static_cast<uint32_t>(
                       vec.GetDate(row_idx))));
        break;
      case TypeId::INT8:
        MixU64(&h, static_cast<uint64_t>(vec.GetInt8(row_idx)));
        break;
      case TypeId::TIMESTAMP:
        MixU64(&h, static_cast<uint64_t>(vec.GetTimestamp(row_idx)));
        break;
      case TypeId::TIMESTAMPTZ:
        MixU64(&h, static_cast<uint64_t>(vec.GetTimestampTz(row_idx)));
        break;
      case TypeId::FLOAT8:
        MixFloat8(&h, vec.GetFloat8(row_idx));
        break;
      case TypeId::NUMERIC:
        MixInt128(&h, vec.GetNumeric(row_idx));
        break;
      case TypeId::INTERVAL:
        MixInterval(&h, vec.GetInterval(row_idx));
        break;
      case TypeId::UUID:
        MixUuid(&h, vec.GetUuid(row_idx));
        break;
      case TypeId::TEXT:
        MixBytes(&h, vec.GetText(row_idx));
        break;
      case TypeId::BYTEA:
        MixBytes(&h, vec.GetBytea(row_idx));
        break;
      case TypeId::JSONB:
        MixJsonb(&h, vec.GetJsonb(row_idx), jsonb_scratch);
        break;
      case TypeId::ARRAY:
      case TypeId::STRUCT:
        MixCompositeValue(&h, vec.GetValue(row_idx), jsonb_scratch);
        break;
    }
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
    switch (types_[i].id) {
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        break;
      case TypeId::BOOLEAN:
        MixU64(&h, vec.GetBool(row_idx) ? 1ULL : 0ULL);
        break;
      case TypeId::INT4:
        MixU64(&h, static_cast<uint64_t>(static_cast<uint32_t>(
                       vec.GetInt4(row_idx))));
        break;
      case TypeId::DATE:
        MixU64(&h, static_cast<uint64_t>(static_cast<uint32_t>(
                       vec.GetDate(row_idx))));
        break;
      case TypeId::INT8:
        MixU64(&h, static_cast<uint64_t>(vec.GetInt8(row_idx)));
        break;
      case TypeId::TIMESTAMP:
        MixU64(&h, static_cast<uint64_t>(vec.GetTimestamp(row_idx)));
        break;
      case TypeId::TIMESTAMPTZ:
        MixU64(&h, static_cast<uint64_t>(vec.GetTimestampTz(row_idx)));
        break;
      case TypeId::FLOAT8:
        MixFloat8(&h, vec.GetFloat8(row_idx));
        break;
      case TypeId::NUMERIC:
        MixInt128(&h, vec.GetNumeric(row_idx));
        break;
      case TypeId::INTERVAL:
        MixInterval(&h, vec.GetInterval(row_idx));
        break;
      case TypeId::UUID:
        MixUuid(&h, vec.GetUuid(row_idx));
        break;
      case TypeId::TEXT:
        MixBytes(&h, vec.GetText(row_idx));
        break;
      case TypeId::BYTEA:
        MixBytes(&h, vec.GetBytea(row_idx));
        break;
      case TypeId::JSONB:
        MixJsonb(&h, vec.GetJsonb(row_idx), jsonb_scratch);
        break;
      case TypeId::ARRAY:
      case TypeId::STRUCT:
        MixCompositeValue(&h, vec.GetValue(row_idx), jsonb_scratch);
        break;
    }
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

  // Step 1: Seed every row's rolling hash state identically to
  // `HashVectorTuple` / `HashCompactRowRange`.
  const uint64_t init_hash = HashInit(seed);
  for (size_t r = 0; r < count; ++r) {
    out_hashes[r] = init_hash;
  }

  UnifiedVectorFormat local_fmt;
  UnifiedVectorFormat* fmt = (fmt_scratch != nullptr) ? fmt_scratch : &local_fmt;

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
    const uint32_t* sel = fmt->sel;
    const bool all_valid = fmt->all_valid;

    // Helper for fixed-width and string-view columns: handles both the
    // branchless `all_valid` fast path and the nullable path, always mixing
    // `kNonNullMixTag` strictly before the column payload to preserve bit-exact
    // parity with `HashVectorTuple` and `HashCompactRowRange`.
    auto hash_typed_column = [&]<typename ElemT, typename MixFn>(MixFn mix_fn) {
      const auto* data = fmt->GetData<ElemT>();
      if (all_valid) {
        for (size_t r = 0; r < count; ++r) {
          MixU64(&out_hashes[r], kNonNullMixTag);
          mix_fn(&out_hashes[r], data[sel[r]]);
        }
      } else {
        for (size_t r = 0; r < count; ++r) {
          const uint32_t phys = sel[r];
          if (!fmt->IsValid(phys)) {
            MixNull(&out_hashes[r], col);
            continue;
          }
          MixU64(&out_hashes[r], kNonNullMixTag);
          mix_fn(&out_hashes[r], data[phys]);
        }
      }
    };

    switch (tid) {
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        break;
      case TypeId::BOOLEAN:
        hash_typed_column.template operator()<uint8_t>(
            [](uint64_t* h, uint8_t v) noexcept {
              MixU64(h, v != 0 ? 1ULL : 0ULL);
            });
        break;
      case TypeId::INT4:
      case TypeId::DATE:
        // Zero-extend 32-bit signed values via `uint32_t` (never sign-extend!)
        // to stay bit-exact with `HashVectorTuple` and `HashCompactRowRange`.
        hash_typed_column.template operator()<int32_t>(
            [](uint64_t* h, int32_t v) noexcept {
              MixU64(h, static_cast<uint64_t>(static_cast<uint32_t>(v)));
            });
        break;
      case TypeId::INT8:
      case TypeId::TIMESTAMP:
      case TypeId::TIMESTAMPTZ:
        hash_typed_column.template operator()<int64_t>(
            [](uint64_t* h, int64_t v) noexcept {
              MixU64(h, static_cast<uint64_t>(v));
            });
        break;
      case TypeId::FLOAT8:
        hash_typed_column.template operator()<double>(
            [](uint64_t* h, double v) noexcept { MixFloat8(h, v); });
        break;
      case TypeId::NUMERIC:
        hash_typed_column.template operator()<Int128>(
            [](uint64_t* h, Int128 v) noexcept { MixInt128(h, v); });
        break;
      case TypeId::INTERVAL:
        hash_typed_column.template operator()<PgInterval>(
            [](uint64_t* h, const PgInterval& v) noexcept {
              MixInterval(h, v);
            });
        break;
      case TypeId::UUID:
        hash_typed_column.template operator()<PgUuid>(
            [](uint64_t* h, const PgUuid& v) noexcept { MixUuid(h, v); });
        break;
      case TypeId::TEXT:
      case TypeId::BYTEA:
        hash_typed_column.template operator()<std::string_view>(
            [](uint64_t* h, std::string_view sv) noexcept { MixBytes(h, sv); });
        break;
      case TypeId::JSONB:
        hash_typed_column.template operator()<std::string_view>(
            [jsonb_scratch](uint64_t* h, std::string_view sv) {
              MixJsonb(h, sv, jsonb_scratch);
            });
        break;
      case TypeId::ARRAY:
      case TypeId::STRUCT:
        // Composite `GetValue` expects the *logical* row index `r` (not `phys`)
        // so `DICTIONARY`-sliced `ARRAY`/`STRUCT` vectors apply `sel_` once.
        for (size_t r = 0; r < count; ++r) {
          if (!fmt->IsValid(sel[r])) {
            MixNull(&out_hashes[r], col);
            continue;
          }
          MixU64(&out_hashes[r], kNonNullMixTag);
          MixCompositeValue(&out_hashes[r], vec.GetValue(r), jsonb_scratch);
        }
        break;
    }
  }

  // Step 3: Final XXH3 avalanche pass matching `HashVectorTuple`.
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
    switch (types_[col].id) {
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        break;
      case TypeId::BOOLEAN:
        MixU64(&h, GetBool(row, col) ? 1ULL : 0ULL);
        break;
      case TypeId::INT4:
      case TypeId::DATE:
        MixU64(&h, static_cast<uint64_t>(
                       static_cast<uint32_t>(GetInt4(row, col))));
        break;
      case TypeId::INT8:
      case TypeId::TIMESTAMP:
      case TypeId::TIMESTAMPTZ:
        MixU64(&h, static_cast<uint64_t>(GetInt8(row, col)));
        break;
      case TypeId::FLOAT8:
        MixFloat8(&h, GetFloat8(row, col));
        break;
      case TypeId::NUMERIC:
        MixInt128(&h, GetNumeric(row, col));
        break;
      case TypeId::INTERVAL:
        MixInterval(&h, GetInterval(row, col));
        break;
      case TypeId::UUID:
        MixUuid(&h, GetUuid(row, col));
        break;
      case TypeId::TEXT:
      case TypeId::BYTEA:
        MixBytes(&h, GetStringView(row, col));
        break;
      case TypeId::JSONB:
        MixJsonb(&h, GetStringView(row, col), jsonb_scratch);
        break;
      case TypeId::ARRAY:
      case TypeId::STRUCT: {
        const Value decoded =
            DecodeCompactComposite(types_[col], GetStringView(row, col));
        MixCompositeValue(&h, decoded, jsonb_scratch);
        break;
      }
    }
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
    switch (types_[col].id) {
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        break;
      case TypeId::BOOLEAN:
        MixU64(&h, GetBool(row, col) ? 1ULL : 0ULL);
        break;
      case TypeId::INT4:
      case TypeId::DATE:
        MixU64(&h, static_cast<uint64_t>(
                       static_cast<uint32_t>(GetInt4(row, col))));
        break;
      case TypeId::INT8:
      case TypeId::TIMESTAMP:
      case TypeId::TIMESTAMPTZ:
        MixU64(&h, static_cast<uint64_t>(GetInt8(row, col)));
        break;
      case TypeId::FLOAT8:
        MixFloat8(&h, GetFloat8(row, col));
        break;
      case TypeId::NUMERIC:
        MixInt128(&h, GetNumeric(row, col));
        break;
      case TypeId::INTERVAL:
        MixInterval(&h, GetInterval(row, col));
        break;
      case TypeId::UUID:
        MixUuid(&h, GetUuid(row, col));
        break;
      case TypeId::TEXT:
      case TypeId::BYTEA:
        MixBytes(&h, GetStringView(row, col));
        break;
      case TypeId::JSONB:
        MixJsonb(&h, GetStringView(row, col), jsonb_scratch);
        break;
      case TypeId::ARRAY:
      case TypeId::STRUCT: {
        const Value decoded =
            DecodeCompactComposite(types_[col], GetStringView(row, col));
        MixCompositeValue(&h, decoded, jsonb_scratch);
        break;
      }
    }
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

    switch (tid) {
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        break;
      case TypeId::BOOLEAN:
        if (GetBool(compact_row, c) != vec.GetBool(vec_row)) {
          return false;
        }
        break;
      case TypeId::INT4:
        if (GetInt4(compact_row, c) != vec.GetInt4(vec_row)) {
          return false;
        }
        break;
      case TypeId::DATE:
        if (GetDate(compact_row, c) != vec.GetDate(vec_row)) {
          return false;
        }
        break;
      case TypeId::INT8:
        if (GetInt8(compact_row, c) != vec.GetInt8(vec_row)) {
          return false;
        }
        break;
      case TypeId::TIMESTAMP:
        if (GetTimestamp(compact_row, c) != vec.GetTimestamp(vec_row)) {
          return false;
        }
        break;
      case TypeId::TIMESTAMPTZ:
        if (GetTimestampTz(compact_row, c) != vec.GetTimestampTz(vec_row)) {
          return false;
        }
        break;
      case TypeId::FLOAT8: {
        const double a = GetFloat8(compact_row, c);
        const double b = vec.GetFloat8(vec_row);
        if (!((std::isnan(a) && std::isnan(b)) || a == b)) {
          return false;
        }
        break;
      }
      case TypeId::NUMERIC:
        if (GetNumeric(compact_row, c) != vec.GetNumeric(vec_row)) {
          return false;
        }
        break;
      case TypeId::INTERVAL:
        if (ComparePgInterval(GetInterval(compact_row, c),
                              vec.GetInterval(vec_row)) != 0) {
          return false;
        }
        break;
      case TypeId::UUID:
        if (GetUuid(compact_row, c) != vec.GetUuid(vec_row)) {
          return false;
        }
        break;
      case TypeId::TEXT:
      case TypeId::BYTEA: {
        const std::string_view rhs_sv = (tid == TypeId::TEXT)
                                            ? vec.GetText(vec_row)
                                            : vec.GetBytea(vec_row);
        const uint8_t* slot = compact_row + col_offsets_[c];
        const uint32_t lhs_len = CompactStringSlot::ReadLength(slot);
        if (lhs_len != rhs_sv.size()) {
          return false;
        }
        if (lhs_len == 0) {
          break;
        }
        if (lhs_len > CompactStringSlot::kInlineMaxBytes &&
            std::memcmp(slot + 4, rhs_sv.data(), 4) != 0) {
          return false;
        }
        const std::string_view lhs_sv = CompactStringSlot::ReadView(slot);
        if (std::memcmp(lhs_sv.data(), rhs_sv.data(), lhs_len) != 0) {
          return false;
        }
        break;
      }
      case TypeId::JSONB:
        if (jsonb::CompareBinary(GetStringView(compact_row, c),
                                    vec.GetJsonb(vec_row)) != 0) {
          return false;
        }
        break;
      case TypeId::ARRAY:
      case TypeId::STRUCT: {
        const Value a =
            DecodeCompactComposite(types_[c], GetStringView(compact_row, c));
        const Value b = vec.GetValue(vec_row);
        if (CompareNonNullPgValues(a, b) != 0) {
          return false;
        }
        break;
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

    switch (tid) {
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        break;
      case TypeId::BOOLEAN:
        if (GetBool(lhs, c) != GetBool(rhs, c)) {
          return false;
        }
        break;
      case TypeId::INT4:
      case TypeId::DATE:
        if (GetInt4(lhs, c) != GetInt4(rhs, c)) {
          return false;
        }
        break;
      case TypeId::INT8:
      case TypeId::TIMESTAMP:
      case TypeId::TIMESTAMPTZ:
        if (GetInt8(lhs, c) != GetInt8(rhs, c)) {
          return false;
        }
        break;
      case TypeId::FLOAT8: {
        const double a = GetFloat8(lhs, c);
        const double b = GetFloat8(rhs, c);
        if (!((std::isnan(a) && std::isnan(b)) || a == b)) {
          return false;
        }
        break;
      }
      case TypeId::NUMERIC:
        if (GetNumeric(lhs, c) != GetNumeric(rhs, c)) {
          return false;
        }
        break;
      case TypeId::INTERVAL:
        if (ComparePgInterval(GetInterval(lhs, c), GetInterval(rhs, c)) != 0) {
          return false;
        }
        break;
      case TypeId::UUID:
        if (GetUuid(lhs, c) != GetUuid(rhs, c)) {
          return false;
        }
        break;
      case TypeId::TEXT:
      case TypeId::BYTEA: {
        const uint8_t* lhs_slot = lhs + col_offsets_[c];
        const uint8_t* rhs_slot = rhs + col_offsets_[c];
        const uint32_t lhs_len = CompactStringSlot::ReadLength(lhs_slot);
        const uint32_t rhs_len = CompactStringSlot::ReadLength(rhs_slot);
        if (lhs_len != rhs_len) {
          return false;
        }
        if (lhs_len == 0) {
          break;
        }
        if (lhs_len <= CompactStringSlot::kInlineMaxBytes) {
          if (std::memcmp(lhs_slot + 4, rhs_slot + 4, lhs_len) != 0) {
            return false;
          }
          break;
        }
        if (std::memcmp(lhs_slot + 4, rhs_slot + 4, 4) != 0) {
          return false;
        }
        const std::string_view a = CompactStringSlot::ReadView(lhs_slot);
        const std::string_view b = CompactStringSlot::ReadView(rhs_slot);
        if (std::memcmp(a.data(), b.data(), lhs_len) != 0) {
          return false;
        }
        break;
      }
      case TypeId::JSONB:
        if (jsonb::CompareBinary(GetStringView(lhs, c),
                                    GetStringView(rhs, c)) != 0) {
          return false;
        }
        break;
      case TypeId::ARRAY:
      case TypeId::STRUCT: {
        const std::string_view lhs_sv = GetStringView(lhs, c);
        const std::string_view rhs_sv = GetStringView(rhs, c);
        if (lhs_sv != rhs_sv) {
          const Value a = DecodeCompactComposite(types_[c], lhs_sv);
          const Value b = DecodeCompactComposite(types_[c], rhs_sv);
          if (CompareNonNullPgValues(a, b) != 0) {
            return false;
          }
        }
        break;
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

    switch (tid) {
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        break;
      case TypeId::BOOLEAN: {
        const uint8_t b = vec.GetBool(row_idx) ? 1 : 0;
        out->push_back(static_cast<char>(b));
        break;
      }
      case TypeId::INT4: {
        const int32_t v = vec.GetInt4(row_idx);
        out->append(reinterpret_cast<const char*>(&v), sizeof(v));
        break;
      }
      case TypeId::DATE: {
        const int32_t v = vec.GetDate(row_idx);
        out->append(reinterpret_cast<const char*>(&v), sizeof(v));
        break;
      }
      case TypeId::INT8: {
        const int64_t v = vec.GetInt8(row_idx);
        out->append(reinterpret_cast<const char*>(&v), sizeof(v));
        break;
      }
      case TypeId::TIMESTAMP: {
        const int64_t v = vec.GetTimestamp(row_idx);
        out->append(reinterpret_cast<const char*>(&v), sizeof(v));
        break;
      }
      case TypeId::TIMESTAMPTZ: {
        const int64_t v = vec.GetTimestampTz(row_idx);
        out->append(reinterpret_cast<const char*>(&v), sizeof(v));
        break;
      }
      case TypeId::FLOAT8: {
        const double v = vec.GetFloat8(row_idx);
        out->append(reinterpret_cast<const char*>(&v), sizeof(v));
        break;
      }
      case TypeId::NUMERIC: {
        const Int128 v = vec.GetNumeric(row_idx);
        out->append(reinterpret_cast<const char*>(&v), sizeof(v));
        break;
      }
      case TypeId::INTERVAL: {
        const PgInterval v = vec.GetInterval(row_idx);
        out->append(reinterpret_cast<const char*>(&v), sizeof(v));
        break;
      }
      case TypeId::UUID: {
        const PgUuid v = vec.GetUuid(row_idx);
        out->append(reinterpret_cast<const char*>(&v), sizeof(v));
        break;
      }
      case TypeId::TEXT:
      case TypeId::BYTEA:
      case TypeId::JSONB:
      case TypeId::ARRAY:
      case TypeId::STRUCT: {
        std::string composite_buf;
        std::string_view sv;
        if (types_[c].IsComposite()) {
          EncodeCompositeCell(vec.GetValue(row_idx), &composite_buf);
          sv = composite_buf;
        } else {
          sv = (tid == TypeId::TEXT)
                   ? vec.GetText(row_idx)
                   : ((tid == TypeId::BYTEA) ? vec.GetBytea(row_idx)
                                             : vec.GetJsonb(row_idx));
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
        break;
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
      switch (tid) {
        case TypeId::BOOLEAN:
          dst->data(out_c).SetBool(dst_row, *ptr != 0);
          break;
        case TypeId::INT4:
          dst->data(out_c).SetInt4(dst_row, ReadPod<int32_t>(ptr));
          break;
        case TypeId::DATE:
          dst->data(out_c).SetDate(dst_row, ReadPod<int32_t>(ptr));
          break;
        case TypeId::INT8:
          dst->data(out_c).SetInt8(dst_row, ReadPod<int64_t>(ptr));
          break;
        case TypeId::TIMESTAMP:
          dst->data(out_c).SetTimestamp(dst_row, ReadPod<int64_t>(ptr));
          break;
        case TypeId::TIMESTAMPTZ:
          dst->data(out_c).SetTimestampTz(dst_row, ReadPod<int64_t>(ptr));
          break;
        case TypeId::FLOAT8:
          dst->data(out_c).SetFloat8(dst_row, ReadPod<double>(ptr));
          break;
        case TypeId::NUMERIC:
          dst->data(out_c).SetNumeric(dst_row, ReadPod<Int128>(ptr));
          break;
        case TypeId::INTERVAL:
          dst->data(out_c).SetInterval(dst_row, ReadPod<PgInterval>(ptr));
          break;
        case TypeId::UUID:
          dst->data(out_c).SetUuid(dst_row, ReadPod<PgUuid>(ptr));
          break;
        default:
          break;
      }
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
                                         MemoryTracker* tracker)
    : TupleDataCollection(RowLayout(std::move(types)), tracker) {}

TupleDataCollection::TupleDataCollection(RowLayout layout,
                                         MemoryTracker* tracker)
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
    if (tracker_->manager() != nullptr &&
        tracker_->manager()->MaxQueryMemoryBytes() > 0) {
      const uint64_t global_cap = tracker_->manager()->MaxQueryMemoryBytes();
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

  block_bytes_ = std::max(target_data, layout_.row_width());
  heap_block_bytes_ = target_heap;
  rows_per_block_ = block_bytes_ / layout_.row_width();
  assert(rows_per_block_ >= 1);
}

TupleDataCollection::~TupleDataCollection() noexcept { Reset(); }

TupleDataCollection::TupleDataCollection(TupleDataCollection&& other) noexcept
    : layout_(std::move(other.layout_)),
      tracker_(other.tracker_),
      block_bytes_(other.block_bytes_),
      heap_block_bytes_(other.heap_block_bytes_),
      rows_per_block_(other.rows_per_block_),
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
  row_count_ = std::exchange(other.row_count_, 0);
  data_blocks_ = std::move(other.data_blocks_);
  heap_blocks_ = std::move(other.heap_blocks_);
  large_heap_blocks_ = std::move(other.large_heap_blocks_);
  tracked_bytes_ = std::exchange(other.tracked_bytes_, 0);
  return *this;
}

void TupleDataCollection::TrackAdditionalBytes(uint64_t bytes) noexcept {
  tracked_bytes_ += bytes;
  if (tracker_ != nullptr) {
    tracker_->Reserve(bytes);
  }
}

uint8_t* TupleDataCollection::AllocateRowSlot() {
  const size_t block_idx = static_cast<size_t>(row_count_ / rows_per_block_);
  const size_t offset_in_block =
      static_cast<size_t>(row_count_ % rows_per_block_) * layout_.row_width();

  if (block_idx >= data_blocks_.size()) {
    auto block = std::make_unique<uint8_t[]>(block_bytes_);
    data_blocks_.push_back(std::move(block));
    TrackAdditionalBytes(static_cast<uint64_t>(block_bytes_));
  }

  uint8_t* slot = data_blocks_[block_idx].get() + offset_in_block;
  std::memset(slot, 0, layout_.row_width());
  return slot;
}

const char* TupleDataCollection::CopyVarLenToArena(std::string_view sv) {
  assert(sv.size() > CompactStringSlot::kInlineMaxBytes);

  // Oversized single values (> `heap_block_bytes_`) get a dedicated allocation
  // so standard heap blocks never waste trailing space.
  if (sv.size() > heap_block_bytes_) {
    auto buf = std::make_unique<char[]>(sv.size());
    std::memcpy(buf.get(), sv.data(), sv.size());
    const char* ptr = buf.get();
    large_heap_blocks_.push_back(std::move(buf));
    TrackAdditionalBytes(static_cast<uint64_t>(sv.size()));
    return ptr;
  }

  if (heap_blocks_.empty() ||
      heap_blocks_.back().capacity - heap_blocks_.back().used < sv.size()) {
    HeapBlock block;
    block.data = std::make_unique<char[]>(heap_block_bytes_);
    block.capacity = heap_block_bytes_;
    block.used = 0;
    heap_blocks_.push_back(std::move(block));
    TrackAdditionalBytes(static_cast<uint64_t>(heap_block_bytes_));
  }

  HeapBlock& active = heap_blocks_.back();
  char* dst = active.data.get() + active.used;
  std::memcpy(dst, sv.data(), sv.size());
  active.used += sv.size();
  return dst;
}

void TupleDataCollection::WriteVectorCell(uint8_t* row_ptr, size_t col,
                                          const Vector& vec, size_t row_idx) {
  const TypeId tid = layout_.types()[col].id;
  if (tid == TypeId::SQL_NULL || vec.IsNull(row_idx)) {
    RowLayout::SetNull(row_ptr, col);
    return;
  }

  uint8_t* col_ptr = row_ptr + layout_.column_offset(col);
  switch (tid) {
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      RowLayout::SetNull(row_ptr, col);
      return;
    case TypeId::BOOLEAN:
      *col_ptr = vec.GetBool(row_idx) ? 1 : 0;
      return;
    case TypeId::INT4:
      WritePod<int32_t>(col_ptr, vec.GetInt4(row_idx));
      return;
    case TypeId::DATE:
      WritePod<int32_t>(col_ptr, vec.GetDate(row_idx));
      return;
    case TypeId::INT8:
      WritePod<int64_t>(col_ptr, vec.GetInt8(row_idx));
      return;
    case TypeId::TIMESTAMP:
      WritePod<int64_t>(col_ptr, vec.GetTimestamp(row_idx));
      return;
    case TypeId::TIMESTAMPTZ:
      WritePod<int64_t>(col_ptr, vec.GetTimestampTz(row_idx));
      return;
    case TypeId::FLOAT8:
      WritePod<double>(col_ptr, vec.GetFloat8(row_idx));
      return;
    case TypeId::NUMERIC:
      WritePod<Int128>(col_ptr, vec.GetNumeric(row_idx));
      return;
    case TypeId::INTERVAL:
      WritePod<PgInterval>(col_ptr, vec.GetInterval(row_idx));
      return;
    case TypeId::UUID:
      WritePod<PgUuid>(col_ptr, vec.GetUuid(row_idx));
      return;
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      std::string composite_buf;
      std::string_view sv;
      if (layout_.types()[col].IsComposite()) {
        EncodeCompositeCell(vec.GetValue(row_idx), &composite_buf);
        sv = composite_buf;
      } else {
        sv = (tid == TypeId::TEXT)
                 ? vec.GetText(row_idx)
                 : ((tid == TypeId::BYTEA) ? vec.GetBytea(row_idx)
                                           : vec.GetJsonb(row_idx));
      }
      if (sv.size() <= CompactStringSlot::kInlineMaxBytes) {
        CompactStringSlot::WriteInline(col_ptr, sv);
      } else {
        const char* heap_ptr = CopyVarLenToArena(sv);
        CompactStringSlot::WriteOutOfLine(col_ptr, sv, heap_ptr);
      }
      return;
    }
  }
}

uint64_t TupleDataCollection::AppendRow(const DataChunk& chunk,
                                        size_t chunk_row) {
  assert(chunk.column_count() == layout_.column_count());
  uint8_t* slot = AllocateRowSlot();
  const uint64_t row_id = row_count_++;

  for (size_t c = 0; c < layout_.column_count(); ++c) {
    WriteVectorCell(slot, c, chunk.data(c), chunk_row);
  }

  return row_id;
}

uint64_t TupleDataCollection::AppendRowFromVectors(std::span<const Vector> cols,
                                                   size_t row_idx) {
  assert(cols.size() == layout_.column_count());
  uint8_t* slot = AllocateRowSlot();
  const uint64_t row_id = row_count_++;

  for (size_t c = 0; c < cols.size(); ++c) {
    WriteVectorCell(slot, c, cols[c], row_idx);
  }

  return row_id;
}

void TupleDataCollection::AppendChunk(const DataChunk& chunk) {
  for (size_t r = 0; r < chunk.size(); ++r) {
    (void)AppendRow(chunk, r);
  }
}

uint64_t TupleDataCollection::AppendCompactRow(const uint8_t* src_row) {
  const uint64_t row_id = row_count_;
  uint8_t* dst = AllocateRowSlot();
  std::memcpy(dst, src_row, layout_.row_width());

  if (layout_.has_varlen()) {
    for (size_t c = 0; c < layout_.column_count(); ++c) {
      if (layout_.types()[c].UsesCompactSlot() &&
          !RowLayout::IsNull(src_row, c)) {
        const std::string_view sv = layout_.GetStringView(src_row, c);
        if (sv.size() > CompactStringSlot::kInlineMaxBytes) {
          const char* heap_ptr = CopyVarLenToArena(sv);
          CompactStringSlot::WriteOutOfLine(dst + layout_.column_offset(c), sv,
                                            heap_ptr);
        }
      }
    }
  }

  ++row_count_;
  return row_id;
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

  uint8_t* slot = AllocateRowSlot();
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
        const char* heap_ptr = CopyVarLenToArena(sv);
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

const uint8_t* TupleDataCollection::RowPtr(uint64_t row_id) const noexcept {
  assert(row_id < row_count_);
  const size_t block_idx = static_cast<size_t>(row_id / rows_per_block_);
  const size_t offset_in_block =
      static_cast<size_t>(row_id % rows_per_block_) * layout_.row_width();
  return data_blocks_[block_idx].get() + offset_in_block;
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

    switch (tid) {
      case TypeId::SQL_NULL:
      case TypeId::INVALID: {
        ValidityMask& dst_val = dst_vec.validity();
        for (size_t i = 0; i < n; ++i) {
          dst_val.SetInvalid(dst_row_offset + i);
        }
        break;
      }
      case TypeId::BOOLEAN: {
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
        break;
      }
      case TypeId::INT4:
      case TypeId::DATE:
        gather_fixed.template operator()<int32_t>();
        break;
      case TypeId::INT8:
      case TypeId::TIMESTAMP:
      case TypeId::TIMESTAMPTZ:
        gather_fixed.template operator()<int64_t>();
        break;
      case TypeId::FLOAT8:
        gather_fixed.template operator()<double>();
        break;
      case TypeId::NUMERIC:
        gather_fixed.template operator()<Int128>();
        break;
      case TypeId::INTERVAL:
        gather_fixed.template operator()<PgInterval>();
        break;
      case TypeId::UUID:
        gather_fixed.template operator()<PgUuid>();
        break;
      case TypeId::TEXT:
      case TypeId::BYTEA:
      case TypeId::JSONB: {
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
        break;
      }
      case TypeId::ARRAY:
      case TypeId::STRUCT: {
        for (size_t i = 0; i < n; ++i) {
          const uint8_t* row = ptrs[i];
          if (row == nullptr || (row[null_byte] & null_mask) != 0) {
            dst_vec.SetNull(dst_row_offset + i);
            continue;
          }
          WriteCompactCellToVector(layout, row, src_col, &dst_vec,
                                   dst_row_offset + i);
        }
        break;
      }
    }
  }
}

void TupleDataCollection::RebindTracker(MemoryTracker* new_tracker) noexcept {
  if (tracker_ == new_tracker) {
    return;
  }

  if (tracked_bytes_ > 0) {
    if (tracker_ != nullptr && new_tracker != nullptr) {
      // Zero-spike in-place byte handoff when both trackers share the same
      // `MemoryManager`, avoiding 2x `PeakBytes()` inflation during parallel
      // finalize transfers.
      tracker_->TransferBytesTo(new_tracker, tracked_bytes_);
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
