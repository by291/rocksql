// =============================================================================
// execution/runtime_filter.cpp — Hash Join Runtime Filters (Bloom + Min/Max)
// =============================================================================

#include "execution/runtime_filter.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <utility>

#include "common/types/composite_codec.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql {
namespace {

constexpr size_t kMinBloomBlocks = 1;
constexpr size_t kBitsPerBlock = 512;
constexpr size_t kBitsPerKey = 12;

size_t NextPowerOfTwo(size_t v) noexcept {
  if (v <= 1) {
    return 1;
  }
  size_t p = 1;
  while (p < v && p < (size_t{1} << 30)) {
    p <<= 1;
  }
  return p;
}

// Extracts 4 bit indices inside a 512-bit cache-line block from a 64-bit hash.
inline void ExtractFourBits(uint64_t hash, uint32_t* b0, uint32_t* b1,
                            uint32_t* b2, uint32_t* b3) noexcept {
  const uint32_t lo = static_cast<uint32_t>(hash);
  const uint32_t hi = static_cast<uint32_t>(hash >> 32);
  *b0 = lo & 511u;
  *b1 = (lo >> 9) & 511u;
  *b2 = (lo >> 18) & 511u;
  *b3 = ((lo >> 27) ^ (hi * 0x9e3779b1u)) & 511u;
}

bool CompactRowHasDisqualifiedNullKey(
    const RowLayout& layout, const uint8_t* ptr, size_t num_join_keys,
    const std::vector<bool>& null_safe_keys) noexcept {
  for (size_t i = 0; i < num_join_keys; ++i) {
    if (i < null_safe_keys.size() && null_safe_keys[i]) {
      continue;
    }
    if (layout.types()[i].id == TypeId::SQL_NULL || RowLayout::IsNull(ptr, i)) {
      return true;
    }
  }
  return false;
}

Value ReadCompactValue(const RowLayout& layout, const uint8_t* ptr,
                       size_t col) {
  const LogicalType t = layout.types()[col];
  switch (t.id) {
    case TypeId::BOOLEAN:
      return Value::MakeBool(layout.GetBool(ptr, col));
    case TypeId::INT4:
      return Value::MakeInt4(layout.GetInt4(ptr, col));
    case TypeId::INT8:
      return Value::MakeInt8(layout.GetInt8(ptr, col));
    case TypeId::FLOAT8:
      return Value::MakeFloat8(layout.GetFloat8(ptr, col));
    case TypeId::NUMERIC:
      return Value::MakeNumeric(layout.GetNumeric(ptr, col), t.precision,
                                t.scale);
    case TypeId::DATE:
      return Value::MakeDate(layout.GetDate(ptr, col));
    case TypeId::TIMESTAMP:
      return Value::MakeTimestamp(layout.GetTimestamp(ptr, col));
    case TypeId::TIMESTAMPTZ:
      return Value::MakeTimestampTz(layout.GetTimestampTz(ptr, col));
    case TypeId::INTERVAL:
      return Value::MakeInterval(layout.GetInterval(ptr, col));
    case TypeId::UUID:
      return Value::MakeUuid(layout.GetUuid(ptr, col));
    case TypeId::TEXT: {
      const std::string_view sv = layout.GetStringView(ptr, col);
      return Value::MakeText(std::string(sv));
    }
    case TypeId::BYTEA: {
      const std::string_view sv = layout.GetStringView(ptr, col);
      return Value::MakeBytea(std::string(sv));
    }
    case TypeId::JSONB: {
      const std::string_view sv = layout.GetStringView(ptr, col);
      return Value::MakeJsonb(std::string(sv));
    }
    case TypeId::JSONPATH: {
      const std::string_view sv = layout.GetStringView(ptr, col);
      return Value::MakeJsonpath(std::string(sv));
    }
    case TypeId::VECTOR: {
      const std::string_view sv = layout.GetStringView(ptr, col);
      return Value::MakeVector(std::string(sv), t.vector_dim);
    }
    case TypeId::GEOMETRY: {
      const std::string_view sv = layout.GetStringView(ptr, col);
      return Value::MakeGeometry(std::string(sv), t.GeomSubtype(),
                                 t.GeomSrid());
    }
    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      auto res = DecodeCompositeCell(t, layout.GetStringView(ptr, col));
      return res.ok() ? std::move(res).value() : Value::Null(t);
    }
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Value::Null();
  }
  return Value::Null();
}

inline int CompareFloat8Canonical(double a, double b) noexcept {
  const bool a_nan = std::isnan(a);
  const bool b_nan = std::isnan(b);
  if (a_nan || b_nan) {
    return (a_nan && b_nan) ? 0 : (a_nan ? 1 : -1);
  }
  return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

// Fast unboxed Min/Max range check for fixed-width scalar columns, falling back
// to `CompareNonNullPgValues` for varlen / composite scalars.
inline bool VectorRowInMinMaxRange(const Vector& vec, size_t row,
                                   const Value& min_v,
                                   const Value& max_v) noexcept {
  switch (vec.type().id) {
    case TypeId::INT4: {
      const int32_t v = vec.GetInt4(row);
      return v >= min_v.GetInt4() && v <= max_v.GetInt4();
    }
    case TypeId::INT8: {
      const int64_t v = vec.GetInt8(row);
      return v >= min_v.GetInt8() && v <= max_v.GetInt8();
    }
    case TypeId::DATE: {
      const int32_t v = vec.GetDate(row);
      return v >= min_v.GetDate() && v <= max_v.GetDate();
    }
    case TypeId::TIMESTAMP: {
      const int64_t v = vec.GetTimestamp(row);
      return v >= min_v.GetTimestamp() && v <= max_v.GetTimestamp();
    }
    case TypeId::TIMESTAMPTZ: {
      const int64_t v = vec.GetTimestampTz(row);
      return v >= min_v.GetTimestampTz() && v <= max_v.GetTimestampTz();
    }
    case TypeId::NUMERIC: {
      const Int128 v = vec.GetNumeric(row);
      return v >= min_v.GetNumeric() && v <= max_v.GetNumeric();
    }
    case TypeId::FLOAT8: {
      const double v = vec.GetFloat8(row);
      return CompareFloat8Canonical(v, min_v.GetFloat8()) >= 0 &&
             CompareFloat8Canonical(v, max_v.GetFloat8()) <= 0;
    }
    case TypeId::TEXT: {
      const std::string_view v = vec.GetText(row);
      return v >= min_v.GetText() && v <= max_v.GetText();
    }
    case TypeId::BYTEA: {
      const std::string_view v = vec.GetBytea(row);
      return v >= min_v.GetBytea() && v <= max_v.GetBytea();
    }
    case TypeId::BOOLEAN:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID: {
      const Value val = vec.GetValue(row);
      return CompareNonNullPgValues(val, min_v) >= 0 &&
             CompareNonNullPgValues(val, max_v) <= 0;
    }
  }
  return true;
}

}  // namespace

// =============================================================================
// BlockedBloomFilter
// =============================================================================

BlockedBloomFilter::BlockedBloomFilter(BlockedBloomFilter&& other) noexcept
    : tracker_(other.tracker_),
      blocks_(std::move(other.blocks_)),
      num_blocks_(other.num_blocks_),
      reserved_bytes_(other.reserved_bytes_),
      inserted_count_(other.inserted_count_),
      enabled_(other.enabled_) {
  other.tracker_ = nullptr;
  other.num_blocks_ = 0;
  other.reserved_bytes_ = 0;
  other.inserted_count_ = 0;
  other.enabled_ = false;
}

BlockedBloomFilter& BlockedBloomFilter::operator=(
    BlockedBloomFilter&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  Reset();
  tracker_ = other.tracker_;
  blocks_ = std::move(other.blocks_);
  num_blocks_ = other.num_blocks_;
  reserved_bytes_ = other.reserved_bytes_;
  inserted_count_ = other.inserted_count_;
  enabled_ = other.enabled_;
  other.tracker_ = nullptr;
  other.num_blocks_ = 0;
  other.reserved_bytes_ = 0;
  other.inserted_count_ = 0;
  other.enabled_ = false;
  return *this;
}

void BlockedBloomFilter::Init(size_t expected_keys, OperatorMemoryPool* tracker,
                              size_t max_bytes) {
  Reset();
  tracker_ = tracker;

  const size_t max_blocks =
      std::max<size_t>(kMinBloomBlocks, max_bytes / sizeof(Block));
  const size_t desired_bits =
      std::max<size_t>(kBitsPerBlock, expected_keys * kBitsPerKey);
  size_t desired_blocks =
      NextPowerOfTwo((desired_bits + kBitsPerBlock - 1) / kBitsPerBlock);
  while (desired_blocks > max_blocks && desired_blocks > kMinBloomBlocks) {
    desired_blocks >>= 1;
  }

  // Reserve via `TryReserve` so hitting a global `max_query_memory_bytes` cap
  // shrinks or cleanly disables the Bloom filter without failing the query.
  size_t chosen_blocks = desired_blocks;
  while (chosen_blocks >= kMinBloomBlocks) {
    const uint64_t bytes = static_cast<uint64_t>(chosen_blocks) * sizeof(Block);
    if (tracker_ == nullptr || tracker_->TryReserve(bytes)) {
      reserved_bytes_ = bytes;
      num_blocks_ = chosen_blocks;
      blocks_.assign(num_blocks_, Block{});
      inserted_count_ = 0;
      enabled_ = true;
      return;
    }
    if (chosen_blocks == kMinBloomBlocks) {
      break;
    }
    chosen_blocks >>= 1;
  }

  // Memory ceiling refused even 1 cache line: leave Bloom disabled (Min/Max
  // remains exact and active).
  enabled_ = false;
  num_blocks_ = 0;
  reserved_bytes_ = 0;
}

void BlockedBloomFilter::Reset() noexcept {
  blocks_.clear();
  blocks_.shrink_to_fit();
  if (tracker_ != nullptr && reserved_bytes_ > 0) {
    tracker_->Release(reserved_bytes_);
  }
  reserved_bytes_ = 0;
  num_blocks_ = 0;
  inserted_count_ = 0;
  enabled_ = false;
}

void BlockedBloomFilter::InsertHash(uint64_t hash) noexcept {
  if (!enabled_) {
    return;
  }
  const size_t block_idx = static_cast<size_t>(hash >> 32) & (num_blocks_ - 1);
  uint32_t b0 = 0;
  uint32_t b1 = 0;
  uint32_t b2 = 0;
  uint32_t b3 = 0;
  ExtractFourBits(hash, &b0, &b1, &b2, &b3);

  Block& blk = blocks_[block_idx];
  blk.words[b0 >> 6] |= (uint64_t{1} << (b0 & 63u));
  blk.words[b1 >> 6] |= (uint64_t{1} << (b1 & 63u));
  blk.words[b2 >> 6] |= (uint64_t{1} << (b2 & 63u));
  blk.words[b3 >> 6] |= (uint64_t{1} << (b3 & 63u));
  ++inserted_count_;
}

bool BlockedBloomFilter::MayContainHash(uint64_t hash) const noexcept {
  if (!enabled_) {
    return true;
  }
  const size_t block_idx = static_cast<size_t>(hash >> 32) & (num_blocks_ - 1);
  uint32_t b0 = 0;
  uint32_t b1 = 0;
  uint32_t b2 = 0;
  uint32_t b3 = 0;
  ExtractFourBits(hash, &b0, &b1, &b2, &b3);

  const Block& blk = blocks_[block_idx];
  return ((blk.words[b0 >> 6] >> (b0 & 63u)) & 1ULL) != 0 &&
         ((blk.words[b1 >> 6] >> (b1 & 63u)) & 1ULL) != 0 &&
         ((blk.words[b2 >> 6] >> (b2 & 63u)) & 1ULL) != 0 &&
         ((blk.words[b3 >> 6] >> (b3 & 63u)) & 1ULL) != 0;
}

void BlockedBloomFilter::CheckSaturation() noexcept {
  if (!enabled_) {
    return;
  }
  // 4-probe blocked Bloom saturates above ~0.5 keys per bit (2 * bit_count / 4).
  const uint64_t bit_count = static_cast<uint64_t>(num_blocks_) * kBitsPerBlock;
  if (inserted_count_ > bit_count / 2ULL) {
    Reset();
  }
}

void BlockedBloomFilter::MergeFrom(const BlockedBloomFilter& other) noexcept {
  if (!enabled_) {
    return;
  }
  if (!other.enabled_ || other.num_blocks_ != num_blocks_) {
    Reset();
    return;
  }
  for (size_t b = 0; b < num_blocks_; ++b) {
    for (size_t w = 0; w < 8; ++w) {
      blocks_[b].words[w] |= other.blocks_[b].words[w];
    }
  }
  inserted_count_ += other.inserted_count_;
  CheckSaturation();
}

// =============================================================================
// RuntimeFilterState
// =============================================================================

namespace {

// Extracts an unboxed 64-bit integer representation for fast exact binary
// search and dense bitset membership on integer/temporal scalar types.
bool TryExtractInt64Value(const Value& val, int64_t* out) noexcept {
  switch (val.Type().id) {
    case TypeId::INT4:
      *out = static_cast<int64_t>(val.GetInt4());
      return true;
    case TypeId::INT8:
      *out = val.GetInt8();
      return true;
    case TypeId::DATE:
      *out = static_cast<int64_t>(val.GetDate());
      return true;
    case TypeId::TIMESTAMP:
      *out = val.GetTimestamp();
      return true;
    case TypeId::TIMESTAMPTZ:
      *out = val.GetTimestampTz();
      return true;
    default:
      return false;
  }
}

bool TypeSupportsDenseBitset(TypeId id) noexcept {
  return id == TypeId::INT4 || id == TypeId::INT8 || id == TypeId::DATE ||
         id == TypeId::TIMESTAMP || id == TypeId::TIMESTAMPTZ;
}

inline bool TryReadCompactInt64(const RowLayout& layout, const uint8_t* ptr,
                                size_t col, TypeId id, int64_t* out) noexcept {
  switch (id) {
    case TypeId::INT4:
      *out = static_cast<int64_t>(layout.GetInt4(ptr, col));
      return true;
    case TypeId::INT8:
      *out = layout.GetInt8(ptr, col);
      return true;
    case TypeId::DATE:
      *out = static_cast<int64_t>(layout.GetDate(ptr, col));
      return true;
    case TypeId::TIMESTAMP:
      *out = layout.GetTimestamp(ptr, col);
      return true;
    case TypeId::TIMESTAMPTZ:
      *out = layout.GetTimestampTz(ptr, col);
      return true;
    default:
      return false;
  }
}

Value MakeInt64BackedValue(TypeId id, int64_t v) {
  switch (id) {
    case TypeId::INT4:
      return Value::MakeInt4(static_cast<int32_t>(v));
    case TypeId::INT8:
      return Value::MakeInt8(v);
    case TypeId::DATE:
      return Value::MakeDate(static_cast<int32_t>(v));
    case TypeId::TIMESTAMP:
      return Value::MakeTimestamp(v);
    case TypeId::TIMESTAMPTZ:
      return Value::MakeTimestampTz(v);
    default:
      return Value::Null();
  }
}

uint64_t EstimateExactValueBytes(const Value& val) noexcept {
  uint64_t bytes = sizeof(Value) + sizeof(int64_t);
  if (val.Type().id == TypeId::TEXT) {
    bytes += val.GetText().size();
  } else if (val.Type().id == TypeId::BYTEA) {
    bytes += val.GetBytea().size();
  }
  return bytes;
}

uint64_t HashSingleValueCanonical(const RowLayout& single_layout,
                                  const LogicalType& type, const Value& val,
                                  std::string* jsonb_scratch) {
  Vector v(type, 1);
  v.SetValue(0, val);
  const std::span<const Vector> sp(&v, 1u);
  return single_layout.HashVectorTuple(sp, 0, /*seed=*/0, jsonb_scratch);
}

// UB-free O(1) dense integer bitset probe across the full `int64_t` domain
// (`INT64_MIN..INT64_MAX`) using order-preserving sign-bit flip to `uint64_t`.
inline bool BitsetContains(int64_t v, int64_t min_val, uint64_t span,
                           const std::vector<uint64_t>& words) noexcept {
  const uint64_t u_lo = static_cast<uint64_t>(min_val) ^ (uint64_t{1} << 63);
  const uint64_t u_v = static_cast<uint64_t>(v) ^ (uint64_t{1} << 63);
  const uint64_t off = u_v - u_lo;
  if (u_v < u_lo || off > span) {
    return false;
  }
  return ((words[static_cast<size_t>(off >> 6)] >> (off & 63u)) & 1ULL) != 0u;
}

}  // namespace

RuntimeFilterState::RuntimeFilterState(uint32_t id, const LogicalType& type,
                                       RootMemoryPool* mem_mgr,
                                       uint64_t work_mem_bytes,
                                       MemoryClass mem_class)
    : tracker(mem_mgr, work_mem_bytes, /*is_spillable=*/(work_mem_bytes > 0),
              mem_class),
      filter_id(id),
      is_composite(false),
      key_type(type),
      single_key_layout(std::vector<LogicalType>{type}) {
  if (!SupportsMinMax(type)) {
    min_max_disabled = true;
  }
  if (!SupportsExactInList(type)) {
    exact_overflowed = true;
  }
}

RuntimeFilterState::RuntimeFilterState(
    uint32_t id, const LogicalType& type,
    std::shared_ptr<QueryMemoryPool> query_pool, uint64_t work_mem_bytes)
    : tracker(std::move(query_pool), work_mem_bytes,
              /*is_spillable=*/(work_mem_bytes > 0)),
      filter_id(id),
      is_composite(false),
      key_type(type),
      single_key_layout(std::vector<LogicalType>{type}) {
  if (!SupportsMinMax(type)) {
    min_max_disabled = true;
  }
  if (!SupportsExactInList(type)) {
    exact_overflowed = true;
  }
}

RuntimeFilterState::RuntimeFilterState(uint32_t id,
                                       std::vector<LogicalType> key_types,
                                       RootMemoryPool* mem_mgr,
                                       uint64_t work_mem_bytes,
                                       MemoryClass mem_class)
    : tracker(mem_mgr, work_mem_bytes, /*is_spillable=*/(work_mem_bytes > 0),
              mem_class),
      filter_id(id),
      is_composite(true),
      key_type(key_types.empty() ? LogicalType{TypeId::INVALID} : key_types[0]),
      single_key_layout(std::vector<LogicalType>{key_type}),
      composite_key_types(std::move(key_types)),
      composite_layout(composite_key_types),
      min_max_disabled(true) {}

RuntimeFilterState::RuntimeFilterState(
    uint32_t id, std::vector<LogicalType> key_types,
    std::shared_ptr<QueryMemoryPool> query_pool, uint64_t work_mem_bytes)
    : tracker(std::move(query_pool), work_mem_bytes,
              /*is_spillable=*/(work_mem_bytes > 0)),
      filter_id(id),
      is_composite(true),
      key_type(key_types.empty() ? LogicalType{TypeId::INVALID} : key_types[0]),
      single_key_layout(std::vector<LogicalType>{key_type}),
      composite_key_types(std::move(key_types)),
      composite_layout(composite_key_types),
      min_max_disabled(true) {}

RuntimeFilterState::~RuntimeFilterState() noexcept {
  ClearBitsetStorage();
  ClearExactStorage();
  bloom.Reset();
}

void RuntimeFilterState::ClearExactStorage() noexcept {
  exact_in_list_enabled = false;
  std::vector<Value>().swap(exact_values);
  std::vector<int64_t>().swap(exact_int64_values);
  std::vector<std::string>().swap(exact_composite_keys);
  std::vector<uint64_t>().swap(exact_composite_hashes);
  if (tracked_exact_bytes > 0) {
    tracker.Release(tracked_exact_bytes);
    tracked_exact_bytes = 0;
  }
}

void RuntimeFilterState::ClearBitsetStorage() noexcept {
  dense_bitset_enabled = false;
  bitset_min_val = 0;
  bitset_span = 0;
  std::vector<uint64_t>().swap(bitset_words);
  if (tracked_bitset_bytes > 0) {
    tracker.Release(tracked_bitset_bytes);
    tracked_bitset_bytes = 0;
  }
}

bool RuntimeFilterState::SupportsMinMax(const LogicalType& type) noexcept {
  switch (type.id) {
    case TypeId::BOOLEAN:
    case TypeId::INT4:
    case TypeId::INT8:
    case TypeId::FLOAT8:
    case TypeId::NUMERIC:
    case TypeId::DATE:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
    case TypeId::INTERVAL:
    case TypeId::UUID:
    case TypeId::TEXT:
    case TypeId::BYTEA:
      return true;
    case TypeId::JSONB:
    case TypeId::JSONPATH:
    case TypeId::VECTOR:
    case TypeId::GEOMETRY:
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return false;
  }
  return false;
}

bool RuntimeFilterState::SupportsExactInList(const LogicalType& type) noexcept {
  return SupportsMinMax(type);
}

void RuntimeFilterState::RecordNonNullValue(const Value& val) {
  if (val.IsNull()) {
    return;
  }
  has_non_null_key = true;

  // Disable Min/Max and exact IN-list on `FLOAT8 NaN` while keeping canonical
  // Bloom active.
  if (key_type.id == TypeId::FLOAT8 && std::isnan(val.GetFloat8())) {
    min_max_disabled = true;
    min_max_valid = false;
    exact_overflowed = true;
    ClearBitsetStorage();
    ClearExactStorage();
    return;
  }

  if (!min_max_disabled) {
    if (!min_max_valid) {
      min_val = val;
      max_val = val;
      min_max_valid = true;
    } else {
      if (CompareNonNullPgValues(val, min_val) < 0) {
        min_val = val;
      }
      if (CompareNonNullPgValues(val, max_val) > 0) {
        max_val = val;
      }
    }
  }

  if (!is_composite && !exact_overflowed) {
    auto it = std::lower_bound(exact_values.begin(), exact_values.end(), val,
                               [](const Value& a, const Value& b) {
                                 return CompareNonNullPgValues(a, b) < 0;
                               });
    if (it != exact_values.end() && CompareNonNullPgValues(*it, val) == 0) {
      return;
    }
    if (exact_values.size() >= kMaxExactRfKeys) {
      exact_overflowed = true;
      ClearBitsetStorage();
      ClearExactStorage();
      return;
    }
    const uint64_t add_bytes = EstimateExactValueBytes(val);
    if (!tracker.TryReserve(add_bytes)) {
      exact_overflowed = true;
      ClearBitsetStorage();
      ClearExactStorage();
      return;
    }
    tracked_exact_bytes += add_bytes;
    exact_values.insert(it, val);
  }
}

void RuntimeFilterState::FinalizeExactOrBitset() {
  ClearBitsetStorage();
  exact_in_list_enabled = false;
  exact_int64_values.clear();

  if (exact_overflowed || !has_non_null_key) {
    return;
  }

  if (is_composite) {
    if (!exact_composite_keys.empty() &&
        exact_composite_keys.size() <= kMaxExactRfKeys) {
      exact_in_list_enabled = true;
      bloom.Reset();
    }
    return;
  }

  if (exact_values.empty() || exact_values.size() > kMaxExactRfKeys) {
    return;
  }

  exact_in_list_enabled = true;
  // Release redundant Bloom memory since exact IN-list / bitset provides 0% FP.
  bloom.Reset();

  int64_t probe_i64 = 0;
  if (TryExtractInt64Value(exact_values.front(), &probe_i64)) {
    exact_int64_values.reserve(exact_values.size());
    for (const Value& v : exact_values) {
      int64_t iv = 0;
      (void)TryExtractInt64Value(v, &iv);
      exact_int64_values.push_back(iv);
    }

    if (TypeSupportsDenseBitset(key_type.id)) {
      const int64_t lo = exact_int64_values.front();
      const int64_t hi = exact_int64_values.back();
      const Int128 span = static_cast<Int128>(hi) - static_cast<Int128>(lo);
      if (span >= 0 && span <= static_cast<Int128>(kMaxDenseBitsetSpan)) {
        const size_t n_words = static_cast<size_t>((span / 64) + 1);
        const uint64_t bit_bytes = n_words * sizeof(uint64_t);
        if (tracker.TryReserve(bit_bytes)) {
          tracked_bitset_bytes = bit_bytes;
          bitset_words.assign(n_words, 0ULL);
          bitset_min_val = lo;
          bitset_span = static_cast<uint64_t>(span);
          for (int64_t iv : exact_int64_values) {
            const uint64_t bit = static_cast<uint64_t>(static_cast<Int128>(iv) -
                                                       static_cast<Int128>(lo));
            bitset_words[static_cast<size_t>(bit >> 6)] |=
                (uint64_t{1} << (bit & 63u));
          }
          dense_bitset_enabled = true;
        }
      }
    }
  }
}

bool RuntimeFilterState::TryBuildDenseBitsetFromCollections(
    const RowLayout& build_layout,
    std::span<const TupleDataCollection* const> collections, size_t key_col_idx,
    const std::vector<bool>& null_safe_keys, size_t num_join_keys,
    size_t max_bitset_bytes) {
  if (is_composite || !min_max_valid || !TypeSupportsDenseBitset(key_type.id)) {
    return false;
  }
  if (key_col_idx >= build_layout.column_count() ||
      build_layout.types()[key_col_idx].id != key_type.id) {
    return false;
  }

  int64_t lo = 0;
  int64_t hi = 0;
  if (!TryExtractInt64Value(min_val, &lo) ||
      !TryExtractInt64Value(max_val, &hi)) {
    return false;
  }

  const Int128 span128 = static_cast<Int128>(hi) - static_cast<Int128>(lo);
  if (span128 < 0 || span128 > static_cast<Int128>(kMaxLargeDenseBitsetSpan)) {
    return false;
  }

  const uint64_t span = static_cast<uint64_t>(span128);
  const size_t n_words = static_cast<size_t>((span >> 6) + 1u);
  const uint64_t bit_bytes = static_cast<uint64_t>(n_words) * sizeof(uint64_t);
  if (bit_bytes > max_bitset_bytes) {
    return false;
  }

  // Reserve via `TryReserve` BEFORE clearing any active Bloom filter so tight
  // query memory caps degrade cleanly back to Bloom + Min/Max.
  if (!tracker.TryReserve(bit_bytes)) {
    return false;
  }

  ClearBitsetStorage();
  tracked_bitset_bytes = bit_bytes;
  bitset_words.assign(n_words, 0ULL);
  bitset_min_val = lo;
  bitset_span = span;

  const uint64_t u_lo = static_cast<uint64_t>(lo) ^ (uint64_t{1} << 63);
  const TypeId key_id = key_type.id;
  uint64_t* words = bitset_words.data();

  for (const TupleDataCollection* coll : collections) {
    if (coll == nullptr) {
      continue;
    }
    const uint64_t n_rows = coll->RowCount();
    for (uint64_t row_id = 0; row_id < n_rows; ++row_id) {
      const uint8_t* ptr = coll->RowPtr(row_id);
      // Check BOTH disqualified join keys AND `RowLayout::IsNull(ptr,
      // key_col_idx)` so `IS NOT DISTINCT FROM` null-safe multi-key joins never
      // read garbage payloads from NULL key slots.
      if (CompactRowHasDisqualifiedNullKey(build_layout, ptr, num_join_keys,
                                           null_safe_keys) ||
          RowLayout::IsNull(ptr, key_col_idx)) {
        continue;
      }
      int64_t iv = 0;
      if (!TryReadCompactInt64(build_layout, ptr, key_col_idx, key_id, &iv)) {
        continue;
      }
      const uint64_t u_v = static_cast<uint64_t>(iv) ^ (uint64_t{1} << 63);
      if (u_v < u_lo) {
        continue;
      }
      const uint64_t off = u_v - u_lo;
      if (off <= span) {
        words[static_cast<size_t>(off >> 6)] |= (uint64_t{1} << (off & 63u));
      }
    }
  }

  dense_bitset_enabled = true;
  // Exact 0%-FP dense bitset completely supersedes Bloom; release its RAM now.
  bloom.Reset();
  return true;
}

void RuntimeFilterState::BuildFromInMemoryBuild(
    const RowLayout& build_layout, const TupleDataCollection& build_tuples,
    size_t key_col_idx, uint64_t total_rows, size_t distinct_key_estimate,
    const std::vector<bool>& null_safe_keys, size_t num_join_keys,
    uint64_t work_mem_bytes) {
  total_build_rows = total_rows;
  has_non_null_key = false;
  min_max_valid = false;
  exact_overflowed = !SupportsExactInList(key_type);
  ClearBitsetStorage();
  ClearExactStorage();
  bloom.Reset();

  const uint64_t row_count = build_tuples.RowCount();
  if (total_build_rows == 0 || row_count == 0) {
    published = true;
    return;
  }

  // Defer Bloom allocation until exact IN-list overflows `kMaxExactRfKeys` (so
  // small builds allocate zero Bloom cache lines; if exact overflows mid-scan,
  // re-scan or initialize lazily on overflow).
  const size_t max_bloom_bytes = std::min<size_t>(
      2ULL * 1024ULL * 1024ULL,
      std::max<size_t>(64ULL * 1024ULL,
                       static_cast<size_t>(work_mem_bytes / 4ULL)));
  const size_t est = std::max<size_t>(1, distinct_key_estimate > 0
                                             ? distinct_key_estimate
                                             : static_cast<size_t>(row_count));

  // Fast two-pass integer dense-bitset path for large (`> kMaxExactRfKeys`)
  // in-memory builds: computes unboxed `(min_i64, max_i64)` first and builds a
  // 0%-FP dense bitset directly whenever `span <= kMaxLargeDenseBitsetSpan`,
  // avoiding Bloom allocation and per-row hashing completely.
  if (!is_composite && TypeSupportsDenseBitset(key_type.id) &&
      est > kMaxExactRfKeys && key_col_idx < build_layout.column_count() &&
      build_layout.types()[key_col_idx].id == key_type.id) {
    const TypeId key_id = key_type.id;
    int64_t min_i64 = std::numeric_limits<int64_t>::max();
    int64_t max_i64 = std::numeric_limits<int64_t>::min();

    for (uint64_t row_id = 0; row_id < row_count; ++row_id) {
      const uint8_t* ptr = build_tuples.RowPtr(row_id);
      if (CompactRowHasDisqualifiedNullKey(build_layout, ptr, num_join_keys,
                                           null_safe_keys) ||
          RowLayout::IsNull(ptr, key_col_idx)) {
        continue;
      }
      int64_t iv = 0;
      (void)TryReadCompactInt64(build_layout, ptr, key_col_idx, key_id, &iv);
      if (!has_non_null_key) {
        has_non_null_key = true;
        min_i64 = iv;
        max_i64 = iv;
      } else {
        if (iv < min_i64) {
          min_i64 = iv;
        }
        if (iv > max_i64) {
          max_i64 = iv;
        }
      }
    }

    if (!has_non_null_key) {
      published = true;
      return;
    }

    min_val = MakeInt64BackedValue(key_id, min_i64);
    max_val = MakeInt64BackedValue(key_id, max_i64);
    min_max_valid = true;
    exact_overflowed = true;

    const size_t max_bitset_bytes =
        std::min<size_t>(256ULL * 1024ULL, max_bloom_bytes);
    const TupleDataCollection* tuples_ptr = &build_tuples;
    if (TryBuildDenseBitsetFromCollections(
            build_layout,
            std::span<const TupleDataCollection* const>(&tuples_ptr, 1u),
            key_col_idx, null_safe_keys, num_join_keys, max_bitset_bytes)) {
      published = true;
      return;
    }

    // Sparse span (`> kMaxLargeDenseBitsetSpan`) or tight `TryReserve` cap:
    // fall back cleanly to `BlockedBloomFilter` + exact Min/Max.
    bloom.Init(est, &tracker, max_bloom_bytes);
    if (bloom.enabled()) {
      for (uint64_t row_id = 0; row_id < row_count; ++row_id) {
        const uint8_t* ptr = build_tuples.RowPtr(row_id);
        if (CompactRowHasDisqualifiedNullKey(build_layout, ptr, num_join_keys,
                                             null_safe_keys) ||
            RowLayout::IsNull(ptr, key_col_idx)) {
          continue;
        }
        const uint64_t h = build_layout.HashCompactRowRange(
            ptr, key_col_idx, 1, /*seed=*/0, nullptr);
        bloom.InsertHash(h);
      }
      bloom.CheckSaturation();
    }
    published = true;
    return;
  }

  if (exact_overflowed || est > kMaxExactRfKeys) {
    bloom.Init(est, &tracker, max_bloom_bytes);
  }

  std::string jsonb_scratch;
  for (uint64_t row_id = 0; row_id < row_count; ++row_id) {
    const uint8_t* ptr = build_tuples.RowPtr(row_id);
    if (CompactRowHasDisqualifiedNullKey(build_layout, ptr, num_join_keys,
                                         null_safe_keys)) {
      continue;
    }
    if (RowLayout::IsNull(ptr, key_col_idx)) {
      continue;
    }

    has_non_null_key = true;
    const bool was_exact_active = !exact_overflowed;
    if (!min_max_disabled || was_exact_active) {
      RecordNonNullValue(ReadCompactValue(build_layout, ptr, key_col_idx));
    }

    // If exact mode just overflowed mid-build while Bloom was deferred,
    // initialize Bloom now and backfill rows [0 .. row_id] cleanly.
    if (was_exact_active && exact_overflowed && !bloom.enabled()) {
      bloom.Init(est, &tracker, max_bloom_bytes);
      if (bloom.enabled()) {
        for (uint64_t prev = 0; prev <= row_id; ++prev) {
          const uint8_t* pptr = build_tuples.RowPtr(prev);
          if (CompactRowHasDisqualifiedNullKey(build_layout, pptr,
                                               num_join_keys, null_safe_keys) ||
              RowLayout::IsNull(pptr, key_col_idx)) {
            continue;
          }
          const uint64_t ph = build_layout.HashCompactRowRange(
              pptr, key_col_idx, 1, /*seed=*/0, &jsonb_scratch);
          bloom.InsertHash(ph);
        }
      }
      continue;
    }

    if (bloom.enabled()) {
      const uint64_t h = build_layout.HashCompactRowRange(
          ptr, key_col_idx, 1, /*seed=*/0, &jsonb_scratch);
      bloom.InsertHash(h);
    }
  }

  if (!has_non_null_key) {
    bloom.Reset();
    ClearBitsetStorage();
    ClearExactStorage();
  } else if (!exact_overflowed) {
    FinalizeExactOrBitset();
  } else {
    bloom.CheckSaturation();
  }

  published = true;
}

void RuntimeFilterState::BuildCompositeFromInMemoryBuild(
    const RowLayout& build_layout, const TupleDataCollection& build_tuples,
    std::span<const size_t> key_col_indices, uint64_t total_rows,
    size_t distinct_key_estimate, const std::vector<bool>& null_safe_keys,
    size_t num_join_keys, uint64_t work_mem_bytes) {
  total_build_rows = total_rows;
  has_non_null_key = false;
  exact_overflowed = false;
  ClearBitsetStorage();
  ClearExactStorage();
  bloom.Reset();

  const uint64_t row_count = build_tuples.RowCount();
  if (total_build_rows == 0 || row_count == 0 || key_col_indices.size() < 2) {
    published = true;
    return;
  }

  const size_t max_bloom_bytes = std::min<size_t>(
      2ULL * 1024ULL * 1024ULL,
      std::max<size_t>(64ULL * 1024ULL,
                       static_cast<size_t>(work_mem_bytes / 4ULL)));
  const size_t est = std::max<size_t>(1, distinct_key_estimate > 0
                                             ? distinct_key_estimate
                                             : static_cast<size_t>(row_count));

  if (est > kMaxExactRfKeys) {
    bloom.Init(est, &tracker, max_bloom_bytes);
  }

  std::string jsonb_scratch;
  std::string enc_key;
  for (uint64_t row_id = 0; row_id < row_count; ++row_id) {
    const uint8_t* ptr = build_tuples.RowPtr(row_id);
    if (CompactRowHasDisqualifiedNullKey(build_layout, ptr, num_join_keys,
                                         null_safe_keys)) {
      continue;
    }

    bool any_null = false;
    for (size_t kcol : key_col_indices) {
      if (RowLayout::IsNull(ptr, kcol)) {
        any_null = true;
        break;
      }
    }
    if (any_null) {
      continue;
    }

    has_non_null_key = true;
    const uint64_t h = build_layout.HashCompactRowCols(
        ptr, key_col_indices, /*seed=*/0, &jsonb_scratch);

    if (!exact_overflowed) {
      enc_key.clear();
      for (size_t kcol : key_col_indices) {
        AppendCanonicalKey(ReadCompactValue(build_layout, ptr, kcol), &enc_key);
      }

      const bool was_bloom_off = !bloom.enabled();
      AddIncrementalCompositeKey(enc_key, h);

      if (exact_overflowed && was_bloom_off && !bloom.enabled()) {
        bloom.Init(est, &tracker, max_bloom_bytes);
        if (bloom.enabled()) {
          for (uint64_t prev = 0; prev <= row_id; ++prev) {
            const uint8_t* pptr = build_tuples.RowPtr(prev);
            if (CompactRowHasDisqualifiedNullKey(
                    build_layout, pptr, num_join_keys, null_safe_keys)) {
              continue;
            }
            bool pnull = false;
            for (size_t kcol : key_col_indices) {
              if (RowLayout::IsNull(pptr, kcol)) {
                pnull = true;
                break;
              }
            }
            if (pnull) {
              continue;
            }
            const uint64_t ph = build_layout.HashCompactRowCols(
                pptr, key_col_indices, /*seed=*/0, &jsonb_scratch);
            bloom.InsertHash(ph);
          }
        }
        continue;
      }
    } else if (bloom.enabled()) {
      bloom.InsertHash(h);
    }
  }

  if (!has_non_null_key) {
    bloom.Reset();
    ClearExactStorage();
  } else if (!exact_overflowed) {
    FinalizeExactOrBitset();
  } else {
    bloom.CheckSaturation();
  }

  published = true;
}

void RuntimeFilterState::BeginIncrementalSpilled(uint64_t work_mem_bytes) {
  const size_t cap = std::min<size_t>(
      256ULL * 1024ULL,
      std::max<size_t>(4096ULL, static_cast<size_t>(work_mem_bytes / 4ULL)));
  bloom.Init(cap / 2, &tracker, cap);
}

void RuntimeFilterState::AddIncrementalKey(const Value& val,
                                           uint64_t canonical_hash) {
  if (val.IsNull()) {
    return;
  }
  RecordNonNullValue(val);
  if (bloom.enabled()) {
    bloom.InsertHash(canonical_hash);
    bloom.CheckSaturation();
  }
}

void RuntimeFilterState::AddIncrementalCompositeKey(
    std::string_view encoded_key, uint64_t canonical_hash) {
  has_non_null_key = true;

  if (!exact_overflowed) {
    auto it = std::lower_bound(exact_composite_keys.begin(),
                               exact_composite_keys.end(), encoded_key);
    if (it == exact_composite_keys.end() || *it != encoded_key) {
      if (exact_composite_keys.size() >= kMaxExactRfKeys) {
        exact_overflowed = true;
        ClearExactStorage();
      } else {
        const uint64_t add_bytes =
            sizeof(std::string) + encoded_key.size() + sizeof(uint64_t);
        if (!tracker.TryReserve(add_bytes)) {
          exact_overflowed = true;
          ClearExactStorage();
        } else {
          tracked_exact_bytes += add_bytes;
          const auto pos =
              static_cast<size_t>(it - exact_composite_keys.begin());
          exact_composite_keys.insert(it, std::string(encoded_key));
          exact_composite_hashes.insert(
              exact_composite_hashes.begin() + static_cast<ptrdiff_t>(pos),
              canonical_hash);
        }
      }
    }
  }

  if (bloom.enabled()) {
    bloom.InsertHash(canonical_hash);
    bloom.CheckSaturation();
  }
}

void RuntimeFilterState::MergeFrom(const RuntimeFilterState& other) {
  total_build_rows += other.total_build_rows;
  if (!other.has_non_null_key) {
    return;
  }

  const bool self_had_keys = has_non_null_key;
  has_non_null_key = true;

  // 1. Merge Min/Max bounds (single-column only).
  if (!is_composite) {
    if (other.min_max_disabled) {
      min_max_disabled = true;
      min_max_valid = false;
    } else if (!min_max_disabled && other.min_max_valid) {
      if (!min_max_valid) {
        min_val = other.min_val;
        max_val = other.max_val;
        min_max_valid = true;
      } else {
        if (CompareNonNullPgValues(other.min_val, min_val) < 0) {
          min_val = other.min_val;
        }
        if (CompareNonNullPgValues(other.max_val, max_val) > 0) {
          max_val = other.max_val;
        }
      }
    }
  }

  // 2. Merge exact IN-list / composite exact sets. Whenever exact mode
  //    overflows `kMaxExactRfKeys` (or one side already overflowed) while
  //    `bloom` was not initialized yet, synthesize `BlockedBloomFilter`
  //    directly from the union of both sides' exact keys so Bloom filtering is
  //    NEVER lost on parallel merge overflow!
  std::string jsonb_scratch;
  auto synthesize_single_bloom_from_exact =
      [&](size_t target_blocks, const std::vector<Value>& a_vals,
          const std::vector<Value>& b_vals) {
        const size_t max_bytes =
            target_blocks > 0
                ? target_blocks * sizeof(BlockedBloomFilter::Block)
                : 64ULL * 1024ULL;
        const size_t expected =
            target_blocks > 0 ? target_blocks * kBitsPerBlock / kBitsPerKey
                              : std::max<size_t>(kMaxExactRfKeys * 2,
                                                 a_vals.size() + b_vals.size());
        bloom.Init(expected, &tracker, max_bytes);
        if (bloom.enabled()) {
          for (const Value& v : a_vals) {
            bloom.InsertHash(HashSingleValueCanonical(
                single_key_layout, key_type, v, &jsonb_scratch));
          }
          for (const Value& v : b_vals) {
            bloom.InsertHash(HashSingleValueCanonical(
                single_key_layout, key_type, v, &jsonb_scratch));
          }
        }
      };

  auto synthesize_composite_bloom_from_exact =
      [&](size_t target_blocks, const std::vector<uint64_t>& a_hashes,
          const std::vector<uint64_t>& b_hashes) {
        const size_t max_bytes =
            target_blocks > 0
                ? target_blocks * sizeof(BlockedBloomFilter::Block)
                : 64ULL * 1024ULL;
        const size_t expected =
            target_blocks > 0
                ? target_blocks * kBitsPerBlock / kBitsPerKey
                : std::max<size_t>(kMaxExactRfKeys * 2,
                                   a_hashes.size() + b_hashes.size());
        bloom.Init(expected, &tracker, max_bytes);
        if (bloom.enabled()) {
          for (uint64_t h : a_hashes) {
            bloom.InsertHash(h);
          }
          for (uint64_t h : b_hashes) {
            bloom.InsertHash(h);
          }
        }
      };

  if (!is_composite) {
    if (!exact_overflowed && !other.exact_overflowed) {
      // Save existing exact keys in case union overflows `kMaxExactRfKeys`.
      std::vector<Value> saved_self = exact_values;
      for (const Value& v : other.exact_values) {
        RecordNonNullValue(v);
        if (exact_overflowed) {
          break;
        }
      }
      if (!exact_overflowed) {
        FinalizeExactOrBitset();
        return;
      }
      // Exact union overflowed! Synthesize or merge Bloom cleanly.
      if (!bloom.enabled()) {
        if (other.bloom.enabled()) {
          synthesize_single_bloom_from_exact(other.bloom.num_blocks(),
                                             saved_self, {});
          bloom.MergeFrom(other.bloom);
        } else {
          synthesize_single_bloom_from_exact(0, saved_self, other.exact_values);
        }
      } else if (other.bloom.enabled()) {
        bloom.MergeFrom(other.bloom);
      } else {
        for (const Value& v : other.exact_values) {
          bloom.InsertHash(HashSingleValueCanonical(single_key_layout, key_type,
                                                    v, &jsonb_scratch));
        }
        bloom.CheckSaturation();
      }
      return;
    }

    // At least one side already overflowed exact mode.
    const bool self_was_overflowed = exact_overflowed;
    std::vector<Value> saved_self = exact_values;
    exact_overflowed = true;
    ClearBitsetStorage();
    ClearExactStorage();

    if (!bloom.enabled()) {
      if (!self_had_keys && other.bloom.enabled()) {
        bloom.Init(
            other.bloom.num_blocks() * kBitsPerBlock / kBitsPerKey, &tracker,
            other.bloom.num_blocks() * sizeof(BlockedBloomFilter::Block));
        bloom.MergeFrom(other.bloom);
      } else if (!self_was_overflowed && !saved_self.empty() &&
                 other.bloom.enabled()) {
        synthesize_single_bloom_from_exact(other.bloom.num_blocks(), saved_self,
                                           {});
        bloom.MergeFrom(other.bloom);
      } else if (!self_was_overflowed && !saved_self.empty() &&
                 !other.exact_overflowed && !other.exact_values.empty()) {
        synthesize_single_bloom_from_exact(0, saved_self, other.exact_values);
      }
    } else if (other.bloom.enabled()) {
      bloom.MergeFrom(other.bloom);
    } else if (!other.exact_overflowed && !other.exact_values.empty()) {
      for (const Value& v : other.exact_values) {
        bloom.InsertHash(HashSingleValueCanonical(single_key_layout, key_type,
                                                  v, &jsonb_scratch));
      }
      bloom.CheckSaturation();
    } else {
      // `other` carries keys absent from both `other.bloom` and
      // `other.exact_values` (e.g. Bloom disabled under global memory cap or
      // saturation). Disable `bloom` so `other`'s keys are never falsely
      // rejected; Min/Max bounds remain exact.
      bloom.Reset();
    }
    return;
  }

  // Composite RF merge path.
  if (!exact_overflowed && !other.exact_overflowed) {
    std::vector<uint64_t> saved_hashes = exact_composite_hashes;
    for (size_t i = 0; i < other.exact_composite_keys.size(); ++i) {
      AddIncrementalCompositeKey(other.exact_composite_keys[i],
                                 other.exact_composite_hashes[i]);
      if (exact_overflowed) {
        break;
      }
    }
    if (!exact_overflowed) {
      FinalizeExactOrBitset();
      return;
    }
    if (!bloom.enabled()) {
      if (other.bloom.enabled()) {
        synthesize_composite_bloom_from_exact(other.bloom.num_blocks(),
                                              saved_hashes, {});
        bloom.MergeFrom(other.bloom);
      } else {
        synthesize_composite_bloom_from_exact(0, saved_hashes,
                                              other.exact_composite_hashes);
      }
    } else if (other.bloom.enabled()) {
      bloom.MergeFrom(other.bloom);
    } else {
      for (uint64_t h : other.exact_composite_hashes) {
        bloom.InsertHash(h);
      }
      bloom.CheckSaturation();
    }
    return;
  }

  const bool self_was_overflowed = exact_overflowed;
  std::vector<uint64_t> saved_hashes = exact_composite_hashes;
  exact_overflowed = true;
  ClearExactStorage();
  if (!bloom.enabled()) {
    if (!self_had_keys && other.bloom.enabled()) {
      bloom.Init(other.bloom.num_blocks() * kBitsPerBlock / kBitsPerKey,
                 &tracker,
                 other.bloom.num_blocks() * sizeof(BlockedBloomFilter::Block));
      bloom.MergeFrom(other.bloom);
    } else if (!self_was_overflowed && !saved_hashes.empty() &&
               other.bloom.enabled()) {
      synthesize_composite_bloom_from_exact(other.bloom.num_blocks(),
                                            saved_hashes, {});
      bloom.MergeFrom(other.bloom);
    } else if (!self_was_overflowed && !saved_hashes.empty() &&
               !other.exact_overflowed &&
               !other.exact_composite_hashes.empty()) {
      synthesize_composite_bloom_from_exact(0, saved_hashes,
                                            other.exact_composite_hashes);
    }
  } else if (other.bloom.enabled()) {
    bloom.MergeFrom(other.bloom);
  } else if (!other.exact_overflowed && !other.exact_composite_hashes.empty()) {
    for (uint64_t h : other.exact_composite_hashes) {
      bloom.InsertHash(h);
    }
    bloom.CheckSaturation();
  } else {
    // `other` carries composite keys absent from both `other.bloom` and
    // `other.exact_composite_hashes`; disable `bloom` to prevent false
    // negatives.
    bloom.Reset();
  }
}

bool RuntimeFilterState::MayContainValue(const Value& val,
                                         std::string* jsonb_scratch) const {
  if (!published) {
    return true;
  }
  if (IsAlwaysFalse() || val.IsNull()) {
    return false;
  }

  // Fast path 1: O(1) branchless dense integer bitset (0% false positives).
  if (dense_bitset_enabled) {
    int64_t iv = 0;
    if (TryExtractInt64Value(val, &iv)) {
      return BitsetContains(iv, bitset_min_val, bitset_span, bitset_words);
    }
  }

  // Fast path 2: exact sorted `IN`-list binary search (0% false positives).
  if (exact_in_list_enabled) {
    if (!exact_int64_values.empty()) {
      int64_t iv = 0;
      if (TryExtractInt64Value(val, &iv)) {
        return std::binary_search(exact_int64_values.begin(),
                                  exact_int64_values.end(), iv);
      }
    }
    auto it = std::lower_bound(exact_values.begin(), exact_values.end(), val,
                               [](const Value& a, const Value& b) {
                                 return CompareNonNullPgValues(a, b) < 0;
                               });
    return it != exact_values.end() && CompareNonNullPgValues(*it, val) == 0;
  }

  if (min_max_valid) {
    if (CompareNonNullPgValues(val, min_val) < 0 ||
        CompareNonNullPgValues(val, max_val) > 0) {
      return false;
    }
  }
  if (bloom.enabled()) {
    const uint64_t h = HashSingleValueCanonical(single_key_layout, key_type,
                                                val, jsonb_scratch);
    return bloom.MayContainHash(h);
  }
  return true;
}

size_t RuntimeFilterState::FilterChunk(const DataChunk& chunk, uint32_t col_idx,
                                       const SelectionVector* in_sel,
                                       size_t in_count,
                                       SelectionVector* out_sel,
                                       std::string* jsonb_scratch) const {
  if (in_count == 0) {
    out_sel->clear();
    return 0;
  }

  // Pass-through when unpublished: preserve the `[0..in_count)` population
  // contract when `in_sel == nullptr` (required by BKA
  // `RunRuntimeFilterCascadeMask`), while performing zero copies when
  // `in_sel == out_sel`.
  if (!published) {
    if (in_sel == out_sel) {
      assert(out_sel->indices.size() >= in_count);
      out_sel->indices.resize(in_count);
      return in_count;
    }
    out_sel->indices.resize(in_count);
    uint32_t* out_ptr = out_sel->indices.data();
    if (in_sel != nullptr) {
      std::memcpy(out_ptr, in_sel->indices.data(), in_count * sizeof(uint32_t));
    } else {
      for (size_t i = 0; i < in_count; ++i) {
        out_ptr[i] = static_cast<uint32_t>(i);
      }
    }
    return in_count;
  }

  if (IsAlwaysFalse()) {
    out_sel->clear();
    return 0;
  }

  const Vector& vec = chunk.data(col_idx);
  if (vec.type().id == TypeId::SQL_NULL ||
      (vec.vector_type() == VectorType::CONSTANT && vec.IsNull(0))) {
    out_sel->clear();
    return 0;
  }

  // Unpack `UnifiedVectorFormat` ONCE over the full addressable logical range:
  // when `in_sel != nullptr`, indices may reach `chunk.size() - 1` (e.g., 4096
  // rows in a PAX Mini-Block), so unpacking `chunk.size()` prevents OOB reads
  // on the static 1024-entry `IdentitySelTable`/`ZeroSelTable`.
  UnifiedVectorFormat fmt;
  const size_t unpack_count = (in_sel != nullptr) ? chunk.size() : in_count;
  vec.ToUnifiedFormat(unpack_count, &fmt);
  if (fmt.validity == nullptr) {
    out_sel->clear();
    return 0;
  }

  const uint32_t* in_ptr = nullptr;
  if (in_sel == out_sel) {
    assert(out_sel->indices.size() >= in_count);
    in_ptr = out_sel->indices.data();
  } else {
    out_sel->indices.resize(in_count);
    in_ptr = (in_sel != nullptr) ? in_sel->indices.data() : nullptr;
  }
  uint32_t* out_ptr = out_sel->indices.data();
  size_t out_n = 0;

  const bool all_valid = fmt.all_valid;
  const bool is_flat = (fmt.vector_type == VectorType::FLAT);
  const uint32_t* v_sel = fmt.sel;
  const ValidityMask* validity = fmt.validity;

  // Fast path 1: O(1) dense integer bitset (zero hashing, 0% FP).
  if (dense_bitset_enabled) {
    if (fmt.data != nullptr) {
      const uint64_t u_lo =
          static_cast<uint64_t>(bitset_min_val) ^ (uint64_t{1} << 63);
      const uint64_t max_bit = bitset_span;
      const uint64_t* words = bitset_words.data();

      auto run_dense = [&]<typename StorageT>() {
        const StorageT* data = fmt.GetData<StorageT>();
        if (is_flat && all_valid && in_ptr == nullptr) {
          for (size_t i = 0; i < in_count; ++i) {
            const uint64_t u_v =
                static_cast<uint64_t>(static_cast<int64_t>(data[i])) ^
                (uint64_t{1} << 63);
            const uint64_t off = u_v - u_lo;
            if (u_v >= u_lo && off <= max_bit &&
                ((words[static_cast<size_t>(off >> 6)] >> (off & 63u)) &
                 uint64_t{1}) != 0u) {
              out_ptr[out_n++] = static_cast<uint32_t>(i);
            }
          }
          return;
        }
        if (is_flat && all_valid) {
          for (size_t i = 0; i < in_count; ++i) {
            const uint32_t row = in_ptr[i];
            const uint64_t u_v =
                static_cast<uint64_t>(static_cast<int64_t>(data[row])) ^
                (uint64_t{1} << 63);
            const uint64_t off = u_v - u_lo;
            if (u_v >= u_lo && off <= max_bit &&
                ((words[static_cast<size_t>(off >> 6)] >> (off & 63u)) &
                 uint64_t{1}) != 0u) {
              out_ptr[out_n++] = row;
            }
          }
          return;
        }
        if (all_valid) {
          for (size_t i = 0; i < in_count; ++i) {
            const uint32_t row =
                (in_ptr != nullptr) ? in_ptr[i] : static_cast<uint32_t>(i);
            const uint32_t phys = v_sel[row];
            const uint64_t u_v =
                static_cast<uint64_t>(static_cast<int64_t>(data[phys])) ^
                (uint64_t{1} << 63);
            const uint64_t off = u_v - u_lo;
            if (u_v >= u_lo && off <= max_bit &&
                ((words[static_cast<size_t>(off >> 6)] >> (off & 63u)) &
                 uint64_t{1}) != 0u) {
              out_ptr[out_n++] = row;
            }
          }
          return;
        }
        for (size_t i = 0; i < in_count; ++i) {
          const uint32_t row =
              (in_ptr != nullptr) ? in_ptr[i] : static_cast<uint32_t>(i);
          const uint32_t phys = is_flat ? row : v_sel[row];
          if (!validity->RowIsValid(phys)) {
            continue;
          }
          const uint64_t u_v =
              static_cast<uint64_t>(static_cast<int64_t>(data[phys])) ^
              (uint64_t{1} << 63);
          const uint64_t off = u_v - u_lo;
          if (u_v >= u_lo && off <= max_bit &&
              ((words[static_cast<size_t>(off >> 6)] >> (off & 63u)) &
               uint64_t{1}) != 0u) {
            out_ptr[out_n++] = row;
          }
        }
      };

      switch (vec.type().id) {
        case TypeId::INT4:
        case TypeId::DATE:
          run_dense.operator()<int32_t>();
          break;
        case TypeId::INT8:
        case TypeId::TIMESTAMP:
        case TypeId::TIMESTAMPTZ:
          run_dense.operator()<int64_t>();
          break;
        default:
          break;
      }
    }
    out_sel->indices.resize(out_n);
    return out_n;
  }

  // Fast path 2: exact sorted `IN`-list binary search (0% FP).
  if (exact_in_list_enabled) {
    if (!exact_int64_values.empty()) {
      if (fmt.data != nullptr) {
        const auto begin = exact_int64_values.begin();
        const auto end = exact_int64_values.end();

        auto run_exact_i64 = [&]<typename StorageT>() {
          const StorageT* data = fmt.GetData<StorageT>();
          if (is_flat && all_valid && in_ptr == nullptr) {
            for (size_t i = 0; i < in_count; ++i) {
              const int64_t iv = static_cast<int64_t>(data[i]);
              if (std::binary_search(begin, end, iv)) {
                out_ptr[out_n++] = static_cast<uint32_t>(i);
              }
            }
            return;
          }
          for (size_t i = 0; i < in_count; ++i) {
            const uint32_t row =
                (in_ptr != nullptr) ? in_ptr[i] : static_cast<uint32_t>(i);
            const uint32_t phys = is_flat ? row : v_sel[row];
            if (!all_valid && !validity->RowIsValid(phys)) {
              continue;
            }
            const int64_t iv = static_cast<int64_t>(data[phys]);
            if (std::binary_search(begin, end, iv)) {
              out_ptr[out_n++] = row;
            }
          }
        };

        switch (vec.type().id) {
          case TypeId::INT4:
          case TypeId::DATE:
            run_exact_i64.operator()<int32_t>();
            break;
          case TypeId::INT8:
          case TypeId::TIMESTAMP:
          case TypeId::TIMESTAMPTZ:
            run_exact_i64.operator()<int64_t>();
            break;
          default:
            break;
        }
      }
      out_sel->indices.resize(out_n);
      return out_n;
    }

    for (size_t i = 0; i < in_count; ++i) {
      const uint32_t row =
          (in_ptr != nullptr) ? in_ptr[i] : static_cast<uint32_t>(i);
      const uint32_t phys = is_flat ? row : v_sel[row];
      if (!all_valid && !validity->RowIsValid(phys)) {
        continue;
      }
      const Value val = vec.GetValue(row);
      auto it = std::lower_bound(exact_values.begin(), exact_values.end(), val,
                                 [](const Value& a, const Value& b) {
                                   return CompareNonNullPgValues(a, b) < 0;
                                 });
      if (it != exact_values.end() && CompareNonNullPgValues(*it, val) == 0) {
        out_ptr[out_n++] = row;
      }
    }
    out_sel->indices.resize(out_n);
    return out_n;
  }

  // Fast path 3: hoisted Min/Max range pruning + two-stage software-prefetched
  // BlockedBloomFilter probe.
  const bool check_minmax = min_max_valid;
  const bool check_bloom = bloom.enabled();
  constexpr size_t kPrefetchDist = 16;

  if (vec.type() == key_type && fmt.data != nullptr) {
    auto run_fixed_minmax_bloom =
        [&]<TypeId T>(typename TypeTraits<T>::VectorStorageType lo,
                      typename TypeTraits<T>::VectorStorageType hi) {
          using StorageT = typename TypeTraits<T>::VectorStorageType;
          const StorageT* data = fmt.GetData<StorageT>();

          if (!check_bloom) {
            if (is_flat && all_valid && in_ptr == nullptr) {
              if (!check_minmax) {
                for (size_t i = 0; i < in_count; ++i) {
                  out_ptr[i] = static_cast<uint32_t>(i);
                }
                out_n = in_count;
                return;
              }
              for (size_t i = 0; i < in_count; ++i) {
                StorageT v = data[i];
                if constexpr (T == TypeId::BOOLEAN) {
                  v = (v != 0u) ? uint8_t{1} : uint8_t{0};
                }
                if (v >= lo && v <= hi) {
                  out_ptr[out_n++] = static_cast<uint32_t>(i);
                }
              }
              return;
            }

            for (size_t i = 0; i < in_count; ++i) {
              const uint32_t row =
                  (in_ptr != nullptr) ? in_ptr[i] : static_cast<uint32_t>(i);
              const uint32_t phys = is_flat ? row : v_sel[row];
              if (!all_valid && !validity->RowIsValid(phys)) {
                continue;
              }
              if (check_minmax) {
                StorageT v = data[phys];
                if constexpr (T == TypeId::BOOLEAN) {
                  v = (v != 0u) ? uint8_t{1} : uint8_t{0};
                }
                if (!(v >= lo && v <= hi)) {
                  continue;
                }
              }
              out_ptr[out_n++] = row;
            }
            return;
          }

          // Process in L1-resident `kStandardVectorSize` tiles so even 4096-row
          // PAX Mini-Blocks incur zero heap allocations while remaining 100% safe
          // for in-place compaction (`in_sel == out_sel`, since `out_n <= base`
          // before each tile and `out_n <= tile_end` after Stage B).
          std::array<uint32_t, kStandardVectorSize> cand_rows;
          std::array<uint64_t, kStandardVectorSize> cand_hashes;

          for (size_t base = 0; base < in_count; base += kStandardVectorSize) {
            const size_t tile_end =
                std::min(in_count, base + kStandardVectorSize);
            size_t cand_count = 0;

            // Stage A: filter non-NULL + Min/Max and compute exact canonical
            // 64-bit hashes via `RowLayout::HashSingleFixedValue<T>`.
            if (is_flat && all_valid && in_ptr == nullptr) {
              if (check_minmax) {
                for (size_t i = base; i < tile_end; ++i) {
                  StorageT v = data[i];
                  if constexpr (T == TypeId::BOOLEAN) {
                    v = (v != 0u) ? uint8_t{1} : uint8_t{0};
                  }
                  if (v >= lo && v <= hi) {
                    cand_rows[cand_count] = static_cast<uint32_t>(i);
                    cand_hashes[cand_count] =
                        RowLayout::HashSingleFixedValue<T>(v, /*seed=*/0);
                    ++cand_count;
                  }
                }
              } else {
                for (size_t i = base; i < tile_end; ++i) {
                  StorageT v = data[i];
                  if constexpr (T == TypeId::BOOLEAN) {
                    v = (v != 0u) ? uint8_t{1} : uint8_t{0};
                  }
                  cand_rows[cand_count] = static_cast<uint32_t>(i);
                  cand_hashes[cand_count] =
                      RowLayout::HashSingleFixedValue<T>(v, /*seed=*/0);
                  ++cand_count;
                }
              }
            } else {
              for (size_t i = base; i < tile_end; ++i) {
                const uint32_t row =
                    (in_ptr != nullptr) ? in_ptr[i] : static_cast<uint32_t>(i);
                const uint32_t phys = is_flat ? row : v_sel[row];
                if (!all_valid && !validity->RowIsValid(phys)) {
                  continue;
                }
                StorageT v = data[phys];
                if constexpr (T == TypeId::BOOLEAN) {
                  v = (v != 0u) ? uint8_t{1} : uint8_t{0};
                }
                if (check_minmax && !(v >= lo && v <= hi)) {
                  continue;
                }
                cand_rows[cand_count] = row;
                cand_hashes[cand_count] =
                    RowLayout::HashSingleFixedValue<T>(v, /*seed=*/0);
                ++cand_count;
              }
            }

            // Stage B: software-prefetched BlockedBloomFilter probe.
            for (size_t k = 0; k < cand_count; ++k) {
              if (k + kPrefetchDist < cand_count) {
                bloom.PrefetchBlock(cand_hashes[k + kPrefetchDist]);
              }
              if (bloom.MayContainHash(cand_hashes[k])) {
                out_ptr[out_n++] = cand_rows[k];
              }
            }
          }
        };

    switch (vec.type().id) {
      case TypeId::INT4: {
        const int32_t lo = check_minmax ? min_val.GetInt4() : 0;
        const int32_t hi = check_minmax ? max_val.GetInt4() : 0;
        run_fixed_minmax_bloom.operator()<TypeId::INT4>(lo, hi);
        out_sel->indices.resize(out_n);
        return out_n;
      }
      case TypeId::INT8: {
        const int64_t lo = check_minmax ? min_val.GetInt8() : 0;
        const int64_t hi = check_minmax ? max_val.GetInt8() : 0;
        run_fixed_minmax_bloom.operator()<TypeId::INT8>(lo, hi);
        out_sel->indices.resize(out_n);
        return out_n;
      }
      case TypeId::DATE: {
        const int32_t lo = check_minmax ? min_val.GetDate() : 0;
        const int32_t hi = check_minmax ? max_val.GetDate() : 0;
        run_fixed_minmax_bloom.operator()<TypeId::DATE>(lo, hi);
        out_sel->indices.resize(out_n);
        return out_n;
      }
      case TypeId::TIMESTAMP: {
        const int64_t lo = check_minmax ? min_val.GetTimestamp() : 0;
        const int64_t hi = check_minmax ? max_val.GetTimestamp() : 0;
        run_fixed_minmax_bloom.operator()<TypeId::TIMESTAMP>(lo, hi);
        out_sel->indices.resize(out_n);
        return out_n;
      }
      case TypeId::TIMESTAMPTZ: {
        const int64_t lo = check_minmax ? min_val.GetTimestampTz() : 0;
        const int64_t hi = check_minmax ? max_val.GetTimestampTz() : 0;
        run_fixed_minmax_bloom.operator()<TypeId::TIMESTAMPTZ>(lo, hi);
        out_sel->indices.resize(out_n);
        return out_n;
      }
      case TypeId::FLOAT8: {
        // When `min_max_valid` is true, neither `min_val` nor `max_val` is NaN
        // (`RecordNonNullValue` disables Min/Max on NaN), so IEEE 754 `v >= lo
        // && v <= hi` rejects probe NaN and treats `-0.0 == +0.0` identically
        // to `CompareFloat8Canonical`.
        const double lo = check_minmax ? min_val.GetFloat8() : 0.0;
        const double hi = check_minmax ? max_val.GetFloat8() : 0.0;
        run_fixed_minmax_bloom.operator()<TypeId::FLOAT8>(lo, hi);
        out_sel->indices.resize(out_n);
        return out_n;
      }
      case TypeId::NUMERIC: {
        const Int128 lo = check_minmax ? min_val.GetNumeric() : Int128{0};
        const Int128 hi = check_minmax ? max_val.GetNumeric() : Int128{0};
        run_fixed_minmax_bloom.operator()<TypeId::NUMERIC>(lo, hi);
        out_sel->indices.resize(out_n);
        return out_n;
      }
      case TypeId::BOOLEAN: {
        const uint8_t lo =
            check_minmax ? static_cast<uint8_t>(min_val.GetBool() ? 1u : 0u)
                         : uint8_t{0};
        const uint8_t hi =
            check_minmax ? static_cast<uint8_t>(max_val.GetBool() ? 1u : 0u)
                         : uint8_t{0};
        run_fixed_minmax_bloom.operator()<TypeId::BOOLEAN>(lo, hi);
        out_sel->indices.resize(out_n);
        return out_n;
      }
      default:
        break;
    }
  }

  // Varlen, composite, or mismatched-type fallback: hoisted `UnifiedVectorFormat`
  // validity checks + Min/Max + tiled prefetched Bloom probing.
  const std::span<const Vector> span_vec(&vec, 1);
  if (!check_bloom) {
    for (size_t i = 0; i < in_count; ++i) {
      const uint32_t row =
          (in_ptr != nullptr) ? in_ptr[i] : static_cast<uint32_t>(i);
      const uint32_t phys = is_flat ? row : v_sel[row];
      if (!all_valid && !validity->RowIsValid(phys)) {
        continue;
      }
      if (check_minmax && !VectorRowInMinMaxRange(vec, row, min_val, max_val)) {
        continue;
      }
      out_ptr[out_n++] = row;
    }
    out_sel->indices.resize(out_n);
    return out_n;
  }

  std::array<uint32_t, kStandardVectorSize> cand_rows;
  std::array<uint64_t, kStandardVectorSize> cand_hashes;
  for (size_t base = 0; base < in_count; base += kStandardVectorSize) {
    const size_t tile_end = std::min(in_count, base + kStandardVectorSize);
    size_t cand_count = 0;
    for (size_t i = base; i < tile_end; ++i) {
      const uint32_t row =
          (in_ptr != nullptr) ? in_ptr[i] : static_cast<uint32_t>(i);
      const uint32_t phys = is_flat ? row : v_sel[row];
      if (!all_valid && !validity->RowIsValid(phys)) {
        continue;
      }
      if (check_minmax && !VectorRowInMinMaxRange(vec, row, min_val, max_val)) {
        continue;
      }
      cand_rows[cand_count] = row;
      cand_hashes[cand_count] = single_key_layout.HashVectorTuple(
          span_vec, row, /*seed=*/0, jsonb_scratch);
      ++cand_count;
    }
    for (size_t k = 0; k < cand_count; ++k) {
      if (k + kPrefetchDist < cand_count) {
        bloom.PrefetchBlock(cand_hashes[k + kPrefetchDist]);
      }
      if (bloom.MayContainHash(cand_hashes[k])) {
        out_ptr[out_n++] = cand_rows[k];
      }
    }
  }

  out_sel->indices.resize(out_n);
  return out_n;
}

size_t RuntimeFilterState::FilterChunkComposite(
    const DataChunk& chunk, std::span<const uint32_t> probe_col_indices,
    const SelectionVector* in_sel, size_t in_count, SelectionVector* out_sel,
    std::string* scratch) const {
  if (in_count == 0) {
    out_sel->clear();
    return 0;
  }

  if (!published || probe_col_indices.size() != composite_key_types.size()) {
    if (in_sel == out_sel) {
      assert(out_sel->indices.size() >= in_count);
      out_sel->indices.resize(in_count);
      return in_count;
    }
    out_sel->indices.resize(in_count);
    uint32_t* out_ptr = out_sel->indices.data();
    if (in_sel != nullptr) {
      std::memcpy(out_ptr, in_sel->indices.data(), in_count * sizeof(uint32_t));
    } else {
      for (size_t i = 0; i < in_count; ++i) {
        out_ptr[i] = static_cast<uint32_t>(i);
      }
    }
    return in_count;
  }

  if (IsAlwaysFalse()) {
    out_sel->clear();
    return 0;
  }

  // Bind direct column pointers without allocating temporary `Vector` buffers
  // per chunk; stack-allocate up to 16 composite key columns and spill to a
  // tiny pointer vector strictly for wider keys.
  const size_t k = probe_col_indices.size();
  constexpr size_t kInlineCompositeCols = 16;
  std::array<const Vector*, kInlineCompositeCols> stack_vecs{};
  std::vector<const Vector*> heap_vecs;
  std::span<const Vector* const> probe_vecs;

  if (k <= kInlineCompositeCols) {
    for (size_t c = 0; c < k; ++c) {
      const Vector& src = chunk.data(probe_col_indices[c]);
      if (src.type().id == TypeId::SQL_NULL ||
          (src.vector_type() == VectorType::CONSTANT && src.IsNull(0))) {
        out_sel->clear();
        return 0;
      }
      stack_vecs[c] = &src;
    }
    probe_vecs = std::span<const Vector* const>(stack_vecs.data(), k);
  } else {
    heap_vecs.resize(k);
    for (size_t c = 0; c < k; ++c) {
      const Vector& src = chunk.data(probe_col_indices[c]);
      if (src.type().id == TypeId::SQL_NULL ||
          (src.vector_type() == VectorType::CONSTANT && src.IsNull(0))) {
        out_sel->clear();
        return 0;
      }
      heap_vecs[c] = &src;
    }
    probe_vecs = std::span<const Vector* const>(heap_vecs.data(), k);
  }

  const uint32_t* in_ptr = nullptr;
  if (in_sel == out_sel) {
    assert(out_sel->indices.size() >= in_count);
    in_ptr = out_sel->indices.data();
  } else {
    out_sel->indices.resize(in_count);
    in_ptr = (in_sel != nullptr) ? in_sel->indices.data() : nullptr;
  }
  uint32_t* out_ptr = out_sel->indices.data();
  size_t out_n = 0;

  if (exact_in_list_enabled) {
    std::string local_key;
    std::string* enc_key = (scratch != nullptr) ? scratch : &local_key;
    for (size_t i = 0; i < in_count; ++i) {
      const uint32_t row =
          (in_ptr != nullptr) ? in_ptr[i] : static_cast<uint32_t>(i);
      bool any_null = false;
      for (size_t c = 0; c < k; ++c) {
        if (probe_vecs[c]->IsNull(row)) {
          any_null = true;
          break;
        }
      }
      if (any_null) {
        continue;
      }
      EncodeVectorTupleKey(probe_vecs, row, enc_key);
      if (std::binary_search(exact_composite_keys.begin(),
                             exact_composite_keys.end(), *enc_key)) {
        out_ptr[out_n++] = row;
      }
    }
    out_sel->indices.resize(out_n);
    return out_n;
  }

  const bool check_bloom = bloom.enabled();
  if (!check_bloom) {
    for (size_t i = 0; i < in_count; ++i) {
      const uint32_t row =
          (in_ptr != nullptr) ? in_ptr[i] : static_cast<uint32_t>(i);
      bool any_null = false;
      for (size_t c = 0; c < k; ++c) {
        if (probe_vecs[c]->IsNull(row)) {
          any_null = true;
          break;
        }
      }
      if (!any_null) {
        out_ptr[out_n++] = row;
      }
    }
    out_sel->indices.resize(out_n);
    return out_n;
  }

  constexpr size_t kPrefetchDist = 16;
  std::array<uint32_t, kStandardVectorSize> cand_rows;
  std::array<uint64_t, kStandardVectorSize> cand_hashes;
  for (size_t base = 0; base < in_count; base += kStandardVectorSize) {
    const size_t tile_end = std::min(in_count, base + kStandardVectorSize);
    size_t cand_count = 0;
    for (size_t i = base; i < tile_end; ++i) {
      const uint32_t row =
          (in_ptr != nullptr) ? in_ptr[i] : static_cast<uint32_t>(i);
      bool any_null = false;
      for (size_t c = 0; c < k; ++c) {
        if (probe_vecs[c]->IsNull(row)) {
          any_null = true;
          break;
        }
      }
      if (any_null) {
        continue;
      }
      cand_rows[cand_count] = row;
      cand_hashes[cand_count] = composite_layout.HashVectorTuple(
          probe_vecs, row, /*seed=*/0, scratch);
      ++cand_count;
    }
    for (size_t j = 0; j < cand_count; ++j) {
      if (j + kPrefetchDist < cand_count) {
        bloom.PrefetchBlock(cand_hashes[j + kPrefetchDist]);
      }
      if (bloom.MayContainHash(cand_hashes[j])) {
        out_ptr[out_n++] = cand_rows[j];
      }
    }
  }

  out_sel->indices.resize(out_n);
  return out_n;
}

// =============================================================================
// RuntimeFilterRegistry
// =============================================================================

void RuntimeFilterRegistry::Publish(uint32_t filter_id,
                                    std::shared_ptr<RuntimeFilterState> state) {
  std::lock_guard<std::mutex> lk(mu_);
  filters_[filter_id] = std::move(state);
}

std::shared_ptr<const RuntimeFilterState> RuntimeFilterRegistry::Find(
    uint32_t filter_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = filters_.find(filter_id);
  return (it != filters_.end()) ? it->second : nullptr;
}

}  // namespace rocksql
