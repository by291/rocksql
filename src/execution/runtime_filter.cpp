// =============================================================================
// execution/runtime_filter.cpp — Hash Join Runtime Filters (Bloom + Min/Max)
// =============================================================================

#include "execution/runtime_filter.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>

#include "execution/tuple_utils.hpp"
#include "storage/row_codec.hpp"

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
    case TypeId::ARRAY:
    case TypeId::STRUCT: {
      auto res = RowCodec::DecodeCompositeCell(t, layout.GetStringView(ptr, col));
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

void BlockedBloomFilter::Init(size_t expected_keys, MemoryTracker* tracker,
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
    const uint64_t bytes =
        static_cast<uint64_t>(chosen_blocks) * sizeof(Block);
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
  const size_t block_idx =
      static_cast<size_t>(hash >> 32) & (num_blocks_ - 1);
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
  const size_t block_idx =
      static_cast<size_t>(hash >> 32) & (num_blocks_ - 1);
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
  const uint64_t bit_count =
      static_cast<uint64_t>(num_blocks_) * kBitsPerBlock;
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

RuntimeFilterState::RuntimeFilterState(uint32_t id, LogicalType type,
                                       MemoryManager* mem_mgr,
                                       uint64_t work_mem_bytes)
    : tracker(mem_mgr, work_mem_bytes),
      filter_id(id),
      key_type(type),
      single_key_layout(std::vector<LogicalType>{type}) {
  if (!SupportsMinMax(type)) {
    min_max_disabled = true;
  }
}

bool RuntimeFilterState::SupportsMinMax(LogicalType type) noexcept {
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
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return false;
  }
  return false;
}

void RuntimeFilterState::RecordNonNullValue(const Value& val) {
  if (val.IsNull()) {
    return;
  }
  has_non_null_key = true;

  if (min_max_disabled) {
    return;
  }

  // Disable Min/Max on `FLOAT8 NaN` while keeping canonical Bloom active.
  if (key_type.id == TypeId::FLOAT8 && std::isnan(val.GetFloat8())) {
    min_max_disabled = true;
    min_max_valid = false;
    return;
  }

  if (!min_max_valid) {
    min_val = val;
    max_val = val;
    min_max_valid = true;
    return;
  }

  if (CompareNonNullPgValues(val, min_val) < 0) {
    min_val = val;
  }
  if (CompareNonNullPgValues(val, max_val) > 0) {
    max_val = val;
  }
}

void RuntimeFilterState::BuildFromInMemoryBuild(
    const RowLayout& build_layout, const TupleDataCollection& build_tuples,
    size_t key_col_idx, uint64_t total_rows, size_t distinct_key_estimate,
    const std::vector<bool>& null_safe_keys, size_t num_join_keys,
    uint64_t work_mem_bytes) {
  total_build_rows = total_rows;
  has_non_null_key = false;
  min_max_valid = false;
  bloom.Reset();

  const uint64_t row_count = build_tuples.RowCount();
  if (total_build_rows == 0 || row_count == 0) {
    published = true;
    return;
  }

  // Cap in-memory Bloom size at `min(2 MiB, max(64 KiB, work_mem / 4))`.
  const size_t max_bloom_bytes = std::min<size_t>(
      2ULL * 1024ULL * 1024ULL,
      std::max<size_t>(64ULL * 1024ULL,
                       static_cast<size_t>(work_mem_bytes / 4ULL)));
  const size_t est =
      std::max<size_t>(1, distinct_key_estimate > 0 ? distinct_key_estimate
                                                    : static_cast<size_t>(row_count));
  bloom.Init(est, &tracker, max_bloom_bytes);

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
    if (!min_max_disabled) {
      RecordNonNullValue(ReadCompactValue(build_layout, ptr, key_col_idx));
    }
    if (bloom.enabled()) {
      const uint64_t h = build_layout.HashCompactRowRange(
          ptr, key_col_idx, 1, /*seed=*/0, &jsonb_scratch);
      bloom.InsertHash(h);
    }
  }

  if (!has_non_null_key) {
    bloom.Reset();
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

void RuntimeFilterState::MergeFrom(const RuntimeFilterState& other) {
  total_build_rows += other.total_build_rows;
  if (!other.has_non_null_key) {
    return;
  }

  const bool self_had_keys = has_non_null_key;
  has_non_null_key = true;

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

  if (!self_had_keys && !bloom.enabled() && other.bloom.enabled()) {
    // Self had no keys yet (empty worker): adopt `other`'s Bloom shape and OR.
    bloom.Init(other.bloom.num_blocks() * kBitsPerBlock / kBitsPerKey, &tracker,
               other.bloom.num_blocks() * sizeof(BlockedBloomFilter::Block));
    bloom.MergeFrom(other.bloom);
  } else {
    bloom.MergeFrom(other.bloom);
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
  if (min_max_valid) {
    if (CompareNonNullPgValues(val, min_val) < 0 ||
        CompareNonNullPgValues(val, max_val) > 0) {
      return false;
    }
  }
  if (bloom.enabled()) {
    Vector single_vec(key_type, 1);
    single_vec.SetValue(0, val);
    const std::span<const Vector> span_vec(&single_vec, 1);
    const uint64_t h = single_key_layout.HashVectorTuple(
        span_vec, 0, /*seed=*/0, jsonb_scratch);
    return bloom.MayContainHash(h);
  }
  return true;
}

size_t RuntimeFilterState::FilterChunk(const DataChunk& chunk, uint32_t col_idx,
                                       const SelectionVector* in_sel,
                                       size_t in_count,
                                       SelectionVector* out_sel,
                                       std::string* jsonb_scratch) const {
  out_sel->clear();
  if (in_count == 0) {
    return 0;
  }

  if (!published) {
    out_sel->reserve(in_count);
    for (size_t i = 0; i < in_count; ++i) {
      out_sel->indices.push_back(
          in_sel != nullptr ? in_sel->indices[i] : static_cast<uint32_t>(i));
    }
    return in_count;
  }

  if (IsAlwaysFalse()) {
    return 0;
  }

  const Vector& vec = chunk.data(col_idx);
  if (vec.type().id == TypeId::SQL_NULL) {
    return 0;
  }

  const bool check_minmax = min_max_valid;
  const bool check_bloom = bloom.enabled();
  const std::span<const Vector> span_vec(&vec, 1);

  out_sel->reserve(in_count);
  for (size_t i = 0; i < in_count; ++i) {
    const uint32_t row =
        (in_sel != nullptr) ? in_sel->indices[i] : static_cast<uint32_t>(i);
    if (vec.IsNull(row)) {
      continue;
    }
    if (check_minmax && !VectorRowInMinMaxRange(vec, row, min_val, max_val)) {
      continue;
    }
    if (check_bloom) {
      const uint64_t h = single_key_layout.HashVectorTuple(
          span_vec, row, /*seed=*/0, jsonb_scratch);
      if (!bloom.MayContainHash(h)) {
        continue;
      }
    }
    out_sel->indices.push_back(row);
  }
  return out_sel->size();
}

// =============================================================================
// RuntimeFilterRegistry
// =============================================================================

void RuntimeFilterRegistry::Publish(
    uint32_t filter_id, std::shared_ptr<RuntimeFilterState> state) {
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
