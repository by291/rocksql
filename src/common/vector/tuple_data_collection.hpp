#pragma once

// =============================================================================
// common/vector/tuple_data_collection.hpp — Compact Row Layout & Block Tuple Store
// =============================================================================
//
// Cache-friendly, block-allocated row storage replacing `std::vector<Value>`
// materialization inside blocking operators (`Sort`, `Distinct`, and in Phase
// 3.1b `HashAgg`, `HashJoin`, `NestedLoopJoin`):
//
//   1. `RowLayout`:
//      Describes the fixed-width byte layout of a tuple schema:
//        `[null_bitmap: (N + 7) / 8 bytes][col_0][col_1]...[col_{N-1}]`
//      padded to an 8-byte multiple (`min 8 bytes` even for 0-column schemas).
//      Variable-length columns (`TEXT`, `BYTEA`, `JSONB`) use a 16-byte
//      `CompactStringSlot`:
//        - `len <= 12`: stored completely inline (zero arena allocation, zero
//          pointer chasing, zero-filled tail bytes).
//        - `len > 12`:  first 4 bytes stored as an inline prefix (for fast
//          inequality/comparison rejection on `TEXT`/`BYTEA`) + stable 8-byte
//          `const char*` pointing into a pointer-stable heap arena.
//      All multi-byte reads/writes use `std::memcpy` for strict-aliasing and
//      unaligned-access safety.
//
//   2. `TupleDataCollection`:
//      Stores fixed-width rows in 64 KiB `DataBlock`s (or `row_width` when a
//      single row exceeds 64 KiB) and out-of-line varlen bytes in 64 KiB
//      pointer-stable `HeapBlock`s (plus dedicated `large_heap_blocks_` for
//      single values > 64 KiB). Supports O(1) random access via contiguous
//      `uint64_t row_id`, direct `DataChunk` append/gather (respecting `FLAT`,
//      `CONSTANT`, and `DICTIONARY` vectors), exact `OperatorMemoryPool*` byte
//      accounting, and binary-safe spill serialization.
//
//   3. `RowBuffer`:
//      Non-copyable, non-movable single-row buffer backed by `std::vector<char>`
//      (explicitly avoiding `std::string` SSO pointer invalidation) used by
//      external `Sort` K-way merge cursors so on-disk merge heads reuse the
//      exact same `RowLayout::CompareRows` and `WriteCompactRowToChunk` paths.
// =============================================================================

#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/hash_utils.hpp"
#include "common/base/status.hpp"
#include "common/memory_pool.hpp"
#include "common/types/type.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/type_traits.hpp"

namespace rocksql {

// Sort ordering specification for a single key column in `RowLayout`.
struct SortOrderSpec {
  bool is_desc = false;
  bool nulls_first = false;
};

// Fixed 24-byte normalized sort key entry pairing a 16-byte unsigned
// lexicographical PostgreSQL total-order prefix with its compact `row_id`.
struct SortKeyEntry {
  static constexpr size_t kPrefixBytes = 16;
  uint8_t prefix[kPrefixBytes];
  uint64_t row_id;
};
static_assert(sizeof(SortKeyEntry) == 24);

// Precomputed plan describing how leading sort key columns map into the 16-byte
// normalized prefix of `SortKeyEntry`.
struct SortPrefixPlan {
  size_t encoded_cols = 0;    // Leading key columns represented in `prefix`
  size_t active_bytes = 0;    // Populated bytes in `prefix` (`<= 16`)
  bool prefix_exact = false;  // True iff 16B prefix is a lossless total order
                              // across ALL `order_specs` (zero `CompareRows`
                              // tie-breaking needed)
};

// 16-byte inline/prefix string slot stored inside `RowLayout` fixed rows for
// `TEXT`, `BYTEA`, and `JSONB` columns.
struct CompactStringSlot {
  static constexpr uint32_t kInlineMaxBytes = 12;
  static constexpr size_t kSlotBytes = 16;

  // Writes a string of length `<= kInlineMaxBytes` inline and zero-fills any
  // unused tail bytes in `[4 + len .. 15]`.
  static void WriteInline(uint8_t* dst, std::string_view sv) noexcept;

  // Writes a string of length `> kInlineMaxBytes` storing its 4-byte prefix
  // at `[4..7]` and its stable arena pointer `heap_ptr` at `[8..15]`.
  static void WriteOutOfLine(uint8_t* dst, std::string_view sv,
                             const char* heap_ptr) noexcept;

  // Reads the byte length stored in `[0..3]`.
  [[nodiscard]] static uint32_t ReadLength(const uint8_t* src) noexcept;

  // Returns a zero-copy `std::string_view` over either the inline bytes or the
  // out-of-line arena allocation.
  [[nodiscard]] static std::string_view ReadView(const uint8_t* src) noexcept;
};

// Fixed-width compact tuple layout descriptor and PG-exact row operations.
class RowLayout {
 public:
  // Non-copyable, non-movable standalone single-row container used by external
  // merge cursors. Varlen payloads are backed by `std::vector<char>` (never
  // `std::string` SSO) and sized in a single allocation before patching
  // out-of-line `CompactStringSlot` pointers.
  struct RowBuffer {
    RowBuffer() = default;
    ~RowBuffer() = default;

    RowBuffer(const RowBuffer&) = delete;
    RowBuffer& operator=(const RowBuffer&) = delete;
    RowBuffer(RowBuffer&&) = delete;
    RowBuffer& operator=(RowBuffer&&) = delete;

    std::vector<uint8_t> fixed_slot;
    std::vector<char> varlen_arena;
    bool valid = false;

    [[nodiscard]] const uint8_t* Data() const noexcept {
      return fixed_slot.data();
    }

    void Clear() noexcept {
      valid = false;
      varlen_arena.clear();
    }
  };

  RowLayout() = default;
  explicit RowLayout(std::vector<LogicalType> types);

  // --- Layout Metadata -------------------------------------------------------

  [[nodiscard]] const std::vector<LogicalType>& types() const noexcept {
    return types_;
  }
  [[nodiscard]] size_t column_count() const noexcept { return types_.size(); }
  [[nodiscard]] size_t bitmap_bytes() const noexcept { return bitmap_bytes_; }
  [[nodiscard]] size_t row_width() const noexcept { return row_width_; }
  [[nodiscard]] size_t column_offset(size_t col) const noexcept {
    return col_offsets_[col];
  }
  [[nodiscard]] bool has_varlen() const noexcept { return has_varlen_; }

  // --- Null Bitmap & Typed Field Accessors -----------------------------------

  [[nodiscard]] static bool IsNull(const uint8_t* row, size_t col) noexcept {
    return (row[col >> 3] & static_cast<uint8_t>(1U << (col & 7U))) != 0;
  }

  static void SetNull(uint8_t* row, size_t col) noexcept {
    row[col >> 3] |= static_cast<uint8_t>(1U << (col & 7U));
  }

  static void SetNotNull(uint8_t* row, size_t col) noexcept {
    row[col >> 3] &= static_cast<uint8_t>(~(1U << (col & 7U)));
  }

  [[nodiscard]] bool GetBool(const uint8_t* row, size_t col) const noexcept;
  [[nodiscard]] int32_t GetInt4(const uint8_t* row, size_t col) const noexcept;
  [[nodiscard]] int64_t GetInt8(const uint8_t* row, size_t col) const noexcept;
  [[nodiscard]] double GetFloat8(const uint8_t* row, size_t col) const noexcept;
  [[nodiscard]] Int128 GetNumeric(const uint8_t* row,
                                  size_t col) const noexcept;
  [[nodiscard]] int32_t GetDate(const uint8_t* row, size_t col) const noexcept;
  [[nodiscard]] int64_t GetTimestamp(const uint8_t* row,
                                     size_t col) const noexcept;
  [[nodiscard]] int64_t GetTimestampTz(const uint8_t* row,
                                       size_t col) const noexcept;
  [[nodiscard]] PgInterval GetInterval(const uint8_t* row,
                                       size_t col) const noexcept;
  [[nodiscard]] PgUuid GetUuid(const uint8_t* row, size_t col) const noexcept;
  [[nodiscard]] std::string_view GetStringView(const uint8_t* row,
                                               size_t col) const noexcept;

  // --- PG-Exact Comparison (Sort) --------------------------------------------

  // Compares column `col` of `lhs` and `rhs` honoring `is_desc` and
  // `nulls_first` (`-1`, `0`, or `+1`). Matches PostgreSQL total order for all
  // 13 scalar types (including FLOAT8 NaN/-0.0, INTERVAL, UUID, TEXT/BYTEA
  // unsigned bytes, and JSONB container order).
  [[nodiscard]] int CompareColumn(const uint8_t* lhs, const uint8_t* rhs,
                                  size_t col, bool is_desc,
                                  bool nulls_first) const;

  // Compares two non-NULL compact cells of identical `LogicalType` stored in
  // potentially distinct `RowLayout`s (`this` vs `rhs_layout`) under exact
  // PostgreSQL total order across all scalar, JSONB, ARRAY, and STRUCT types.
  [[nodiscard]] int CompareNonNullCells(const RowLayout& rhs_layout,
                                        const uint8_t* lhs, size_t lhs_col,
                                        const uint8_t* rhs,
                                        size_t rhs_col) const;

  // Compares leading columns `[0 .. order_specs.size())` of `lhs` and `rhs`.
  [[nodiscard]] int CompareRows(
      const uint8_t* lhs, const uint8_t* rhs,
      std::span<const SortOrderSpec> order_specs) const;

  // Analyzes leading key columns `[0 .. order_specs.size())` and returns the
  // `SortPrefixPlan` describing active byte budget and lossless exactness.
  [[nodiscard]] SortPrefixPlan BuildSortPrefixPlan(
      std::span<const SortOrderSpec> order_specs) const noexcept;

  // Encodes compact `row` into `out_prefix[0 .. SortKeyEntry::kPrefixBytes)`
  // according to `plan` and `order_specs` so unsigned lexicographical byte
  // order (`std::memcmp`) is strictly monotonic with `CompareRows(lhs, rhs,
  // order_specs)`. Bytes `[plan.active_bytes .. 16)` are strictly zero-filled.
  void EncodeSortPrefix16(
      const uint8_t* row, std::span<const SortOrderSpec> order_specs,
      const SortPrefixPlan& plan,
      uint8_t out_prefix[SortKeyEntry::kPrefixBytes]) const noexcept;

  // Compares leading key vectors `key_vecs[0 .. order_specs.size())` at
  // `row_idx` directly against compact `compact_row` with zero boxing or
  // temporary allocations (`TopN` fast-reject path).
  [[nodiscard]] int CompareVectorsToCompactRow(
      std::span<const Vector> key_vecs, size_t row_idx,
      const uint8_t* compact_row, std::span<const SortOrderSpec> order_specs,
      size_t col_offset = 0) const;

  // Zero-copy PG-exact comparison of two `Vector` cells sharing an identical
  // `LogicalType`, honoring `is_desc` and `nulls_first` across all 13 scalar
  // types (`MergeJoin` streaming comparison).
  [[nodiscard]] static int CompareVectorColumns(const Vector& lhs,
                                                size_t lhs_row,
                                                const Vector& rhs,
                                                size_t rhs_row, bool is_desc,
                                                bool nulls_first);

  // Packs `vecs[0 .. column_count())` at `row_idx` directly into a standalone
  // non-movable `RowBuffer` with single-allocation `varlen_arena` backing.
  void PackVectorTupleToBuffer(std::span<const Vector> vecs, size_t row_idx,
                               RowBuffer* dst) const;

  // --- Canonical PG Hashing & Distinctness Equality --------------------------

  // Domain-separation constants shared across all `RowLayout` hash paths and
  // `HashSingleFixedValue<T>`.
  static constexpr uint64_t kHashInitConstant = 0x517cc1b727220a95ULL;
  static constexpr uint64_t kNullMixTag = 0x9e3779b97f4a7c15ULL;
  static constexpr uint64_t kNonNullMixTag = 0x2545f4914f6cdd1dULL;

  // Mixes one non-NULL fixed-width scalar value into rolling hash `*h` using
  // PostgreSQL canonical normalization (`-0.0 == +0.0`, canonical quiet NaN,
  // zero-extended 32-bit `INT4`/`DATE`, canonical 128-bit `INTERVAL` total
  // microseconds, and XXH3-folded 16-byte `UUID`). Single source of truth for
  // all `RowLayout` hash methods and `RuntimeFilterState::FilterChunk`.
  template <TypeId T>
  static void MixNonNullFixedValue(
      uint64_t* h, typename TypeTraits<T>::VectorStorageType val) noexcept {
    static_assert(TypeTraits<T>::kIsFixedWidth,
                  "MixNonNullFixedValue requires a fixed-width TypeId");
    if constexpr (T == TypeId::BOOLEAN) {
      HashCombine64(h, val != 0 ? 1ULL : 0ULL);
    } else if constexpr (T == TypeId::INT4 || T == TypeId::DATE) {
      // Zero-extend 32-bit signed values via `uint32_t` (never sign-extend!) to
      // keep vector-side and compact-row-side hashes bit-for-bit identical.
      HashCombine64(h, static_cast<uint64_t>(static_cast<uint32_t>(val)));
    } else if constexpr (T == TypeId::INT8 || T == TypeId::TIMESTAMP ||
                         T == TypeId::TIMESTAMPTZ) {
      HashCombine64(h, static_cast<uint64_t>(val));
    } else if constexpr (T == TypeId::FLOAT8) {
      uint64_t bits = 0;
      if (std::isnan(val)) {
        // Canonical quiet NaN bit pattern so all NaN representations hash
        // identically.
        bits = 0x7ff8000000000000ULL;
      } else if (val == 0.0) {
        // Normalize -0.0 and +0.0 to identical canonical zero bits.
        bits = 0ULL;
      } else {
        std::memcpy(&bits, &val, sizeof(bits));
      }
      HashCombine64(h, bits);
    } else if constexpr (T == TypeId::NUMERIC) {
      const UInt128 u = static_cast<UInt128>(val);
      HashCombine64(h, static_cast<uint64_t>(u));
      HashCombine64(h, static_cast<uint64_t>(u >> 64));
    } else if constexpr (T == TypeId::INTERVAL) {
      // Hash PostgreSQL's canonical 128-bit total-microsecond representation so
      // `INTERVAL '1 mon'` and `INTERVAL '30 days'` always hash identically.
      const UInt128 u = static_cast<UInt128>(IntervalTotalUsecs(val));
      HashCombine64(h, static_cast<uint64_t>(u));
      HashCombine64(h, static_cast<uint64_t>(u >> 64));
    } else if constexpr (T == TypeId::UUID) {
      HashCombine64(h, HashRawBytes64(val.bytes.data(), val.bytes.size(), *h));
    }
  }

  // Computes the canonical 64-bit PG hash of a single non-NULL fixed-width
  // value with `seed`, guaranteed bit-for-bit identical to
  // `HashCompactRowRange` / `HashVectorTuple` on a 1-column schema.
  template <TypeId T>
  [[nodiscard]] static uint64_t HashSingleFixedValue(
      typename TypeTraits<T>::VectorStorageType val,
      uint64_t seed = 0) noexcept {
    static_assert(TypeTraits<T>::kIsFixedWidth,
                  "HashSingleFixedValue requires a fixed-width TypeId");
    uint64_t h = HashInit64(seed);
    HashCombine64(&h, kNonNullMixTag);
    MixNonNullFixedValue<T>(&h, val);
    return HashFinalize64(h, seed);
  }

  // Computes a 64-bit SplitMix64-avalanched canonical PG hash over all columns
  // of `chunk` at logical row `row_idx` (or a sub-range `[start_col,
  // start_col + col_count)`). `jsonb_scratch` is an optional reusable buffer
  // avoiding per-row allocations when hashing `JSONB` columns.
  [[nodiscard]] uint64_t HashChunkRow(
      const DataChunk& chunk, size_t row_idx, uint64_t seed = 0,
      std::string* jsonb_scratch = nullptr) const;
  [[nodiscard]] uint64_t HashChunkRowRange(
      const DataChunk& chunk, size_t row_idx, size_t start_col,
      size_t col_count, uint64_t seed = 0,
      std::string* jsonb_scratch = nullptr) const;

  // Computes the identical canonical PG hash directly over a compact row or a
  // caller-supplied vector span (`vecs.size() <= types_.size()`).
  [[nodiscard]] uint64_t HashVectorTuple(
      std::span<const Vector> vecs, size_t row_idx, uint64_t seed = 0,
      std::string* jsonb_scratch = nullptr) const;

  // Pointer-span overload of `HashVectorTuple` allowing callers (such as
  // composite Runtime Filter probes) to hash arbitrary non-contiguous columns
  // directly from a `DataChunk` without allocating temporary `Vector` wrappers.
  [[nodiscard]] uint64_t HashVectorTuple(
      std::span<const Vector* const> vecs, size_t row_idx, uint64_t seed = 0,
      std::string* jsonb_scratch = nullptr) const;

  // Column-major vectorized counterpart of `HashVectorTuple`: computes
  // bit-for-bit identical 64-bit SplitMix64-avalanched canonical PG hashes for
  // rows `[0 .. count)` into `out_hashes[0 .. count)`.
  //
  // Hoists `Vector::ToUnifiedFormat` and `TypeId` dispatch outside the row loop
  // so multi-column join keys avoid per-row variant/type switches. Callers can
  // pass reusable `jsonb_scratch` and `fmt_scratch` buffers to eliminate all
  // per-batch heap allocations on hot build/probe paths.
  void HashVectorTupleBatch(std::span<const Vector> vecs, size_t count,
                            uint64_t seed, uint64_t* out_hashes,
                            std::string* jsonb_scratch = nullptr,
                            UnifiedVectorFormat* fmt_scratch = nullptr) const;

  // Counterpart of `HashVectorTupleBatch` reusing caller-unpacked
  // `UnifiedVectorFormat` views `fmts` (`fmts.size() == vecs.size()`) so
  // operators like `HashAggSink` unpack each key column once across hashing,
  // key comparison, and row insertion.
  void HashVectorTupleBatchUnified(std::span<const Vector> vecs,
                                   std::span<const UnifiedVectorFormat> fmts,
                                   size_t count, uint64_t seed,
                                   uint64_t* out_hashes,
                                   std::string* jsonb_scratch = nullptr) const;

  [[nodiscard]] uint64_t HashCompactRow(
      const uint8_t* row, uint64_t seed = 0,
      std::string* jsonb_scratch = nullptr) const;
  [[nodiscard]] uint64_t HashCompactRowRange(
      const uint8_t* row, size_t start_col, size_t col_count, uint64_t seed = 0,
      std::string* jsonb_scratch = nullptr) const;
  [[nodiscard]] uint64_t HashCompactRowCols(
      const uint8_t* row, std::span<const size_t> col_indices,
      uint64_t seed = 0, std::string* jsonb_scratch = nullptr) const;

  // PostgreSQL `IS NOT DISTINCT FROM` equality across all columns (or a
  // leading/sub-range of columns) honoring NULL == NULL, `-0.0 == +0.0`,
  // `NaN == NaN`, `INTERVAL '1 mon' == '30 days'`, and `JSONB '1' == '1.0'`.
  [[nodiscard]] bool EqualCompactRowToChunk(const uint8_t* compact_row,
                                            const DataChunk& chunk,
                                            size_t chunk_row) const;
  [[nodiscard]] bool EqualCompactRowRangeToVectors(const uint8_t* compact_row,
                                                   size_t start_col,
                                                   std::span<const Vector> vecs,
                                                   size_t vec_row) const;

  // Counterpart of `EqualCompactRowRangeToVectors` reusing caller-unpacked
  // `UnifiedVectorFormat` views `fmts` (`fmts.size() == vecs.size()`), avoiding
  // per-row `Vector::IsNull` and `std::get_if` dispatch inside probe loops.
  [[nodiscard]] bool EqualCompactRowRangeToUnified(
      const uint8_t* compact_row, size_t start_col,
      std::span<const Vector> vecs, std::span<const UnifiedVectorFormat> fmts,
      size_t vec_row) const;
  [[nodiscard]] bool EqualCompactRows(const uint8_t* lhs,
                                      const uint8_t* rhs) const;
  [[nodiscard]] bool EqualCompactRowRanges(const uint8_t* lhs,
                                           const uint8_t* rhs, size_t start_col,
                                           size_t col_count) const;

  // --- Direct Chunk Projection & Binary Spill Serialization ------------------

  // Writes columns `[col_offset .. col_offset + col_count)` from compact `row`
  // into `dst->data(0 .. col_count - 1)` (or starting at `dst_col_offset`) at
  // `dst_row`.
  void WriteCompactRowToChunk(const uint8_t* row, size_t col_offset,
                              size_t col_count, DataChunk* dst,
                              size_t dst_row) const;
  void WriteCompactRowToChunkAt(const uint8_t* row, size_t src_col_offset,
                                size_t col_count, DataChunk* dst,
                                size_t dst_row, size_t dst_col_offset) const;

  // Serializes a compact row, `DataChunk` row, or vector span into a
  // self-contained binary spill record `[null_bitmap][non-null column payloads]`.
  [[nodiscard]] Status SerializeRow(const uint8_t* row, std::string* out) const;
  [[nodiscard]] Status SerializeChunkRow(const DataChunk& chunk, size_t row_idx,
                                         std::string* out) const;
  [[nodiscard]] Status SerializeVectorTuple(std::span<const Vector> vecs,
                                            size_t row_idx,
                                            std::string* out) const;

  // Decodes a binary spill record directly into a non-movable `RowBuffer`
  // (using a 2-pass pre-sized `varlen_arena` so pointers never dangle).
  [[nodiscard]] Status DeserializeRowToBuffer(std::string_view bytes,
                                              RowBuffer* dst) const;

  // Decodes columns `[col_offset .. col_offset + col_count)` from a binary
  // spill record straight into `dst->data(dst_col_offset .. +col_count)` at
  // `dst_row`.
  [[nodiscard]] Status DeserializeRowToChunk(std::string_view bytes,
                                             size_t col_offset,
                                             size_t col_count, DataChunk* dst,
                                             size_t dst_row) const;
  [[nodiscard]] Status DeserializeRowToChunkAt(std::string_view bytes,
                                               size_t src_col_offset,
                                               size_t col_count, DataChunk* dst,
                                               size_t dst_row,
                                               size_t dst_col_offset) const;

  // Returns the fixed slot width in bytes for a single column type.
  [[nodiscard]] static size_t FixedColumnSize(TypeId id) noexcept;

 private:
  std::vector<LogicalType> types_;
  std::vector<size_t> col_offsets_;
  size_t bitmap_bytes_ = 0;
  size_t row_width_ = 8;
  bool has_varlen_ = false;
};

// Block-allocated, pointer-stable collection of compact rows with exact
// `OperatorMemoryPool` byte accounting.
class TupleDataCollection {
 public:
  static constexpr size_t kDataBlockBytes = 64 * 1024;
  static constexpr size_t kHeapBlockBytes = 64 * 1024;

  // Sentinel row ID accepted by `GatherColumns` to emit NULL cells across all
  // gathered columns (e.g., unmatched LEFT/FULL/SINGLE outer join rows).
  static constexpr uint64_t kNullRowId = std::numeric_limits<uint64_t>::max();

  explicit TupleDataCollection(std::vector<LogicalType> types,
                               OperatorMemoryPool* tracker = nullptr);
  explicit TupleDataCollection(RowLayout layout,
                               OperatorMemoryPool* tracker = nullptr);
  ~TupleDataCollection() noexcept;

  TupleDataCollection(const TupleDataCollection&) = delete;
  TupleDataCollection& operator=(const TupleDataCollection&) = delete;
  TupleDataCollection(TupleDataCollection&& other) noexcept;
  TupleDataCollection& operator=(TupleDataCollection&& other) noexcept;

  // Appends a single row from `chunk` at logical row `chunk_row` and returns
  // its contiguous `row_id`.
  [[nodiscard]] uint64_t AppendRow(const DataChunk& chunk, size_t chunk_row);

  // Appends a single row assembled from an arbitrary vector span (e.g.,
  // `[sort_keys..., payload_cols...]`) at logical row `row_idx`.
  [[nodiscard]] uint64_t AppendRowFromVectors(std::span<const Vector> cols,
                                              size_t row_idx);

  // Appends a single row assembled from `cols` and their caller-unpacked
  // `UnifiedVectorFormat` views `fmts` at logical row `row_idx`.
  [[nodiscard]] uint64_t AppendRowFromUnified(
      std::span<const Vector> cols, std::span<const UnifiedVectorFormat> fmts,
      size_t row_idx);

  // Appends all rows `[0 .. chunk.size())` of `chunk`.
  void AppendChunk(const DataChunk& chunk);

  // Bounded variants enforcing `OperatorMemoryPool` capacity BEFORE allocating
  // new data or heap blocks, returning `SqlState::OUT_OF_MEMORY` (`53200`) on
  // cap overflow with zero leaked reservations.
  [[nodiscard]] Status TryAppendRow(const DataChunk& chunk, size_t chunk_row);
  [[nodiscard]] Status TryAppendChunk(const DataChunk& chunk);

  // Appends a compact row sharing the identical `RowLayout` (copying fixed
  // bytes + out-of-line varlen arena slices with zero `Value` boxing).
  [[nodiscard]] uint64_t AppendCompactRow(const uint8_t* src_row);

  // Decodes a binary spill record produced by `RowLayout::SerializeRow` or
  // `SerializeChunkRow` directly into the collection and returns its `row_id`.
  [[nodiscard]] Result<uint64_t> AppendSerializedRow(std::string_view bytes);

  // Returns the additional block/heap bytes that `AppendSerializedRow(bytes)`
  // will allocate from `tracker_`, returning `0` when the row fits inside
  // existing `data_blocks_` and `heap_blocks_`.
  [[nodiscard]] uint64_t EstimateSerializedRowAdditionalBytes(
      std::string_view bytes) const noexcept;

  // Returns an O(1) pointer to compact row `row_id` via power-of-2 shift/mask
  // block addressing. Precondition: `row_id < RowCount()`.
  [[nodiscard]] const uint8_t* RowPtr(uint64_t row_id) const noexcept {
    assert(row_id < row_count_);
    const size_t block_idx =
        static_cast<size_t>(row_id >> rows_per_block_shift_);
    const size_t offset_in_block =
        static_cast<size_t>(row_id & rows_per_block_mask_) * row_width_;
    return data_blocks_[block_idx].get() + offset_in_block;
  }

  // Gathers columns `[col_offset .. col_offset + col_count)` for every `row_id`
  // in `row_ids` directly into `out` (resets `out` and sets cardinality).
  void GatherToChunk(std::span<const uint64_t> row_ids, size_t col_offset,
                     size_t col_count, DataChunk* out) const;

  // Gathers a contiguous range `[start_row_id .. start_row_id + count)` of
  // columns `[col_offset .. col_offset + col_count)` directly into `out`.
  void GatherRangeToChunk(uint64_t start_row_id, size_t count,
                          size_t col_offset, size_t col_count,
                          DataChunk* out) const;

  // Column-major vectorized gather of columns
  // `[src_col_offset .. src_col_offset + col_count)` for each `row_id` in
  // `row_ids` into `FLAT` destination columns
  // `dst->data(dst_col_offset .. dst_col_offset + col_count)` starting at
  // logical row `dst_row_offset`.
  //
  // Any entry equal to `kNullRowId` writes NULL into every gathered column at
  // that output row. Does NOT reset `dst` or modify `dst->size()`, allowing
  // callers to compose build/probe columns or append partial ranges safely.
  // Passing a reusable `ptr_scratch` avoids allocating the resolved row-pointer
  // table for oversized batches (`row_ids.size() > kStandardVectorSize`).
  void GatherColumns(std::span<const uint64_t> row_ids, size_t src_col_offset,
                     size_t col_count, DataChunk* dst, size_t dst_row_offset,
                     size_t dst_col_offset,
                     std::vector<const uint8_t*>* ptr_scratch = nullptr) const;

  // Column-major vectorized gather directly from pre-resolved compact row
  // pointers (`nullptr` entries emit SQL NULLs across every gathered column).
  // Reused by `GatherColumns`, multi-collection `SortSource` (`chunked_tuples`),
  // and 16-partition `HashJoinState` (`in_mem_partitions`).
  static void GatherColumnsFromRowPtrs(const RowLayout& layout,
                                       std::span<const uint8_t* const> row_ptrs,
                                       size_t src_col_offset, size_t col_count,
                                       DataChunk* dst, size_t dst_row_offset,
                                       size_t dst_col_offset);

  // Transfers accounting for currently resident bytes from the previous
  // `OperatorMemoryPool*` to `new_tracker` without copying or reallocating
  // blocks (enabling zero-copy ownership handoff across worker/partition
  // collections).
  void RebindTracker(OperatorMemoryPool* new_tracker) noexcept;

  // Releases all data/heap blocks and returns exact tracked bytes to `tracker_`.
  void Reset() noexcept;

  [[nodiscard]] uint64_t RowCount() const noexcept { return row_count_; }
  [[nodiscard]] bool Empty() const noexcept { return row_count_ == 0; }
  [[nodiscard]] uint64_t ResidentBytes() const noexcept {
    return tracked_bytes_;
  }
  [[nodiscard]] size_t block_bytes() const noexcept { return block_bytes_; }
  [[nodiscard]] size_t heap_block_bytes() const noexcept {
    return heap_block_bytes_;
  }
  [[nodiscard]] size_t rows_per_block() const noexcept {
    return rows_per_block_;
  }

  // Returns the exact byte size of the next `DataBlock` if appending one more
  // row will allocate a fresh block, or `0` when the next row fits in the
  // current active block.
  [[nodiscard]] uint64_t NextDataBlockGrowthBytes() const noexcept {
    return ((row_count_ & rows_per_block_mask_) == 0u &&
            (row_count_ >> rows_per_block_shift_) >= data_blocks_.size())
               ? static_cast<uint64_t>(block_bytes_)
               : 0u;
  }
  [[nodiscard]] const RowLayout& layout() const noexcept { return layout_; }

 private:
  struct HeapBlock {
    std::unique_ptr<char[]> data;
    size_t capacity = 0;
    size_t used = 0;
  };

  [[nodiscard]] Status AllocateRowSlotImpl(bool enforce_cap,
                                           uint8_t** out_slot);
  [[nodiscard]] Status CopyVarLenToArenaImpl(bool enforce_cap,
                                             std::string_view sv,
                                             const char** out_ptr);
  [[nodiscard]] Status WriteVectorCellImpl(bool enforce_cap, uint8_t* row_ptr,
                                           size_t col, const Vector& vec,
                                           size_t row_idx);
  [[nodiscard]] Status AppendChunkImpl(bool enforce_cap,
                                       const DataChunk& chunk);
  [[nodiscard]] Status TryTrackAdditionalBytes(uint64_t bytes) noexcept;
  void TrackAdditionalBytes(uint64_t bytes) noexcept;

  RowLayout layout_;
  OperatorMemoryPool* tracker_ = nullptr;
  size_t block_bytes_ = kDataBlockBytes;
  size_t heap_block_bytes_ = kHeapBlockBytes;
  size_t rows_per_block_ = 1;
  uint32_t rows_per_block_shift_ = 0;
  uint64_t rows_per_block_mask_ = 0;
  size_t row_width_ = 8;
  uint64_t row_count_ = 0;
  std::vector<std::unique_ptr<uint8_t[]>> data_blocks_;
  std::vector<HeapBlock> heap_blocks_;
  std::vector<std::unique_ptr<char[]>> large_heap_blocks_;
  uint64_t tracked_bytes_ = 0;
};

}  // namespace rocksql
