#pragma once

// =============================================================================
// common/vector/vector.hpp — Columnar Vector, SelectionVector & StringHeap Arena
// =============================================================================
//
// Represents a single typed column batch across three physical layouts:
//
//   1. `FLAT`:
//      Contiguous typed array of `capacity` values (`uint8_t` for BOOLEAN,
//      `int32_t` for INT4/DATE, `int64_t` for INT8/TIMESTAMP, `double` for
//      FLOAT8, `Int128` for NUMERIC, `std::string_view` for TEXT) paired with
//      a `ValidityMask` and a `StringHeap` arena owning variable-length `TEXT`
//      bytes.
//
//   2. `CONSTANT`:
//      Single broadcast scalar stored at physical index `0`. Every logical row
//      index maps to physical index `0`, and slicing a `CONSTANT` vector leaves
//      it `CONSTANT`.
//
//   3. `DICTIONARY`:
//      Zero-copy indirection over a shared `VectorBuffer` indexed via a
//      `SelectionVector` (`logical_idx -> sel_.get_index(logical_idx)`).
//      Chaining multiple `Slice()` calls composes the selection indices into a
//      single level of indirection so lookup remains O(1).
//
// Lifetime & Copy-on-Write Safety:
//   Underlying storage (`VectorBuffer`) is held in `std::shared_ptr`. Copying a
//   `Vector` or slicing it into a `DICTIONARY` shares the buffer with zero data
//   copies. `Vector::Reset()` checks `buffer_.use_count() > 1` and allocates a
//   fresh buffer when shared so resetting or reusing a downstream/upstream
//   vector never invalidates live slices or `StringHeap` `std::string_view`s.
// =============================================================================

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string_view>
#include <variant>
#include <vector>

#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/type_traits.hpp"
#include "common/vector/validity_mask.hpp"

namespace rocksql {

// Maps logical row indices `[0 .. count - 1]` to physical indices inside a
// `Vector`. Kept as an aggregate so callers can write `SelectionVector{{1}}`.
// When `indices` is empty, acts as an identity mapping (`get_index(i) == i`).
struct SelectionVector {
  std::vector<uint32_t> indices;

  [[nodiscard]] uint32_t get_index(size_t i) const noexcept {
    if (indices.empty()) {
      return static_cast<uint32_t>(i);
    }
    assert(i < indices.size());
    return indices[i];
  }

  void resize(size_t n) { indices.resize(n); }
  void reserve(size_t n) { indices.reserve(n); }
  void clear() noexcept { indices.clear(); }
  [[nodiscard]] size_t size() const noexcept { return indices.size(); }
  [[nodiscard]] bool empty() const noexcept { return indices.empty(); }
};

// Contiguous chunked arena holding variable-length `TEXT` byte payloads so
// `std::string_view` entries inside a `Vector` remain valid (without pointer
// invalidation on growth) for the lifetime of the `VectorBuffer`.
// Binary-safe: preserves arbitrary bytes including embedded `\0`.
class StringHeap {
 public:
  static constexpr size_t kSmallBlockSize = 256;
  static constexpr size_t kDefaultBlockSize = 4096;
  static constexpr size_t kMaxBlockSize = 65536;
  static constexpr size_t kMaxRetainedBlockBytes = 256 * 1024;

  explicit StringHeap(size_t initial_block_size = kDefaultBlockSize) noexcept
      : initial_block_size_(std::clamp(initial_block_size, kSmallBlockSize,
                                       kDefaultBlockSize)) {}
  StringHeap(const StringHeap&) = delete;
  StringHeap& operator=(const StringHeap&) = delete;
  StringHeap(StringHeap&&) noexcept = default;
  StringHeap& operator=(StringHeap&&) noexcept = default;

  // Allocates `len` contiguous bytes inside the arena (`nullptr` if `len == 0`)
  // with pointer stability across subsequent allocations until `Reset()`.
  [[nodiscard]] char* AllocateBytes(size_t len);

  // Copies `sv` into arena-owned memory and returns a stable `string_view`.
  [[nodiscard]] std::string_view AddString(std::string_view sv);

  // Releases `large_blocks_` and trims overflow standard blocks beyond
  // `kMaxRetainedBlockBytes`, rewinding retained blocks for zero-churn reuse.
  void Reset() noexcept;

  // Updates the initial block size used when allocating the first arena block
  // (no-op once a block has already been allocated).
  void SetInitialBlockSize(size_t initial_block_size) noexcept {
    initial_block_size_ =
        std::clamp(initial_block_size, kSmallBlockSize, kDefaultBlockSize);
  }

  // Returns total capacity in bytes currently allocated across standard arena
  // blocks (excluding dedicated `large_blocks_` allocations).
  [[nodiscard]] size_t AllocatedBlockBytes() const noexcept {
    size_t total = 0;
    for (const Block& blk : blocks_) {
      total += blk.capacity;
    }
    return total;
  }

  // Returns the number of standard arena blocks currently allocated.
  [[nodiscard]] size_t BlockCount() const noexcept { return blocks_.size(); }

  // Returns the number of dedicated oversized blocks currently allocated.
  [[nodiscard]] size_t LargeBlockCount() const noexcept {
    return large_blocks_.size();
  }

 private:
  struct Block {
    std::unique_ptr<char[]> data;
    size_t capacity = 0;
    size_t used = 0;
  };

  size_t initial_block_size_ = kDefaultBlockSize;
  size_t active_block_idx_ = 0;
  std::vector<Block> blocks_;
  std::vector<std::unique_ptr<char[]>> large_blocks_;
};

// Physical representation tag for a `Vector`.
enum class VectorType { FLAT, CONSTANT, DICTIONARY };

// Zero-branch read-only view unifying `FLAT`, `CONSTANT`, and `DICTIONARY`
// `Vector` layouts for tight expression and operator loops.
//
// Invariants:
//   - `sel` always points to an array of at least `count` physical indices
//     (`kIdentitySel` for `FLAT`, `kZeroSel` for `CONSTANT`, `sel_.indices`
//     for non-empty `DICTIONARY`, or `owned_sel` when `count >
//     kStandardVectorSize`).
//   - `data` points directly to the flat typed payload array inside
//     `VectorBuffer::data` (eliminating per-row `std::get_if`), or `nullptr`
//     for `STRUCT` / `SQL_NULL` / `INVALID` / detached (`buffer_ == nullptr`)
//     vectors.
//   - `all_valid` is true iff the vector has a valid non-`SQL_NULL` type and
//     guarantees no NULL entries across its backing buffer (or row 0 for
//     `CONSTANT`), letting hot loops skip `ValidityMask` bit tests entirely.
//   - Lifetime: borrows `buffer_` and `sel_` from the source `Vector` and
//     remains valid until that `Vector` is mutated, reset, or destroyed.
struct UnifiedVectorFormat {
  const uint32_t* sel = nullptr;
  const void* data = nullptr;
  const ValidityMask* validity = nullptr;
  LogicalType type{TypeId::INVALID};
  VectorType vector_type = VectorType::FLAT;
  bool all_valid = true;

  // Owned selection buffer allocated ONLY when `count > kStandardVectorSize`
  // on a `FLAT` or `CONSTANT` vector. Normal `<= 1024`-row batches incur zero
  // heap allocations.
  std::vector<uint32_t> owned_sel;

  [[nodiscard]] uint32_t get_index(size_t i) const noexcept { return sel[i]; }

  [[nodiscard]] bool IsValid(size_t phys_idx) const noexcept {
    if (type.id == TypeId::SQL_NULL || type.id == TypeId::INVALID ||
        validity == nullptr) {
      return false;
    }
    return all_valid || validity->RowIsValid(phys_idx);
  }

  template <typename T>
  [[nodiscard]] const T* GetData() const noexcept {
    return static_cast<const T*>(data);
  }
};

// Offset + length descriptor into a parent `ARRAY` vector's flat `list_child`.
struct ListEntry {
  uint32_t offset = 0;
  uint32_t length = 0;
};

class Vector;

// Shared reference-counted backing storage for a `Vector`'s values, NULL
// bitmask, `TEXT` string arena, and nested columnar children (`ARRAY`/`STRUCT`).
//
// Invariants:
//   - For `TypeId::ARRAY`: `data` holds `std::vector<ListEntry>`, `list_child`
//     is ALWAYS `VectorType::FLAT` with `type == type.ArrayElemType()`, and
//     `list_child_size <= list_child_capacity <= list_child->capacity()`.
//   - For `TypeId::STRUCT`: `data` is `std::monostate`, `struct_children.size()
//     == type.StructFields().size()`, and every `struct_children[i]` is ALWAYS
//     `VectorType::FLAT` with `capacity() >= capacity`.
struct VectorBuffer {
  using PayloadStorage =
      std::variant<std::monostate, std::vector<uint8_t>, std::vector<int32_t>,
                   std::vector<int64_t>, std::vector<double>,
                   std::vector<std::string_view>, std::vector<Int128>,
                   std::vector<PgInterval>, std::vector<PgUuid>,
                   std::vector<ListEntry>>;

  VectorBuffer(LogicalType col_type, size_t cap);
  ~VectorBuffer();

  void Reset(size_t new_capacity);
  void EnsureCapacity(size_t required_capacity);
  void EnsureListChildCapacity(size_t required_size);

  LogicalType type{TypeId::INVALID};
  size_t capacity = 0;
  ValidityMask validity;
  StringHeap string_heap;
  PayloadStorage data;

  // Nested columnar storage for `ARRAY` (`list_child`) and `STRUCT`
  // (`struct_children`).
  std::shared_ptr<Vector> list_child;
  size_t list_child_size = 0;
  size_t list_child_capacity = 0;
  std::vector<std::shared_ptr<Vector>> struct_children;
};

// Typed columnar batch container holding up to `capacity` logical elements.
class Vector {
 public:
  // Constructs a `FLAT` vector of `type` with `capacity` pre-allocated slots.
  explicit Vector(const LogicalType& type,
                  size_t capacity = kStandardVectorSize);

  // Constructs a `CONSTANT` vector broadcasting `constant_value` to all rows.
  explicit Vector(const Value& constant_value);

  Vector(const Vector&) = default;
  Vector& operator=(const Vector&) = default;
  Vector(Vector&&) noexcept = default;
  Vector& operator=(Vector&&) noexcept = default;

  // --- Metadata & Layout Inspection ------------------------------------------

  [[nodiscard]] LogicalType type() const noexcept { return type_; }
  [[nodiscard]] VectorType vector_type() const noexcept { return vector_type_; }
  [[nodiscard]] size_t capacity() const noexcept {
    return buffer_ ? buffer_->capacity : 0;
  }
  [[nodiscard]] size_t StringHeapAllocatedBytes() const noexcept {
    return buffer_ ? buffer_->string_heap.AllocatedBlockBytes() : 0;
  }
  [[nodiscard]] const SelectionVector& selection() const noexcept {
    return sel_;
  }

  // Populates `*out` with a zero-branch unified read view over `count` logical
  // rows. Normal `<= kStandardVectorSize` batches incur zero heap allocations.
  void ToUnifiedFormat(size_t count, UnifiedVectorFormat* out) const;

  [[nodiscard]] ValidityMask& validity() {
    assert(vector_type_ != VectorType::DICTIONARY);
    DetachForWrite();
    return buffer_->validity;
  }
  [[nodiscard]] const ValidityMask& validity() const noexcept {
    return buffer_->validity;
  }

  // Maps logical row index `logical_idx` to its physical index inside
  // `buffer_`:
  //   - FLAT       -> `logical_idx`
  //   - CONSTANT   -> `0`
  //   - DICTIONARY -> `sel_.get_index(logical_idx)`
  [[nodiscard]] size_t PhysicalIndex(size_t logical_idx) const noexcept {
    switch (vector_type_) {
      case VectorType::FLAT:
        return logical_idx;
      case VectorType::CONSTANT:
        return 0;
      case VectorType::DICTIONARY:
        return sel_.get_index(logical_idx);
    }
    return logical_idx;
  }

  // --- Lifecycle, Slicing & Materialization ----------------------------------

  // Restores this vector to a clean all-valid `FLAT` vector of its current
  // buffer capacity, detaching from any shared `VectorBuffer` if needed.
  void Reset();

  // Restores this vector to a clean all-valid `FLAT` vector with at least
  // `new_capacity` slots, detaching from any shared `VectorBuffer` if needed.
  void Reset(size_t new_capacity);

  // Grows the underlying `FLAT` buffer (and any nested `STRUCT` child buffers)
  // to hold at least `required_capacity` slots, preserving existing elements.
  void EnsureCapacity(size_t required_capacity);

  // Returns true if this vector's buffer or any nested child buffer is shared.
  [[nodiscard]] bool HasSharedBuffer() const noexcept;

  // Ensures unique ownership (`!HasSharedBuffer()`) across `buffer_` and all
  // nested `StringHeap` / `list_child` (`ARRAY`) / `struct_children` (`STRUCT`)
  // buffers before handing this vector across a thread boundary:
  //   - No-op when `!HasSharedBuffer()`.
  //   - `CONSTANT`: clones into a fresh 1-slot `CONSTANT` buffer (preserving
  //     exact `type_` even for typed NULLs without expanding to `nrows`).
  //   - `DICTIONARY`: flattens `[0, nrows)` into a uniquely owned `FLAT` buffer.
  //   - `FLAT`: clones slots `[0, nrows)` into a fresh uniquely owned `FLAT`
  //     buffer of capacity `max(nrows, 1)`.
  void DetachSharedBuffer(size_t nrows);

  // Drops `buffer_` strictly when it is currently shared (`HasSharedBuffer()`),
  // leaving privately owned (`use_count == 1`) buffers resident for zero-alloc
  // in-place reuse across chunks. Prevents persistent `ExpressionState` and
  // operator scratch vectors from pinning upstream `DataChunk` buffers and
  // triggering per-chunk CoW reallocations on upstream `Reset()`.
  void ReleaseSharedRef() noexcept {
    if (buffer_ != nullptr && HasSharedBuffer()) {
      buffer_.reset();
      vector_type_ = VectorType::FLAT;
      sel_.clear();
    }
  }

  // Zero-copy slice in place:
  //   - `FLAT`       -> transitions to `DICTIONARY` holding `sel[0..count-1]`
  //   - `DICTIONARY` -> composes `new_sel[i] = old_sel[sel[i]]` (depth stays 1)
  //   - `CONSTANT`   -> remains `CONSTANT` (row 0 broadcasts to any selection)
  void Slice(const SelectionVector& sel, size_t count);

  // Shares `other`'s buffer, type, vector layout, and selection indices.
  void Reference(const Vector& other);

  // Zero-copy aliases `other`'s underlying `Int128` `VectorBuffer` and
  // selection vector while stamping a wider same-scale `NUMERIC` `LogicalType`
  // (`target_type` must be a valid normalized `NUMERIC(p, s)` with
  // `target_type.scale == src_norm.scale` and
  // `target_type.precision >= src_norm.precision`, where `NUMERIC(0, 0)` on
  // `other` normalizes to `NUMERIC(18, 6)`).
  // Safe across every `Vector` consumer: `Vector::buffer_` is private, only
  // `Vector::Reset()` and `Vector::SetConstant()` inspect `buffer_->type`
  // (both detach when `buffer_->type != type_`), and all readers (`GetValue`,
  // `ToUnifiedFormat`, `CopySlotFrom`, `DetachForWrite`, `Flatten`,
  // `RowLayout`, `TupleDataCollection`) consult `vec.type_`.
  void ReferenceReinterpretingNumericPrecision(const Vector& other,
                                               LogicalType target_type);

  // Shares `other`'s storage and applies `Slice(sel, count)` in one step.
  void ReferenceAndSlice(const Vector& other, const SelectionVector& sel,
                         size_t count);

  // Replaces contents with a single broadcast scalar value (`CONSTANT`).
  void SetConstant(const Value& val);

  // Materializes `CONSTANT` or `DICTIONARY` layouts into an owned `FLAT`
  // vector of `count` elements. No-op when already `FLAT`.
  void Flatten(size_t count);

  // --- Generic Scalar Accessors ----------------------------------------------

  [[nodiscard]] bool IsNull(size_t idx) const noexcept {
    if (type_.id == TypeId::SQL_NULL || type_.id == TypeId::INVALID ||
        buffer_ == nullptr) {
      return true;
    }
    return !buffer_->validity.RowIsValid(PhysicalIndex(idx));
  }
  [[nodiscard]] Value GetValue(size_t idx) const;
  void SetValue(size_t idx, const Value& v);

  // --- Typed Fast-Path Getters & Setters -------------------------------------

  // Direct pointer to the underlying flat/constant storage array.
  // Physical element types: `uint8_t` (BOOLEAN), `int32_t` (INT4/DATE),
  // `int64_t` (INT8/TIMESTAMP), `double` (FLOAT8), `Int128` (NUMERIC),
  // `std::string_view` (TEXT).
  template <typename T>
  [[nodiscard]] T* GetData() {
    assert(vector_type_ != VectorType::DICTIONARY);
    DetachForWrite();
    auto* vec = std::get_if<std::vector<T>>(&buffer_->data);
    assert(vec != nullptr && "Vector::GetData<T> type mismatch");
    return vec->data();
  }

  template <typename T>
  [[nodiscard]] const T* GetData() const {
    auto* vec = std::get_if<std::vector<T>>(&buffer_->data);
    assert(vec != nullptr && "Vector::GetData<T> type mismatch");
    return vec->data();
  }

  // Uniform logical-index readers (work across FLAT, CONSTANT, DICTIONARY).
  [[nodiscard]] bool GetBool(size_t idx) const noexcept;
  [[nodiscard]] int32_t GetInt4(size_t idx) const noexcept;
  [[nodiscard]] int64_t GetInt8(size_t idx) const noexcept;
  [[nodiscard]] double GetFloat8(size_t idx) const noexcept;
  [[nodiscard]] std::string_view GetText(size_t idx) const noexcept;
  [[nodiscard]] Int128 GetNumeric(size_t idx) const noexcept;
  [[nodiscard]] int32_t GetDate(size_t idx) const noexcept;
  [[nodiscard]] int64_t GetTimestamp(size_t idx) const noexcept;
  [[nodiscard]] int64_t GetTimestampTz(size_t idx) const noexcept;
  [[nodiscard]] PgInterval GetInterval(size_t idx) const noexcept;
  [[nodiscard]] PgUuid GetUuid(size_t idx) const noexcept;
  [[nodiscard]] std::string_view GetBytea(size_t idx) const noexcept;
  [[nodiscard]] std::string_view GetJsonb(size_t idx) const noexcept;
  [[nodiscard]] std::string_view GetJsonpath(size_t idx) const noexcept;
  [[nodiscard]] std::string_view GetVectorBytes(size_t idx) const noexcept;
  [[nodiscard]] std::string_view GetGeometryBytes(size_t idx) const noexcept;

  // Fast-path writers for FLAT (at `idx`) or CONSTANT (at `idx == 0`).
  void SetNull(size_t idx);
  void SetBool(size_t idx, bool val);
  void SetInt4(size_t idx, int32_t val);
  void SetInt8(size_t idx, int64_t val);
  void SetFloat8(size_t idx, double val);
  void SetText(size_t idx, std::string_view val);
  void SetNumeric(size_t idx, Int128 val);
  void SetDate(size_t idx, int32_t val);
  void SetTimestamp(size_t idx, int64_t val);
  void SetTimestampTz(size_t idx, int64_t val);
  void SetInterval(size_t idx, PgInterval val);
  void SetUuid(size_t idx, PgUuid val);
  void SetBytea(size_t idx, std::string_view val);
  void SetJsonb(size_t idx, std::string_view val);
  void SetJsonpath(size_t idx, std::string_view val);
  void SetVectorBytes(size_t idx, std::string_view val);
  void SetGeometryBytes(size_t idx, std::string_view val);

  // Copies a single logical slot `src[src_idx]` into `this[dst_idx]` without
  // boxing through `Value` (works for all scalar and nested composite types).
  void CopySlotFrom(size_t dst_idx, const Vector& src, size_t src_idx);

  // Projects `field_idx` from a `STRUCT` vector `struct_vec` across `count`
  // logical rows, preserving `CONSTANT`/`DICTIONARY` layout when no whole-
  // struct NULLs exist and never mutating `struct_vec`'s child vector in place.
  void ProjectStructField(const Vector& struct_vec, size_t field_idx,
                          size_t count);

  // Nested composite accessors (`ARRAY` and `STRUCT`).
  [[nodiscard]] ListEntry GetListEntry(size_t idx) const noexcept;
  [[nodiscard]] const Vector& ListChild() const noexcept;
  [[nodiscard]] size_t ListChildSize() const noexcept;
  [[nodiscard]] const std::vector<std::shared_ptr<Vector>>& StructChildren()
      const noexcept;
  [[nodiscard]] const Vector& StructChild(size_t field_idx) const noexcept;

  void SetArray(size_t idx, const std::vector<Value>& elems);
  void SetStruct(size_t idx, const std::vector<Value>& fields);

  // Copies `val` into the underlying `StringHeap` for manual `GetData` writes.
  [[nodiscard]] std::string_view AddString(std::string_view val);

  // Returns mutable access to the underlying `StringHeap` arena for bulk
  // contiguous allocations. Precondition: caller has already detached this
  // vector for writing (e.g., via `GetData<T>()` / `DetachForWrite()`).
  [[nodiscard]] StringHeap& GetStringHeapMutable() {
    assert(buffer_ != nullptr);
    assert(!HasSharedBuffer());
    return buffer_->string_heap;
  }

 private:
  void DetachForWrite();

  LogicalType type_{TypeId::INVALID};
  VectorType vector_type_ = VectorType::FLAT;
  std::shared_ptr<VectorBuffer> buffer_;
  SelectionVector sel_;
};

}  // namespace rocksql
