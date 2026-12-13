#pragma once

// =============================================================================
// runtime/vector/data_chunk.hpp — Horizontal Batch of Columnar Vectors
// =============================================================================
//
// `DataChunk` represents a horizontal slice of up to `capacity_` (typically
// `kStandardVectorSize = 1024`) rows stored in columnar `Vector`s.
//
// Zero-Column Chunks:
//   After column pruning (e.g., `SELECT 1 FROM items` or table-less
//   `SELECT 42`), `Initialize({})` creates a chunk with `column_count() == 0`.
//   `DataChunk` tracks `size_` and `capacity_` independently of `columns_` so
//   cardinality, `Slice()`, and constant expression evaluation work uniformly.
// =============================================================================

#include <cassert>
#include <cstddef>
#include <span>
#include <vector>

#include "common/types/type.hpp"
#include "runtime/vector/vector.hpp"

namespace rocksql {

class DataChunk {
 public:
  DataChunk() = default;

  // Initializes `columns_` with one `FLAT` `Vector` per type in `types`.
  // Supports `types.empty()` for zero-column pruned batches.
  void Initialize(std::span<const LogicalType> types,
                  size_t capacity = kStandardVectorSize);

  // Resets every column vector to `FLAT` (all-valid) and sets `size_ = 0`.
  void Reset();

  // Releases all column `Vector` handles and zeros `size_` / `capacity_` so a
  // caller holding a zero-copy `Reference()` drops `VectorBuffer` refcounts
  // back to 1 without triggering throwaway CoW allocations in `Vector::Reset()`.
  void Clear() noexcept;

  // Zero-copy shares every column `Vector` buffer from `other` and mirrors its
  // active row count and capacity.
  void Reference(const DataChunk& other);

  // Detaches every column sharing a `VectorBuffer` (or nested `ARRAY`/`STRUCT`
  // child buffer) so all columns hold unique ownership (`!HasSharedBuffer()`)
  // before crossing a thread boundary (e.g. parallel gather queues).
  void DetachSharedBuffers();

  // Sets the active logical row count (`n <= capacity_`).
  void SetCardinality(size_t n);

  [[nodiscard]] size_t size() const noexcept { return size_; }
  [[nodiscard]] size_t column_count() const noexcept { return columns_.size(); }
  [[nodiscard]] size_t capacity() const noexcept { return capacity_; }

  // Zero-copy slices every column vector via `sel` and updates `size_ = count`.
  void Slice(const SelectionVector& sel, size_t count);

  Vector& data(size_t col) {
    assert(col < columns_.size());
    return columns_[col];
  }

  const Vector& data(size_t col) const {
    assert(col < columns_.size());
    return columns_[col];
  }

  [[nodiscard]] std::span<const Vector> columns() const noexcept {
    return columns_;
  }

  [[nodiscard]] std::vector<LogicalType> types() const;

 private:
  std::vector<Vector> columns_;
  size_t size_ = 0;
  size_t capacity_ = 0;
};

}  // namespace rocksql
