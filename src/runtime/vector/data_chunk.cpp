// =============================================================================
// runtime/vector/data_chunk.cpp — DataChunk Batch Initialization & Slicing
// =============================================================================

#include "runtime/vector/data_chunk.hpp"

namespace rocksql {

void DataChunk::Initialize(std::span<const LogicalType> types,
                           size_t capacity) {
  columns_.clear();
  columns_.reserve(types.size());
  for (LogicalType t : types) {
    columns_.emplace_back(t, capacity);
  }
  capacity_ = capacity;
  size_ = 0;
}

void DataChunk::Reset() {
  for (Vector& col : columns_) {
    col.Reset(capacity_);
  }
  size_ = 0;
}

void DataChunk::Clear() noexcept {
  columns_.clear();
  size_ = 0;
  capacity_ = 0;
}

void DataChunk::Reference(const DataChunk& other) {
  columns_.clear();
  columns_.reserve(other.columns_.size());
  for (const Vector& col : other.columns_) {
    columns_.push_back(col);
  }
  size_ = other.size_;
  capacity_ = other.capacity_;
}

void DataChunk::DetachSharedBuffers() {
  for (Vector& col : columns_) {
    col.DetachSharedBuffer(size_);
  }
}

void DataChunk::SetCardinality(size_t n) {
  assert(n <= capacity_);
  size_ = n;
}

void DataChunk::Slice(const SelectionVector& sel, size_t count) {
  for (Vector& col : columns_) {
    col.Slice(sel, count);
  }
  size_ = count;
}

std::vector<LogicalType> DataChunk::types() const {
  std::vector<LogicalType> out;
  out.reserve(columns_.size());
  for (const Vector& col : columns_) {
    out.push_back(col.type());
  }
  return out;
}

}  // namespace rocksql
