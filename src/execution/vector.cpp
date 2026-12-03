// =============================================================================
// execution/vector.cpp — Columnar Vector, StringHeap & Slice Implementation
// =============================================================================

#include "execution/vector.hpp"

#include <algorithm>
#include <cstring>

namespace rocksql {
namespace {

VectorBuffer::PayloadStorage MakeStorage(LogicalType type, size_t capacity) {
  switch (type.id) {
    case TypeId::BOOLEAN:
      return std::vector<uint8_t>(capacity, 0);
    case TypeId::INT4:
    case TypeId::DATE:
      return std::vector<int32_t>(capacity, 0);
    case TypeId::INT8:
    case TypeId::TIMESTAMP:
    case TypeId::TIMESTAMPTZ:
      return std::vector<int64_t>(capacity, 0);
    case TypeId::FLOAT8:
      return std::vector<double>(capacity, 0.0);
    case TypeId::TEXT:
    case TypeId::BYTEA:
    case TypeId::JSONB:
      return std::vector<std::string_view>(capacity);
    case TypeId::NUMERIC:
      return std::vector<Int128>(capacity, 0);
    case TypeId::INTERVAL:
      return std::vector<PgInterval>(capacity);
    case TypeId::UUID:
      return std::vector<PgUuid>(capacity);
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return std::monostate{};
  }
  return std::monostate{};
}

}  // namespace

// -----------------------------------------------------------------------------
// StringHeap
// -----------------------------------------------------------------------------

std::string_view StringHeap::AddString(std::string_view sv) {
  if (sv.empty()) {
    return std::string_view("", 0);
  }

  // Large strings get a dedicated block in `large_blocks_` so they never force
  // premature discard of partially filled standard 4KB arena blocks.
  if (sv.size() > kDefaultBlockSize) {
    auto buf = std::make_unique<char[]>(sv.size());
    std::memcpy(buf.get(), sv.data(), sv.size());
    const char* ptr = buf.get();
    large_blocks_.push_back(std::move(buf));
    return std::string_view(ptr, sv.size());
  }

  if (blocks_.empty() ||
      blocks_.back().used + sv.size() > blocks_.back().capacity) {
    Block blk;
    blk.capacity = kDefaultBlockSize;
    blk.data = std::make_unique<char[]>(blk.capacity);
    blk.used = 0;
    blocks_.push_back(std::move(blk));
  }

  Block& tail = blocks_.back();
  char* dst = tail.data.get() + tail.used;
  std::memcpy(dst, sv.data(), sv.size());
  tail.used += sv.size();
  return std::string_view(dst, sv.size());
}

void StringHeap::Reset() noexcept {
  large_blocks_.clear();
  if (!blocks_.empty()) {
    // Retain the first standard arena block to avoid churn across batches.
    blocks_.resize(1);
    blocks_[0].used = 0;
  }
}

// -----------------------------------------------------------------------------
// VectorBuffer
// -----------------------------------------------------------------------------

VectorBuffer::VectorBuffer(LogicalType col_type, size_t cap)
    : type(col_type),
      capacity(cap),
      validity(cap),
      data(MakeStorage(col_type, cap)) {}

void VectorBuffer::Reset(size_t new_capacity) {
  if (new_capacity > capacity) {
    capacity = new_capacity;
    data = MakeStorage(type, capacity);
  } else if (type.IsVarLenBytes()) {
    // Clear stale `std::string_view` slots for TEXT/BYTEA/JSONB before
    // `string_heap.Reset()` frees `large_blocks_` / overflow blocks; otherwise
    // `DetachForWrite()` could dereference freed slices at unused valid slots.
    auto& strings = std::get<std::vector<std::string_view>>(data);
    std::fill(strings.begin(), strings.end(), std::string_view{});
  }
  validity.Reset(capacity);
  string_heap.Reset();
}

void VectorBuffer::EnsureCapacity(size_t required_capacity) {
  if (required_capacity <= capacity) {
    return;
  }

  std::visit(
      [required_capacity](auto& vec) {
        using StorageT = std::decay_t<decltype(vec)>;
        if constexpr (!std::is_same_v<StorageT, std::monostate>) {
          vec.resize(required_capacity);
        }
      },
      data);

  validity.Resize(required_capacity);
  capacity = required_capacity;
}

// -----------------------------------------------------------------------------
// Vector
// -----------------------------------------------------------------------------

Vector::Vector(LogicalType type, size_t capacity)
    : type_(type),
      vector_type_(VectorType::FLAT),
      buffer_(std::make_shared<VectorBuffer>(type, capacity)) {}

Vector::Vector(const Value& constant_value)
    : type_(constant_value.Type()),
      vector_type_(VectorType::CONSTANT),
      buffer_(std::make_shared<VectorBuffer>(constant_value.Type(), 1)) {
  SetConstant(constant_value);
}

void Vector::Reset() {
  const size_t target_cap = buffer_ ? buffer_->capacity : kStandardVectorSize;
  Reset(target_cap);
}

void Vector::Reset(size_t new_capacity) {
  // Detach via copy-on-write whenever another Vector (e.g. a DICTIONARY slice)
  // still holds a reference to `buffer_`.
  if (!buffer_ || buffer_.use_count() > 1 || buffer_->type != type_) {
    buffer_ = std::make_shared<VectorBuffer>(type_, new_capacity);
  } else {
    buffer_->Reset(new_capacity);
  }

  vector_type_ = VectorType::FLAT;
  sel_.clear();
}

void Vector::Slice(const SelectionVector& sel, size_t count) {
  // A CONSTANT vector already broadcasts row 0 to every logical position, so
  // slicing keeps it CONSTANT with zero overhead.
  if (vector_type_ == VectorType::CONSTANT) {
    return;
  }

  if (vector_type_ == VectorType::FLAT) {
    sel_.indices.resize(count);
    for (size_t i = 0; i < count; ++i) {
      sel_.indices[i] = sel.get_index(i);
    }
    vector_type_ = VectorType::DICTIONARY;
    return;
  }

  // Chained DICTIONARY slice: compose old selection with new selection so the
  // vector keeps O(1) direct indexing into the underlying flat `VectorBuffer`.
  std::vector<uint32_t> composed(count);
  for (size_t i = 0; i < count; ++i) {
    composed[i] = sel_.get_index(sel.get_index(i));
  }
  sel_.indices = std::move(composed);
}

void Vector::Reference(const Vector& other) {
  type_ = other.type_;
  vector_type_ = other.vector_type_;
  buffer_ = other.buffer_;
  sel_ = other.sel_;
}

void Vector::ReferenceAndSlice(const Vector& other, const SelectionVector& sel,
                               size_t count) {
  Reference(other);
  Slice(sel, count);
}

void Vector::SetConstant(const Value& val) {
  type_ = val.Type();
  if (!buffer_ || buffer_.use_count() > 1 || buffer_->type != type_ ||
      buffer_->capacity != 1) {
    // Always enforce a 1-element backing buffer so stale `string_view`s at
    // indices >= 1 can never exist if the vector is later CoW-cloned.
    buffer_ = std::make_shared<VectorBuffer>(type_, 1);
  } else {
    buffer_->Reset(1);
  }

  vector_type_ = VectorType::CONSTANT;
  sel_.clear();
  SetValue(0, val);
}

void Vector::Flatten(size_t count) {
  if (vector_type_ == VectorType::FLAT) {
    return;
  }

  const size_t target_cap = std::max<size_t>(count, 1);
  auto flat_buf = std::make_shared<VectorBuffer>(type_, target_cap);

  for (size_t i = 0; i < count; ++i) {
    if (IsNull(i)) {
      flat_buf->validity.SetInvalid(i);
      continue;
    }

    const size_t phys = PhysicalIndex(i);
    switch (type_.id) {
      case TypeId::BOOLEAN:
        std::get<std::vector<uint8_t>>(flat_buf->data)[i] =
            std::get<std::vector<uint8_t>>(buffer_->data)[phys];
        break;
      case TypeId::INT4:
      case TypeId::DATE:
        std::get<std::vector<int32_t>>(flat_buf->data)[i] =
            std::get<std::vector<int32_t>>(buffer_->data)[phys];
        break;
      case TypeId::INT8:
      case TypeId::TIMESTAMP:
      case TypeId::TIMESTAMPTZ:
        std::get<std::vector<int64_t>>(flat_buf->data)[i] =
            std::get<std::vector<int64_t>>(buffer_->data)[phys];
        break;
      case TypeId::FLOAT8:
        std::get<std::vector<double>>(flat_buf->data)[i] =
            std::get<std::vector<double>>(buffer_->data)[phys];
        break;
      case TypeId::NUMERIC:
        std::get<std::vector<Int128>>(flat_buf->data)[i] =
            std::get<std::vector<Int128>>(buffer_->data)[phys];
        break;
      case TypeId::INTERVAL:
        std::get<std::vector<PgInterval>>(flat_buf->data)[i] =
            std::get<std::vector<PgInterval>>(buffer_->data)[phys];
        break;
      case TypeId::UUID:
        std::get<std::vector<PgUuid>>(flat_buf->data)[i] =
            std::get<std::vector<PgUuid>>(buffer_->data)[phys];
        break;
      case TypeId::TEXT:
      case TypeId::BYTEA:
      case TypeId::JSONB: {
        const std::string_view sv =
            std::get<std::vector<std::string_view>>(buffer_->data)[phys];
        std::get<std::vector<std::string_view>>(flat_buf->data)[i] =
            flat_buf->string_heap.AddString(sv);
        break;
      }
      case TypeId::ARRAY:
      case TypeId::STRUCT:
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        flat_buf->validity.SetInvalid(i);
        break;
    }
  }

  buffer_ = std::move(flat_buf);
  vector_type_ = VectorType::FLAT;
  sel_.clear();
}

bool Vector::IsNull(size_t idx) const noexcept {
  if (type_.id == TypeId::SQL_NULL || type_.id == TypeId::INVALID) {
    return true;
  }
  return !buffer_->validity.RowIsValid(PhysicalIndex(idx));
}

Value Vector::GetValue(size_t idx) const {
  if (IsNull(idx)) {
    return Value::Null(type_);
  }

  const size_t phys = PhysicalIndex(idx);
  switch (type_.id) {
    case TypeId::BOOLEAN:
      return Value::MakeBool(
          std::get<std::vector<uint8_t>>(buffer_->data)[phys] != 0);
    case TypeId::INT4:
      return Value::MakeInt4(
          std::get<std::vector<int32_t>>(buffer_->data)[phys]);
    case TypeId::INT8:
      return Value::MakeInt8(
          std::get<std::vector<int64_t>>(buffer_->data)[phys]);
    case TypeId::FLOAT8:
      return Value::MakeFloat8(
          std::get<std::vector<double>>(buffer_->data)[phys]);
    case TypeId::TEXT: {
      const std::string_view sv =
          std::get<std::vector<std::string_view>>(buffer_->data)[phys];
      return Value::MakeText(std::string(sv));
    }
    case TypeId::NUMERIC:
      return Value::MakeNumeric(
          std::get<std::vector<Int128>>(buffer_->data)[phys], type_.precision,
          type_.scale);
    case TypeId::DATE:
      return Value::MakeDate(
          std::get<std::vector<int32_t>>(buffer_->data)[phys]);
    case TypeId::TIMESTAMP:
      return Value::MakeTimestamp(
          std::get<std::vector<int64_t>>(buffer_->data)[phys]);
    case TypeId::TIMESTAMPTZ:
      return Value::MakeTimestampTz(
          std::get<std::vector<int64_t>>(buffer_->data)[phys]);
    case TypeId::INTERVAL:
      return Value::MakeInterval(
          std::get<std::vector<PgInterval>>(buffer_->data)[phys]);
    case TypeId::UUID:
      return Value::MakeUuid(
          std::get<std::vector<PgUuid>>(buffer_->data)[phys]);
    case TypeId::BYTEA: {
      const std::string_view sv =
          std::get<std::vector<std::string_view>>(buffer_->data)[phys];
      return Value::MakeBytea(std::string(sv));
    }
    case TypeId::JSONB: {
      const std::string_view sv =
          std::get<std::vector<std::string_view>>(buffer_->data)[phys];
      return Value::MakeJsonb(std::string(sv));
    }
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return Value::Null(type_);
  }
  return Value::Null(type_);
}

void Vector::SetValue(size_t idx, const Value& v) {
  assert(vector_type_ != VectorType::DICTIONARY &&
         "Cannot write directly into a DICTIONARY vector");
  DetachForWrite();

  const size_t phys = PhysicalIndex(idx);
  if (v.IsNull()) {
    buffer_->validity.SetInvalid(phys);
    return;
  }

  assert(v.Type().id == type_.id && "Vector::SetValue type mismatch");
  assert((type_.id != TypeId::NUMERIC || v.Type().scale == type_.scale) &&
         "Vector::SetValue NUMERIC scale mismatch");
  switch (type_.id) {
    case TypeId::BOOLEAN:
      SetBool(phys, v.GetBool());
      break;
    case TypeId::INT4:
      SetInt4(phys, v.GetInt4());
      break;
    case TypeId::INT8:
      SetInt8(phys, v.GetInt8());
      break;
    case TypeId::FLOAT8:
      SetFloat8(phys, v.GetFloat8());
      break;
    case TypeId::TEXT:
      SetText(phys, v.GetText());
      break;
    case TypeId::NUMERIC:
      SetNumeric(phys, v.GetNumeric());
      break;
    case TypeId::DATE:
      SetDate(phys, v.GetDate());
      break;
    case TypeId::TIMESTAMP:
      SetTimestamp(phys, v.GetTimestamp());
      break;
    case TypeId::TIMESTAMPTZ:
      SetTimestampTz(phys, v.GetTimestampTz());
      break;
    case TypeId::INTERVAL:
      SetInterval(phys, v.GetInterval());
      break;
    case TypeId::UUID:
      SetUuid(phys, v.GetUuid());
      break;
    case TypeId::BYTEA:
      SetBytea(phys, v.GetBytea());
      break;
    case TypeId::JSONB:
      SetJsonb(phys, v.GetJsonb());
      break;
    case TypeId::ARRAY:
    case TypeId::STRUCT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      buffer_->validity.SetInvalid(phys);
      break;
  }
}

bool Vector::GetBool(size_t idx) const noexcept {
  assert(type_.id == TypeId::BOOLEAN);
  return std::get<std::vector<uint8_t>>(
             buffer_->data)[PhysicalIndex(idx)] != 0;
}

int32_t Vector::GetInt4(size_t idx) const noexcept {
  assert(type_.id == TypeId::INT4);
  return std::get<std::vector<int32_t>>(buffer_->data)[PhysicalIndex(idx)];
}

int64_t Vector::GetInt8(size_t idx) const noexcept {
  assert(type_.id == TypeId::INT8);
  return std::get<std::vector<int64_t>>(buffer_->data)[PhysicalIndex(idx)];
}

double Vector::GetFloat8(size_t idx) const noexcept {
  assert(type_.id == TypeId::FLOAT8);
  return std::get<std::vector<double>>(buffer_->data)[PhysicalIndex(idx)];
}

std::string_view Vector::GetText(size_t idx) const noexcept {
  assert(type_.id == TypeId::TEXT);
  return std::get<std::vector<std::string_view>>(
      buffer_->data)[PhysicalIndex(idx)];
}

Int128 Vector::GetNumeric(size_t idx) const noexcept {
  assert(type_.id == TypeId::NUMERIC);
  return std::get<std::vector<Int128>>(buffer_->data)[PhysicalIndex(idx)];
}

int32_t Vector::GetDate(size_t idx) const noexcept {
  assert(type_.id == TypeId::DATE);
  return std::get<std::vector<int32_t>>(buffer_->data)[PhysicalIndex(idx)];
}

int64_t Vector::GetTimestamp(size_t idx) const noexcept {
  assert(type_.id == TypeId::TIMESTAMP);
  return std::get<std::vector<int64_t>>(buffer_->data)[PhysicalIndex(idx)];
}

int64_t Vector::GetTimestampTz(size_t idx) const noexcept {
  assert(type_.id == TypeId::TIMESTAMPTZ);
  return std::get<std::vector<int64_t>>(buffer_->data)[PhysicalIndex(idx)];
}

PgInterval Vector::GetInterval(size_t idx) const noexcept {
  assert(type_.id == TypeId::INTERVAL);
  return std::get<std::vector<PgInterval>>(buffer_->data)[PhysicalIndex(idx)];
}

PgUuid Vector::GetUuid(size_t idx) const noexcept {
  assert(type_.id == TypeId::UUID);
  return std::get<std::vector<PgUuid>>(buffer_->data)[PhysicalIndex(idx)];
}

std::string_view Vector::GetBytea(size_t idx) const noexcept {
  assert(type_.id == TypeId::BYTEA);
  return std::get<std::vector<std::string_view>>(
      buffer_->data)[PhysicalIndex(idx)];
}

std::string_view Vector::GetJsonb(size_t idx) const noexcept {
  assert(type_.id == TypeId::JSONB);
  return std::get<std::vector<std::string_view>>(
      buffer_->data)[PhysicalIndex(idx)];
}

void Vector::SetNull(size_t idx) {
  assert(vector_type_ != VectorType::DICTIONARY);
  DetachForWrite();
  buffer_->validity.SetInvalid(PhysicalIndex(idx));
}

void Vector::SetBool(size_t idx, bool val) {
  assert(vector_type_ != VectorType::DICTIONARY && type_.id == TypeId::BOOLEAN);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  buffer_->validity.SetValid(phys);
  std::get<std::vector<uint8_t>>(buffer_->data)[phys] = val ? 1 : 0;
}

void Vector::SetInt4(size_t idx, int32_t val) {
  assert(vector_type_ != VectorType::DICTIONARY && type_.id == TypeId::INT4);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  buffer_->validity.SetValid(phys);
  std::get<std::vector<int32_t>>(buffer_->data)[phys] = val;
}

void Vector::SetInt8(size_t idx, int64_t val) {
  assert(vector_type_ != VectorType::DICTIONARY && type_.id == TypeId::INT8);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  buffer_->validity.SetValid(phys);
  std::get<std::vector<int64_t>>(buffer_->data)[phys] = val;
}

void Vector::SetFloat8(size_t idx, double val) {
  assert(vector_type_ != VectorType::DICTIONARY && type_.id == TypeId::FLOAT8);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  buffer_->validity.SetValid(phys);
  std::get<std::vector<double>>(buffer_->data)[phys] = val;
}

void Vector::SetText(size_t idx, std::string_view val) {
  assert(vector_type_ != VectorType::DICTIONARY && type_.id == TypeId::TEXT);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  buffer_->validity.SetValid(phys);
  std::get<std::vector<std::string_view>>(buffer_->data)[phys] =
      buffer_->string_heap.AddString(val);
}

void Vector::SetNumeric(size_t idx, Int128 val) {
  assert(vector_type_ != VectorType::DICTIONARY && type_.id == TypeId::NUMERIC);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  buffer_->validity.SetValid(phys);
  std::get<std::vector<Int128>>(buffer_->data)[phys] = val;
}

void Vector::SetDate(size_t idx, int32_t val) {
  assert(vector_type_ != VectorType::DICTIONARY && type_.id == TypeId::DATE);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  buffer_->validity.SetValid(phys);
  std::get<std::vector<int32_t>>(buffer_->data)[phys] = val;
}

void Vector::SetTimestamp(size_t idx, int64_t val) {
  assert(vector_type_ != VectorType::DICTIONARY &&
         type_.id == TypeId::TIMESTAMP);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  buffer_->validity.SetValid(phys);
  std::get<std::vector<int64_t>>(buffer_->data)[phys] = val;
}

void Vector::SetTimestampTz(size_t idx, int64_t val) {
  assert(vector_type_ != VectorType::DICTIONARY &&
         type_.id == TypeId::TIMESTAMPTZ);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  buffer_->validity.SetValid(phys);
  std::get<std::vector<int64_t>>(buffer_->data)[phys] = val;
}

void Vector::SetInterval(size_t idx, PgInterval val) {
  assert(vector_type_ != VectorType::DICTIONARY &&
         type_.id == TypeId::INTERVAL);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  buffer_->validity.SetValid(phys);
  std::get<std::vector<PgInterval>>(buffer_->data)[phys] = val;
}

void Vector::SetUuid(size_t idx, PgUuid val) {
  assert(vector_type_ != VectorType::DICTIONARY && type_.id == TypeId::UUID);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  buffer_->validity.SetValid(phys);
  std::get<std::vector<PgUuid>>(buffer_->data)[phys] = val;
}

void Vector::SetBytea(size_t idx, std::string_view val) {
  assert(vector_type_ != VectorType::DICTIONARY && type_.id == TypeId::BYTEA);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  buffer_->validity.SetValid(phys);
  std::get<std::vector<std::string_view>>(buffer_->data)[phys] =
      buffer_->string_heap.AddString(val);
}

void Vector::SetJsonb(size_t idx, std::string_view val) {
  assert(vector_type_ != VectorType::DICTIONARY && type_.id == TypeId::JSONB);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  buffer_->validity.SetValid(phys);
  std::get<std::vector<std::string_view>>(buffer_->data)[phys] =
      buffer_->string_heap.AddString(val);
}

std::string_view Vector::AddString(std::string_view val) {
  DetachForWrite();
  return buffer_->string_heap.AddString(val);
}

void Vector::DetachForWrite() {
  if (buffer_.use_count() <= 1) {
    return;
  }

  // Copy-on-write clone when `buffer_` is shared by another `Vector` (e.g. a
  // `DICTIONARY` slice or shallow `Reference` copy) so mutations stay isolated.
  const size_t cap = buffer_->capacity;
  auto cloned = std::make_shared<VectorBuffer>(type_, cap);
  for (size_t i = 0; i < cap; ++i) {
    if (!buffer_->validity.RowIsValid(i)) {
      cloned->validity.SetInvalid(i);
      continue;
    }
    switch (type_.id) {
      case TypeId::BOOLEAN:
        std::get<std::vector<uint8_t>>(cloned->data)[i] =
            std::get<std::vector<uint8_t>>(buffer_->data)[i];
        break;
      case TypeId::INT4:
      case TypeId::DATE:
        std::get<std::vector<int32_t>>(cloned->data)[i] =
            std::get<std::vector<int32_t>>(buffer_->data)[i];
        break;
      case TypeId::INT8:
      case TypeId::TIMESTAMP:
      case TypeId::TIMESTAMPTZ:
        std::get<std::vector<int64_t>>(cloned->data)[i] =
            std::get<std::vector<int64_t>>(buffer_->data)[i];
        break;
      case TypeId::FLOAT8:
        std::get<std::vector<double>>(cloned->data)[i] =
            std::get<std::vector<double>>(buffer_->data)[i];
        break;
      case TypeId::NUMERIC:
        std::get<std::vector<Int128>>(cloned->data)[i] =
            std::get<std::vector<Int128>>(buffer_->data)[i];
        break;
      case TypeId::INTERVAL:
        std::get<std::vector<PgInterval>>(cloned->data)[i] =
            std::get<std::vector<PgInterval>>(buffer_->data)[i];
        break;
      case TypeId::UUID:
        std::get<std::vector<PgUuid>>(cloned->data)[i] =
            std::get<std::vector<PgUuid>>(buffer_->data)[i];
        break;
      case TypeId::TEXT:
      case TypeId::BYTEA:
      case TypeId::JSONB: {
        const std::string_view sv =
            std::get<std::vector<std::string_view>>(buffer_->data)[i];
        std::get<std::vector<std::string_view>>(cloned->data)[i] =
            cloned->string_heap.AddString(sv);
        break;
      }
      case TypeId::ARRAY:
      case TypeId::STRUCT:
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        cloned->validity.SetInvalid(i);
        break;
    }
  }
  buffer_ = std::move(cloned);
}

}  // namespace rocksql
