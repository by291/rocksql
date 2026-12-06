// =============================================================================
// execution/vector.cpp — Columnar Vector, StringHeap & Slice Implementation
// =============================================================================

#include "execution/vector.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>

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
      return std::vector<ListEntry>(capacity);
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
    : type(std::move(col_type)),
      capacity(cap),
      validity(cap),
      data(MakeStorage(type, cap)) {
  if (type.id == TypeId::ARRAY) {
    list_child = std::make_shared<Vector>(type.ArrayElemType(), 0);
    list_child_size = 0;
    list_child_capacity = 0;
  } else if (type.id == TypeId::STRUCT) {
    const auto& fields = type.StructFields();
    struct_children.reserve(fields.size());
    for (const StructField& f : fields) {
      struct_children.push_back(std::make_shared<Vector>(f.type, cap));
    }
  }
}

VectorBuffer::~VectorBuffer() = default;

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
  } else if (type.id == TypeId::ARRAY) {
    auto& entries = std::get<std::vector<ListEntry>>(data);
    std::fill(entries.begin(), entries.end(), ListEntry{});
  }
  validity.Reset(capacity);
  string_heap.Reset();

  if (type.id == TypeId::ARRAY) {
    list_child_size = 0;
    const size_t retain_cap =
        (list_child_capacity > kStandardVectorSize * 4) ? 0
                                                        : list_child_capacity;
    if (!list_child || list_child.use_count() > 1 ||
        list_child->HasSharedBuffer() || retain_cap == 0) {
      list_child = std::make_shared<Vector>(type.ArrayElemType(), retain_cap);
      list_child_capacity = retain_cap;
    } else {
      list_child->Reset(retain_cap);
    }
  } else if (type.id == TypeId::STRUCT) {
    const auto& fields = type.StructFields();
    if (struct_children.size() != fields.size()) {
      struct_children.clear();
      struct_children.reserve(fields.size());
      for (const StructField& f : fields) {
        struct_children.push_back(std::make_shared<Vector>(f.type, capacity));
      }
    } else {
      for (size_t i = 0; i < fields.size(); ++i) {
        if (!struct_children[i] || struct_children[i].use_count() > 1 ||
            struct_children[i]->HasSharedBuffer()) {
          struct_children[i] =
              std::make_shared<Vector>(fields[i].type, capacity);
        } else {
          struct_children[i]->Reset(capacity);
        }
      }
    }
  }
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

  if (type.id == TypeId::STRUCT) {
    const auto& fields = type.StructFields();
    for (size_t i = 0; i < struct_children.size(); ++i) {
      if (struct_children[i].use_count() > 1) {
        auto fresh = std::make_shared<Vector>(fields[i].type, required_capacity);
        const size_t copy_n = struct_children[i]->capacity();
        for (size_t r = 0; r < copy_n; ++r) {
          fresh->CopySlotFrom(r, *struct_children[i], r);
        }
        struct_children[i] = std::move(fresh);
      } else {
        struct_children[i]->EnsureCapacity(required_capacity);
      }
    }
  }
}

void VectorBuffer::EnsureListChildCapacity(size_t required_size) {
  if (required_size <= list_child_capacity) {
    return;
  }
  const size_t new_cap =
      std::max(required_size, std::max<size_t>(16, list_child_capacity * 2));
  if (!list_child) {
    list_child = std::make_shared<Vector>(type.ArrayElemType(), new_cap);
  } else if (list_child.use_count() > 1) {
    auto fresh = std::make_shared<Vector>(type.ArrayElemType(), new_cap);
    for (size_t k = 0; k < list_child_size; ++k) {
      fresh->CopySlotFrom(k, *list_child, k);
    }
    list_child = std::move(fresh);
  } else {
    list_child->EnsureCapacity(new_cap);
  }
  list_child_capacity = new_cap;
}

// -----------------------------------------------------------------------------
// Vector
// -----------------------------------------------------------------------------

namespace {

// Process-wide immutable zero-allocation selection tables for normal
// `<= kStandardVectorSize` (1024) batches in `Vector::ToUnifiedFormat()`.
const std::array<uint32_t, kStandardVectorSize>& IdentitySelTable() noexcept {
  static const auto kTable = []() {
    std::array<uint32_t, kStandardVectorSize> arr{};
    for (size_t i = 0; i < kStandardVectorSize; ++i) {
      arr[i] = static_cast<uint32_t>(i);
    }
    return arr;
  }();
  return kTable;
}

const std::array<uint32_t, kStandardVectorSize>& ZeroSelTable() noexcept {
  static const std::array<uint32_t, kStandardVectorSize> kTable{};
  return kTable;
}

}  // namespace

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

void Vector::ToUnifiedFormat(size_t count, UnifiedVectorFormat* out) const {
  assert(out != nullptr);

  // Detached (`ReleaseSharedRef()` or moved-from) vectors have no backing
  // buffer: surface an invalid all-NULL view safely without dereferencing.
  if (buffer_ == nullptr) {
    out->type = LogicalType{TypeId::INVALID};
    out->vector_type = VectorType::FLAT;
    out->data = nullptr;
    out->validity = nullptr;
    out->all_valid = false;
    if (count <= kStandardVectorSize) {
      out->sel = IdentitySelTable().data();
    } else {
      out->owned_sel.resize(count);
      std::iota(out->owned_sel.begin(), out->owned_sel.end(), uint32_t{0});
      out->sel = out->owned_sel.data();
    }
    return;
  }

  out->type = type_;
  out->vector_type = vector_type_;
  out->validity = &buffer_->validity;

  // Unpack raw typed payload pointer ONCE via `std::visit` so tight caller
  // loops never invoke `std::get_if` per row.
  out->data = std::visit(
      [](const auto& vec) -> const void* {
        using StorageT = std::decay_t<decltype(vec)>;
        if constexpr (std::is_same_v<StorageT, std::monostate>) {
          return nullptr;
        } else {
          return static_cast<const void*>(vec.data());
        }
      },
      buffer_->data);

  if (type_.id == TypeId::SQL_NULL || type_.id == TypeId::INVALID) {
    out->all_valid = false;
  } else if (vector_type_ == VectorType::CONSTANT) {
    out->all_valid =
        (buffer_->capacity > 0) && buffer_->validity.RowIsValid(0);
  } else {
    out->all_valid = buffer_->validity.AllValid();
  }

  switch (vector_type_) {
    case VectorType::CONSTANT:
      if (count <= kStandardVectorSize) {
        out->sel = ZeroSelTable().data();
      } else {
        out->owned_sel.assign(count, uint32_t{0});
        out->sel = out->owned_sel.data();
      }
      return;

    case VectorType::FLAT:
      assert(count == 0 || buffer_->capacity >= count);
      if (count <= kStandardVectorSize) {
        out->sel = IdentitySelTable().data();
      } else {
        // Always overwrite `owned_sel` via `std::iota` in case `*out` was
        // previously bound to a `CONSTANT` vector over `> kStandardVectorSize`.
        out->owned_sel.resize(count);
        std::iota(out->owned_sel.begin(), out->owned_sel.end(), uint32_t{0});
        out->sel = out->owned_sel.data();
      }
      return;

    case VectorType::DICTIONARY:
      if (!sel_.indices.empty()) {
        assert(sel_.indices.size() >= count);
        out->sel = sel_.indices.data();
      } else {
        // An empty `DICTIONARY` selection is only valid for a 0-row slice.
        assert(count == 0);
        out->sel = IdentitySelTable().data();
      }
      return;
  }
}

void Vector::Reset() {
  const size_t target_cap = buffer_ ? buffer_->capacity : kStandardVectorSize;
  Reset(target_cap);
}

void Vector::Reset(size_t new_capacity) {
  // Detach via copy-on-write whenever another Vector (e.g. a DICTIONARY slice
  // or projected struct field) still holds a reference to `buffer_` or any
  // nested child buffer.
  if (!buffer_ || HasSharedBuffer() || buffer_->type != type_) {
    buffer_ = std::make_shared<VectorBuffer>(type_, new_capacity);
  } else {
    buffer_->Reset(new_capacity);
  }

  vector_type_ = VectorType::FLAT;
  sel_.clear();
}

void Vector::EnsureCapacity(size_t required_capacity) {
  assert(vector_type_ != VectorType::DICTIONARY);
  if (buffer_ == nullptr) {
    buffer_ = std::make_shared<VectorBuffer>(type_, required_capacity);
    return;
  }
  if (required_capacity <= buffer_->capacity) {
    return;
  }
  DetachForWrite();
  buffer_->EnsureCapacity(required_capacity);
}

bool Vector::HasSharedBuffer() const noexcept {
  if (!buffer_) {
    return false;
  }
  if (buffer_.use_count() > 1) {
    return true;
  }
  if (type_.id == TypeId::ARRAY && buffer_->list_child != nullptr) {
    if (buffer_->list_child.use_count() > 1 ||
        buffer_->list_child->HasSharedBuffer()) {
      return true;
    }
  } else if (type_.id == TypeId::STRUCT) {
    for (const auto& child : buffer_->struct_children) {
      if (child != nullptr &&
          (child.use_count() > 1 || child->HasSharedBuffer())) {
        return true;
      }
    }
  }
  return false;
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
  if (!buffer_ || HasSharedBuffer() || buffer_->type != type_ ||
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
  Vector flat(type_, target_cap);

  for (size_t i = 0; i < count; ++i) {
    flat.CopySlotFrom(i, *this, i);
  }

  buffer_ = std::move(flat.buffer_);
  vector_type_ = VectorType::FLAT;
  sel_.clear();
}

bool Vector::IsNull(size_t idx) const noexcept {
  if (type_.id == TypeId::SQL_NULL || type_.id == TypeId::INVALID ||
      buffer_ == nullptr) {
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
    case TypeId::ARRAY: {
      const ListEntry le = std::get<std::vector<ListEntry>>(buffer_->data)[phys];
      std::vector<Value> elems;
      elems.reserve(le.length);
      for (uint32_t k = 0; k < le.length; ++k) {
        elems.push_back(buffer_->list_child->GetValue(le.offset + k));
      }
      return Value::MakeArray(type_, std::move(elems));
    }
    case TypeId::STRUCT: {
      const size_t nfields = buffer_->struct_children.size();
      std::vector<Value> fields;
      fields.reserve(nfields);
      for (size_t f = 0; f < nfields; ++f) {
        fields.push_back(buffer_->struct_children[f]->GetValue(phys));
      }
      return Value::MakeStruct(type_, std::move(fields));
    }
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
      SetArray(phys, v.GetArray());
      break;
    case TypeId::STRUCT:
      SetStruct(phys, v.GetStruct());
      break;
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

ListEntry Vector::GetListEntry(size_t idx) const noexcept {
  assert(type_.id == TypeId::ARRAY);
  return std::get<std::vector<ListEntry>>(buffer_->data)[PhysicalIndex(idx)];
}

const Vector& Vector::ListChild() const noexcept {
  assert(type_.id == TypeId::ARRAY && buffer_->list_child != nullptr);
  return *buffer_->list_child;
}

size_t Vector::ListChildSize() const noexcept {
  assert(type_.id == TypeId::ARRAY);
  return buffer_->list_child_size;
}

const std::vector<std::shared_ptr<Vector>>& Vector::StructChildren()
    const noexcept {
  assert(type_.id == TypeId::STRUCT);
  return buffer_->struct_children;
}

const Vector& Vector::StructChild(size_t field_idx) const noexcept {
  assert(type_.id == TypeId::STRUCT &&
         field_idx < buffer_->struct_children.size());
  return *buffer_->struct_children[field_idx];
}

void Vector::SetArray(size_t idx, const std::vector<Value>& elems) {
  assert(vector_type_ != VectorType::DICTIONARY && type_.id == TypeId::ARRAY);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  const size_t offset = buffer_->list_child_size;
  const size_t len = elems.size();
  buffer_->EnsureListChildCapacity(offset + len);
  for (size_t k = 0; k < len; ++k) {
    buffer_->list_child->SetValue(offset + k, elems[k]);
  }
  buffer_->list_child_size = offset + len;
  std::get<std::vector<ListEntry>>(buffer_->data)[phys] = ListEntry{
      static_cast<uint32_t>(offset),
      static_cast<uint32_t>(len),
  };
  buffer_->validity.SetValid(phys);
}

void Vector::SetStruct(size_t idx, const std::vector<Value>& fields) {
  assert(vector_type_ != VectorType::DICTIONARY && type_.id == TypeId::STRUCT);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  assert(fields.size() == buffer_->struct_children.size());
  for (size_t f = 0; f < fields.size(); ++f) {
    buffer_->struct_children[f]->SetValue(phys, fields[f]);
  }
  buffer_->validity.SetValid(phys);
}

void Vector::CopySlotFrom(size_t dst_idx, const Vector& src, size_t src_idx) {
  assert(vector_type_ != VectorType::DICTIONARY);
  if (src.IsNull(src_idx)) {
    SetNull(dst_idx);
    return;
  }

  DetachForWrite();
  const size_t dst_phys = PhysicalIndex(dst_idx);
  const size_t src_phys = src.PhysicalIndex(src_idx);

  switch (type_.id) {
    case TypeId::BOOLEAN:
      SetBool(dst_phys, src.GetBool(src_idx));
      break;
    case TypeId::INT4:
      SetInt4(dst_phys, src.GetInt4(src_idx));
      break;
    case TypeId::INT8:
      SetInt8(dst_phys, src.GetInt8(src_idx));
      break;
    case TypeId::FLOAT8:
      SetFloat8(dst_phys, src.GetFloat8(src_idx));
      break;
    case TypeId::TEXT:
      SetText(dst_phys, src.GetText(src_idx));
      break;
    case TypeId::NUMERIC:
      SetNumeric(dst_phys, src.GetNumeric(src_idx));
      break;
    case TypeId::DATE:
      SetDate(dst_phys, src.GetDate(src_idx));
      break;
    case TypeId::TIMESTAMP:
      SetTimestamp(dst_phys, src.GetTimestamp(src_idx));
      break;
    case TypeId::TIMESTAMPTZ:
      SetTimestampTz(dst_phys, src.GetTimestampTz(src_idx));
      break;
    case TypeId::INTERVAL:
      SetInterval(dst_phys, src.GetInterval(src_idx));
      break;
    case TypeId::UUID:
      SetUuid(dst_phys, src.GetUuid(src_idx));
      break;
    case TypeId::BYTEA:
      SetBytea(dst_phys, src.GetBytea(src_idx));
      break;
    case TypeId::JSONB:
      SetJsonb(dst_phys, src.GetJsonb(src_idx));
      break;
    case TypeId::ARRAY: {
      const ListEntry le = src.GetListEntry(src_idx);
      const size_t offset = buffer_->list_child_size;
      buffer_->EnsureListChildCapacity(offset + le.length);
      const Vector& src_child = src.ListChild();
      for (uint32_t k = 0; k < le.length; ++k) {
        buffer_->list_child->CopySlotFrom(offset + k, src_child,
                                          le.offset + k);
      }
      buffer_->list_child_size = offset + le.length;
      std::get<std::vector<ListEntry>>(buffer_->data)[dst_phys] = ListEntry{
          static_cast<uint32_t>(offset),
          le.length,
      };
      buffer_->validity.SetValid(dst_phys);
      break;
    }
    case TypeId::STRUCT: {
      const size_t nfields = buffer_->struct_children.size();
      assert(nfields == src.StructChildren().size());
      for (size_t f = 0; f < nfields; ++f) {
        buffer_->struct_children[f]->CopySlotFrom(dst_phys, src.StructChild(f),
                                                  src_phys);
      }
      buffer_->validity.SetValid(dst_phys);
      break;
    }
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      buffer_->validity.SetInvalid(dst_phys);
      break;
  }
}

void Vector::ProjectStructField(const Vector& struct_vec, size_t field_idx,
                                size_t count) {
  assert(struct_vec.type().id == TypeId::STRUCT);
  const Vector& child = struct_vec.StructChild(field_idx);

  if (struct_vec.vector_type() == VectorType::CONSTANT) {
    if (struct_vec.IsNull(0)) {
      SetConstant(Value::Null(child.type()));
    } else {
      SetConstant(child.GetValue(0));
    }
    return;
  }

  // Zero-copy path when `struct_vec` has no whole-struct NULLs: share `child`
  // directly and mirror `DICTIONARY` selection without mutating `child`.
  if (struct_vec.validity().AllValid()) {
    Reference(child);
    if (struct_vec.vector_type() == VectorType::DICTIONARY) {
      Slice(struct_vec.selection(), count);
    }
    return;
  }

  // When `struct_vec` contains whole-struct NULLs, materialize a detached FLAT
  // vector with merged validity (`struct_vec.IsNull(r) || child.IsNull(phys)`).
  type_ = child.type();
  Reset(std::max<size_t>(count, 1));
  for (size_t r = 0; r < count; ++r) {
    if (struct_vec.IsNull(r)) {
      SetNull(r);
    } else {
      CopySlotFrom(r, child, struct_vec.PhysicalIndex(r));
    }
  }
}

std::string_view Vector::AddString(std::string_view val) {
  DetachForWrite();
  return buffer_->string_heap.AddString(val);
}

void Vector::DetachForWrite() {
  if (!HasSharedBuffer()) {
    return;
  }

  // Deep copy-on-write clone whenever `buffer_` or any nested child buffer is
  // shared by another `Vector` (e.g., a `DICTIONARY` slice, shallow
  // `Reference`, or projected struct field) so mutations stay isolated.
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
      case TypeId::ARRAY: {
        const ListEntry src_le =
            std::get<std::vector<ListEntry>>(buffer_->data)[i];
        const size_t new_off = cloned->list_child_size;
        cloned->EnsureListChildCapacity(new_off + src_le.length);
        for (uint32_t k = 0; k < src_le.length; ++k) {
          cloned->list_child->CopySlotFrom(new_off + k, *buffer_->list_child,
                                           src_le.offset + k);
        }
        cloned->list_child_size = new_off + src_le.length;
        std::get<std::vector<ListEntry>>(cloned->data)[i] = ListEntry{
            static_cast<uint32_t>(new_off),
            src_le.length,
        };
        break;
      }
      case TypeId::STRUCT: {
        const size_t nfields = cloned->struct_children.size();
        for (size_t f = 0; f < nfields; ++f) {
          cloned->struct_children[f]->CopySlotFrom(
              i, *buffer_->struct_children[f], i);
        }
        break;
      }
      case TypeId::SQL_NULL:
      case TypeId::INVALID:
        cloned->validity.SetInvalid(i);
        break;
    }
  }
  buffer_ = std::move(cloned);
}

void Vector::DetachSharedBuffer(size_t nrows) {
  if (!HasSharedBuffer()) {
    return;
  }

  if (vector_type_ == VectorType::CONSTANT) {
    Vector detached(type_, 1);
    detached.CopySlotFrom(0, *this, 0);
    detached.vector_type_ = VectorType::CONSTANT;
    *this = std::move(detached);
    return;
  }

  if (vector_type_ == VectorType::DICTIONARY) {
    Flatten(nrows);
    return;
  }

  Vector detached(type_, std::max<size_t>(nrows, 1));
  for (size_t r = 0; r < nrows; ++r) {
    detached.CopySlotFrom(r, *this, r);
  }
  *this = std::move(detached);
}

}  // namespace rocksql
