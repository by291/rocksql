// =============================================================================
// common/vector/vector.cpp — Columnar Vector, StringHeap & Slice Implementation
// =============================================================================

#include "common/vector/vector.hpp"

#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>

namespace rocksql {
namespace {

VectorBuffer::PayloadStorage MakeStorage(const LogicalType& type,
                                         size_t capacity) {
  return VisitType(
      type.id,
      [capacity]<TypeId T>(TypeTag<T>) -> VectorBuffer::PayloadStorage {
        using StorageT = typename TypeTraits<T>::VectorStorageType;
        if constexpr (std::is_void_v<StorageT>) {
          return std::monostate{};
        } else {
          return std::vector<StorageT>(capacity);
        }
      });
}

}  // namespace

// -----------------------------------------------------------------------------
// StringHeap
// -----------------------------------------------------------------------------

char* StringHeap::AllocateBytes(size_t len) {
  if (len == 0) {
    return nullptr;
  }

  // Oversized payloads (> kMaxBlockSize) get dedicated `large_blocks_` storage
  // so they never bloat retained standard blocks across `Reset()`.
  if (len > kMaxBlockSize) {
    auto buf = std::make_unique<char[]>(len);
    char* ptr = buf.get();
    large_blocks_.push_back(std::move(buf));
    return ptr;
  }

  // Scan forward from `active_block_idx_` across retained blocks for O(1)
  // amortized steady-state reuse without re-scanning exhausted blocks.
  while (active_block_idx_ < blocks_.size()) {
    Block& blk = blocks_[active_block_idx_];
    if (blk.capacity - blk.used >= len) {
      char* dst = blk.data.get() + blk.used;
      blk.used += len;
      return dst;
    }
    ++active_block_idx_;
  }

  // Grow geometrically from `initial_block_size_` (clamped to
  // `[kSmallBlockSize, kDefaultBlockSize]`) up to `kMaxBlockSize` (`64 KiB`).
  const size_t base_cap =
      blocks_.empty() ? initial_block_size_ : blocks_.back().capacity * 2u;
  const size_t next_cap = std::min(kMaxBlockSize, std::max(len, base_cap));

  Block blk;
  blk.capacity = next_cap;
  blk.data = std::make_unique<char[]>(blk.capacity);
  blk.used = len;
  char* dst = blk.data.get();
  blocks_.push_back(std::move(blk));
  active_block_idx_ = blocks_.size() - 1;
  return dst;
}

std::string_view StringHeap::AddString(std::string_view sv) {
  if (sv.empty()) {
    return std::string_view{""};
  }
  char* dst = AllocateBytes(sv.size());
  std::memcpy(dst, sv.data(), sv.size());
  return std::string_view(dst, sv.size());
}

void StringHeap::Reset() noexcept {
  large_blocks_.clear();

  // Retain a prefix of standard blocks up to `kMaxRetainedBlockBytes` (always
  // keeping `blocks_[0]` if non-empty) and rewind `used = 0` for zero-churn
  // reuse across steady-state batches.
  size_t retained_count = 0;
  size_t cumulative_bytes = 0;
  for (size_t i = 0; i < blocks_.size(); ++i) {
    const size_t cap = blocks_[i].capacity;
    if (i > 0 && cumulative_bytes + cap > kMaxRetainedBlockBytes) {
      break;
    }
    blocks_[i].used = 0;
    cumulative_bytes += cap;
    ++retained_count;
  }
  if (retained_count < blocks_.size()) {
    blocks_.resize(retained_count);
  }
  active_block_idx_ = 0;
}

// -----------------------------------------------------------------------------
// VectorBuffer
// -----------------------------------------------------------------------------

VectorBuffer::VectorBuffer(LogicalType col_type, size_t cap)
    : type(std::move(col_type)),
      capacity(cap),
      validity(cap),
      string_heap(cap <= 16u ? StringHeap::kSmallBlockSize
                             : StringHeap::kDefaultBlockSize),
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
    if (capacity > 16u) {
      string_heap.SetInitialBlockSize(StringHeap::kDefaultBlockSize);
    }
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
    const size_t retain_cap = (list_child_capacity > kStandardVectorSize * 4)
                                  ? 0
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
        auto fresh =
            std::make_shared<Vector>(fields[i].type, required_capacity);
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

Vector::Vector(const LogicalType& type, size_t capacity)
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
    out->all_valid = (buffer_->capacity > 0) && buffer_->validity.RowIsValid(0);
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

void Vector::ReferenceReinterpretingNumericPrecision(const Vector& other,
                                                     LogicalType target_type) {
#ifndef NDEBUG
  LogicalType src_norm = other.type_;
  if (src_norm.id == TypeId::NUMERIC && src_norm.precision == 0 &&
      src_norm.scale == 0) {
    src_norm = LogicalType::Numeric(LogicalType::kDefaultNumericPrecision,
                                    LogicalType::kDefaultNumericScale);
  }
  assert(other.type_.id == TypeId::NUMERIC &&
         "ReferenceReinterpretingNumericPrecision requires NUMERIC source");
  assert(target_type.id == TypeId::NUMERIC &&
         "ReferenceReinterpretingNumericPrecision requires NUMERIC target");
  assert(LogicalType::IsValidNumericSpec(src_norm.precision, src_norm.scale) &&
         "ReferenceReinterpretingNumericPrecision requires valid source spec");
  assert(LogicalType::IsValidNumericSpec(target_type.precision,
                                         target_type.scale) &&
         "ReferenceReinterpretingNumericPrecision requires valid target spec");
  assert(target_type.scale == src_norm.scale &&
         "ReferenceReinterpretingNumericPrecision requires equal scale");
  assert(target_type.precision >= src_norm.precision &&
         "ReferenceReinterpretingNumericPrecision requires widening precision");
#endif

  type_ = std::move(target_type);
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

Value Vector::GetValue(size_t idx) const {
  if (IsNull(idx)) {
    return Value::Null(type_);
  }

  const size_t phys = PhysicalIndex(idx);
  return VisitType(type_.id, [&]<TypeId T>(TypeTag<T>) -> Value {
    using Traits = TypeTraits<T>;
    if constexpr (Traits::kIsFixedWidth || Traits::kIsVarLenBytes) {
      using StorageT = typename Traits::VectorStorageType;
      return Traits::MakeValue(
          type_, std::get<std::vector<StorageT>>(buffer_->data)[phys]);
    } else if constexpr (T == TypeId::ARRAY) {
      const ListEntry le =
          std::get<std::vector<ListEntry>>(buffer_->data)[phys];
      std::vector<Value> elems;
      elems.reserve(le.length);
      for (uint32_t k = 0; k < le.length; ++k) {
        elems.push_back(buffer_->list_child->GetValue(le.offset + k));
      }
      return Value::MakeArray(type_, std::move(elems));
    } else if constexpr (T == TypeId::STRUCT) {
      const size_t nfields = buffer_->struct_children.size();
      std::vector<Value> fields;
      fields.reserve(nfields);
      for (size_t f = 0; f < nfields; ++f) {
        fields.push_back(buffer_->struct_children[f]->GetValue(phys));
      }
      return Value::MakeStruct(type_, std::move(fields));
    } else {
      return Value::Null(type_);
    }
  });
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

  VisitType(type_.id, [&]<TypeId T>(TypeTag<T>) {
    using Traits = TypeTraits<T>;
    if constexpr (Traits::kIsFixedWidth) {
      using StorageT = typename Traits::VectorStorageType;
      std::get<std::vector<StorageT>>(buffer_->data)[phys] =
          Traits::ReadFromValue(v);
      buffer_->validity.SetValid(phys);
    } else if constexpr (Traits::kIsVarLenBytes) {
      std::get<std::vector<std::string_view>>(buffer_->data)[phys] =
          buffer_->string_heap.AddString(Traits::ReadFromValue(v));
      buffer_->validity.SetValid(phys);
    } else if constexpr (T == TypeId::ARRAY) {
      SetArray(phys, v.GetArray());
    } else if constexpr (T == TypeId::STRUCT) {
      SetStruct(phys, v.GetStruct());
    } else {
      buffer_->validity.SetInvalid(phys);
    }
  });
}

bool Vector::GetBool(size_t idx) const noexcept {
  assert(type_.id == TypeId::BOOLEAN);
  return std::get<std::vector<uint8_t>>(buffer_->data)[PhysicalIndex(idx)] != 0;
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

std::string_view Vector::GetJsonpath(size_t idx) const noexcept {
  assert(type_.id == TypeId::JSONPATH);
  return std::get<std::vector<std::string_view>>(
      buffer_->data)[PhysicalIndex(idx)];
}

std::string_view Vector::GetVectorBytes(size_t idx) const noexcept {
  assert(type_.id == TypeId::VECTOR);
  return std::get<std::vector<std::string_view>>(
      buffer_->data)[PhysicalIndex(idx)];
}

std::string_view Vector::GetGeometryBytes(size_t idx) const noexcept {
  assert(type_.id == TypeId::GEOMETRY);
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

void Vector::SetJsonpath(size_t idx, std::string_view val) {
  assert(vector_type_ != VectorType::DICTIONARY &&
         type_.id == TypeId::JSONPATH);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  buffer_->validity.SetValid(phys);
  std::get<std::vector<std::string_view>>(buffer_->data)[phys] =
      buffer_->string_heap.AddString(val);
}

void Vector::SetVectorBytes(size_t idx, std::string_view val) {
  assert(vector_type_ != VectorType::DICTIONARY && type_.id == TypeId::VECTOR);
  DetachForWrite();
  const size_t phys = PhysicalIndex(idx);
  buffer_->validity.SetValid(phys);
  std::get<std::vector<std::string_view>>(buffer_->data)[phys] =
      buffer_->string_heap.AddString(val);
}

void Vector::SetGeometryBytes(size_t idx, std::string_view val) {
  assert(vector_type_ != VectorType::DICTIONARY &&
         type_.id == TypeId::GEOMETRY);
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

  // Check NULL first so untyped `SQL_NULL` source vectors cleanly NULL-fill
  // any typed destination vector without tripping the type equality assertion.
  if (src.IsNull(src_idx)) {
    SetNull(dst_idx);
    return;
  }

  assert(src.type().id == type_.id && "Vector::CopySlotFrom type mismatch");
  assert((type_.id != TypeId::NUMERIC || src.type().scale == type_.scale) &&
         "Vector::CopySlotFrom NUMERIC scale mismatch");

  DetachForWrite();
  const size_t dst_phys = PhysicalIndex(dst_idx);
  const size_t src_phys = src.PhysicalIndex(src_idx);

  // Fast path: direct typed copy for all 10 fixed-width scalar types after a
  // single `DetachForWrite()`, avoiding redundant per-type setter overhead.
  if (VisitFixedType(type_.id, [&]<TypeId T>(TypeTag<T>) {
        using StorageT = typename TypeTraits<T>::VectorStorageType;
        std::get<std::vector<StorageT>>(buffer_->data)[dst_phys] =
            std::get<std::vector<StorageT>>(src.buffer_->data)[src_phys];
        buffer_->validity.SetValid(dst_phys);
      })) {
    return;
  }

  if (type_.IsVarLenBytes()) {
    const std::string_view sv =
        std::get<std::vector<std::string_view>>(src.buffer_->data)[src_phys];
    std::get<std::vector<std::string_view>>(buffer_->data)[dst_phys] =
        buffer_->string_heap.AddString(sv);
    buffer_->validity.SetValid(dst_phys);
    return;
  }

  if (type_.id == TypeId::ARRAY) {
    const ListEntry le = src.GetListEntry(src_idx);
    const size_t offset = buffer_->list_child_size;
    buffer_->EnsureListChildCapacity(offset + le.length);
    const Vector& src_child = src.ListChild();
    for (uint32_t k = 0; k < le.length; ++k) {
      buffer_->list_child->CopySlotFrom(offset + k, src_child, le.offset + k);
    }
    buffer_->list_child_size = offset + le.length;
    std::get<std::vector<ListEntry>>(buffer_->data)[dst_phys] = ListEntry{
        static_cast<uint32_t>(offset),
        le.length,
    };
    buffer_->validity.SetValid(dst_phys);
    return;
  }

  if (type_.id == TypeId::STRUCT) {
    const size_t nfields = buffer_->struct_children.size();
    assert(nfields == src.StructChildren().size());
    for (size_t f = 0; f < nfields; ++f) {
      buffer_->struct_children[f]->CopySlotFrom(dst_phys, src.StructChild(f),
                                                src_phys);
    }
    buffer_->validity.SetValid(dst_phys);
    return;
  }

  buffer_->validity.SetInvalid(dst_phys);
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

  // Hoist type dispatch outside the slot loop so fixed-width clones compile to
  // tight contiguous loops without per-row variant checks.
  VisitType(type_.id, [&]<TypeId T>(TypeTag<T>) {
    using Traits = TypeTraits<T>;
    if constexpr (Traits::kIsFixedWidth) {
      using StorageT = typename Traits::VectorStorageType;
      const auto& src_vec = std::get<std::vector<StorageT>>(buffer_->data);
      auto& dst_vec = std::get<std::vector<StorageT>>(cloned->data);
      for (size_t i = 0; i < cap; ++i) {
        if (!buffer_->validity.RowIsValid(i)) {
          cloned->validity.SetInvalid(i);
        } else {
          dst_vec[i] = src_vec[i];
        }
      }
    } else if constexpr (Traits::kIsVarLenBytes) {
      const auto& src_vec =
          std::get<std::vector<std::string_view>>(buffer_->data);
      auto& dst_vec = std::get<std::vector<std::string_view>>(cloned->data);
      for (size_t i = 0; i < cap; ++i) {
        if (!buffer_->validity.RowIsValid(i)) {
          cloned->validity.SetInvalid(i);
        } else {
          dst_vec[i] = cloned->string_heap.AddString(src_vec[i]);
        }
      }
    } else if constexpr (T == TypeId::ARRAY) {
      const auto& src_entries = std::get<std::vector<ListEntry>>(buffer_->data);
      auto& dst_entries = std::get<std::vector<ListEntry>>(cloned->data);
      for (size_t i = 0; i < cap; ++i) {
        if (!buffer_->validity.RowIsValid(i)) {
          cloned->validity.SetInvalid(i);
          continue;
        }
        const ListEntry src_le = src_entries[i];
        const size_t new_off = cloned->list_child_size;
        cloned->EnsureListChildCapacity(new_off + src_le.length);
        for (uint32_t k = 0; k < src_le.length; ++k) {
          cloned->list_child->CopySlotFrom(new_off + k, *buffer_->list_child,
                                           src_le.offset + k);
        }
        cloned->list_child_size = new_off + src_le.length;
        dst_entries[i] = ListEntry{
            static_cast<uint32_t>(new_off),
            src_le.length,
        };
      }
    } else if constexpr (T == TypeId::STRUCT) {
      const size_t nfields = cloned->struct_children.size();
      for (size_t i = 0; i < cap; ++i) {
        if (!buffer_->validity.RowIsValid(i)) {
          cloned->validity.SetInvalid(i);
          continue;
        }
        for (size_t f = 0; f < nfields; ++f) {
          cloned->struct_children[f]->CopySlotFrom(
              i, *buffer_->struct_children[f], i);
        }
      }
    } else {
      for (size_t i = 0; i < cap; ++i) {
        cloned->validity.SetInvalid(i);
      }
    }
  });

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
