// =============================================================================
// common/vector/tuple_data_collection.cpp — Block-Managed Compact Tuple Store
// =============================================================================
//
// Implements `TupleDataCollection`: memory-tracked fixed-block and string-
// arena allocation, vectorized chunk/row appending, serialized row ingestion,
// and column-oriented gather into output `DataChunk`s.
// =============================================================================

#include "common/vector/tuple_data_collection.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/types/composite_codec.hpp"
#include "common/vector/tuple_data_internal.hpp"
#include "common/vector/type_traits.hpp"

namespace rocksql {

TupleDataCollection::TupleDataCollection(std::vector<LogicalType> types,
                                         OperatorMemoryPool* tracker)
    : TupleDataCollection(RowLayout(std::move(types)), tracker) {}

TupleDataCollection::TupleDataCollection(RowLayout layout,
                                         OperatorMemoryPool* tracker)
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
    if (tracker_->Root() != nullptr &&
        tracker_->Root()->MaxQueryMemoryBytes() > 0) {
      const uint64_t global_cap = tracker_->Root()->MaxQueryMemoryBytes();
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

  // Round `rows_per_block_` down to a power of two so `RowPtr(row_id)` and
  // slot allocation use shift + mask instead of 64-bit integer division, and
  // shrink `block_bytes_` to `rows_per_block_ * row_width_` so trailing block
  // RAM past the last addressable row is never allocated or billed.
  row_width_ = layout_.row_width();
  const size_t raw_block_bytes = std::max(target_data, row_width_);
  const size_t raw_rows = raw_block_bytes / row_width_;
  assert(raw_rows >= 1);
  rows_per_block_ = std::bit_floor(raw_rows);
  rows_per_block_shift_ =
      static_cast<uint32_t>(std::countr_zero(rows_per_block_));
  rows_per_block_mask_ = static_cast<uint64_t>(rows_per_block_ - 1u);
  block_bytes_ = rows_per_block_ * row_width_;
  heap_block_bytes_ = target_heap;
}

TupleDataCollection::~TupleDataCollection() noexcept {
  Reset();
}

TupleDataCollection::TupleDataCollection(TupleDataCollection&& other) noexcept
    : layout_(std::move(other.layout_)),
      tracker_(other.tracker_),
      block_bytes_(other.block_bytes_),
      heap_block_bytes_(other.heap_block_bytes_),
      rows_per_block_(other.rows_per_block_),
      rows_per_block_shift_(other.rows_per_block_shift_),
      rows_per_block_mask_(other.rows_per_block_mask_),
      row_width_(other.row_width_),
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
  rows_per_block_shift_ = other.rows_per_block_shift_;
  rows_per_block_mask_ = other.rows_per_block_mask_;
  row_width_ = other.row_width_;
  row_count_ = std::exchange(other.row_count_, 0);
  data_blocks_ = std::move(other.data_blocks_);
  heap_blocks_ = std::move(other.heap_blocks_);
  large_heap_blocks_ = std::move(other.large_heap_blocks_);
  tracked_bytes_ = std::exchange(other.tracked_bytes_, 0);
  return *this;
}

Status TupleDataCollection::TryTrackAdditionalBytes(uint64_t bytes) noexcept {
  if (bytes == 0u) {
    return Status::Ok();
  }
  if (tracker_ != nullptr) {
    const bool ok = tracker_->IsSpillable()
                        ? tracker_->TryReserve(bytes)
                        : tracker_->TryReserveNonSpillable(bytes);
    if (!ok) {
      return Status::Errorf(
          SqlState::OUT_OF_MEMORY,
          "TupleDataCollection exceeded memory pool limit reserving {} bytes",
          bytes);
    }
  }
  tracked_bytes_ += bytes;
  return Status::Ok();
}

void TupleDataCollection::TrackAdditionalBytes(uint64_t bytes) noexcept {
  tracked_bytes_ += bytes;
  if (tracker_ != nullptr) {
    tracker_->Reserve(bytes);
  }
}

Status TupleDataCollection::AllocateRowSlotImpl(bool enforce_cap,
                                                uint8_t** out_slot) {
  const size_t block_idx =
      static_cast<size_t>(row_count_ >> rows_per_block_shift_);
  const size_t offset_in_block =
      static_cast<size_t>(row_count_ & rows_per_block_mask_) * row_width_;

  if (block_idx >= data_blocks_.size()) {
    if (enforce_cap) {
      if (Status st =
              TryTrackAdditionalBytes(static_cast<uint64_t>(block_bytes_));
          !st.ok()) {
        return st;
      }
      std::unique_ptr<uint8_t[]> block(new (std::nothrow)
                                           uint8_t[block_bytes_]);
      if (!block) {
        tracked_bytes_ -= static_cast<uint64_t>(block_bytes_);
        if (tracker_ != nullptr) {
          tracker_->Release(static_cast<uint64_t>(block_bytes_));
        }
        return Status::Error(
            SqlState::OUT_OF_MEMORY,
            "TupleDataCollection data block allocation failed");
      }
      data_blocks_.push_back(std::move(block));
    } else {
      auto block = std::make_unique<uint8_t[]>(block_bytes_);
      data_blocks_.push_back(std::move(block));
      TrackAdditionalBytes(static_cast<uint64_t>(block_bytes_));
    }
  }

  uint8_t* slot = data_blocks_[block_idx].get() + offset_in_block;
  std::memset(slot, 0, row_width_);
  *out_slot = slot;
  return Status::Ok();
}

Status TupleDataCollection::CopyVarLenToArenaImpl(bool enforce_cap,
                                                  std::string_view sv,
                                                  const char** out_ptr) {
  assert(sv.size() > CompactStringSlot::kInlineMaxBytes);

  // Oversized single values (> `heap_block_bytes_`) get a dedicated allocation
  // so standard heap blocks never waste trailing space.
  if (sv.size() > heap_block_bytes_) {
    if (enforce_cap) {
      if (Status st = TryTrackAdditionalBytes(static_cast<uint64_t>(sv.size()));
          !st.ok()) {
        return st;
      }
      std::unique_ptr<char[]> buf(new (std::nothrow) char[sv.size()]);
      if (!buf) {
        tracked_bytes_ -= static_cast<uint64_t>(sv.size());
        if (tracker_ != nullptr) {
          tracker_->Release(static_cast<uint64_t>(sv.size()));
        }
        return Status::Error(
            SqlState::OUT_OF_MEMORY,
            "TupleDataCollection varlen block allocation failed");
      }
      std::memcpy(buf.get(), sv.data(), sv.size());
      *out_ptr = buf.get();
      large_heap_blocks_.push_back(std::move(buf));
      return Status::Ok();
    }

    auto buf = std::make_unique<char[]>(sv.size());
    std::memcpy(buf.get(), sv.data(), sv.size());
    const char* ptr = buf.get();
    large_heap_blocks_.push_back(std::move(buf));
    TrackAdditionalBytes(static_cast<uint64_t>(sv.size()));
    *out_ptr = ptr;
    return Status::Ok();
  }

  if (heap_blocks_.empty() ||
      heap_blocks_.back().capacity - heap_blocks_.back().used < sv.size()) {
    if (enforce_cap) {
      if (Status st =
              TryTrackAdditionalBytes(static_cast<uint64_t>(heap_block_bytes_));
          !st.ok()) {
        return st;
      }
      std::unique_ptr<char[]> data(new (std::nothrow) char[heap_block_bytes_]);
      if (!data) {
        tracked_bytes_ -= static_cast<uint64_t>(heap_block_bytes_);
        if (tracker_ != nullptr) {
          tracker_->Release(static_cast<uint64_t>(heap_block_bytes_));
        }
        return Status::Error(
            SqlState::OUT_OF_MEMORY,
            "TupleDataCollection heap block allocation failed");
      }
      HeapBlock block;
      block.data = std::move(data);
      block.capacity = heap_block_bytes_;
      block.used = 0;
      heap_blocks_.push_back(std::move(block));
    } else {
      HeapBlock block;
      block.data = std::make_unique<char[]>(heap_block_bytes_);
      block.capacity = heap_block_bytes_;
      block.used = 0;
      heap_blocks_.push_back(std::move(block));
      TrackAdditionalBytes(static_cast<uint64_t>(heap_block_bytes_));
    }
  }

  HeapBlock& active = heap_blocks_.back();
  char* dst = active.data.get() + active.used;
  std::memcpy(dst, sv.data(), sv.size());
  active.used += sv.size();
  *out_ptr = dst;
  return Status::Ok();
}

Status TupleDataCollection::WriteVectorCellImpl(bool enforce_cap,
                                                uint8_t* row_ptr, size_t col,
                                                const Vector& vec,
                                                size_t row_idx) {
  const TypeId tid = layout_.types()[col].id;
  if (tid == TypeId::SQL_NULL || vec.IsNull(row_idx)) {
    RowLayout::SetNull(row_ptr, col);
    return Status::Ok();
  }

  uint8_t* col_ptr = row_ptr + layout_.column_offset(col);
  if (VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
        using StorageT = typename TypeTraits<T>::VectorStorageType;
        StorageT v = tuple_data_detail::ReadVectorFixed<T>(vec, row_idx);
        if constexpr (T == TypeId::BOOLEAN) {
          v = (v != 0) ? uint8_t{1} : uint8_t{0};
        }
        tuple_data_detail::WritePod<StorageT>(col_ptr, v);
      })) {
    return Status::Ok();
  }

  if (layout_.types()[col].UsesCompactSlot()) {
    std::string composite_buf;
    std::string_view sv;
    if (layout_.types()[col].IsComposite()) {
      EncodeCompositeCell(vec.GetValue(row_idx), &composite_buf);
      sv = composite_buf;
    } else {
      sv = tuple_data_detail::ReadVectorVarLen(vec, row_idx);
    }
    if (sv.size() <= CompactStringSlot::kInlineMaxBytes) {
      CompactStringSlot::WriteInline(col_ptr, sv);
    } else {
      const char* heap_ptr = nullptr;
      if (Status st = CopyVarLenToArenaImpl(enforce_cap, sv, &heap_ptr);
          !st.ok()) {
        return st;
      }
      CompactStringSlot::WriteOutOfLine(col_ptr, sv, heap_ptr);
    }
    return Status::Ok();
  }

  RowLayout::SetNull(row_ptr, col);
  return Status::Ok();
}

uint64_t TupleDataCollection::AppendRow(const DataChunk& chunk,
                                        size_t chunk_row) {
  assert(chunk.column_count() == layout_.column_count());
  uint8_t* slot = nullptr;
  (void)AllocateRowSlotImpl(/*enforce_cap=*/false, &slot);
  const uint64_t row_id = row_count_++;

  for (size_t c = 0; c < layout_.column_count(); ++c) {
    (void)WriteVectorCellImpl(/*enforce_cap=*/false, slot, c, chunk.data(c),
                              chunk_row);
  }

  return row_id;
}

Status TupleDataCollection::TryAppendRow(const DataChunk& chunk,
                                         size_t chunk_row) {
  if (chunk.column_count() != layout_.column_count()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TupleDataCollection::TryAppendRow column count mismatch");
  }

  uint8_t* slot = nullptr;
  if (Status st = AllocateRowSlotImpl(/*enforce_cap=*/true, &slot); !st.ok()) {
    return st;
  }

  for (size_t c = 0; c < layout_.column_count(); ++c) {
    if (Status st = WriteVectorCellImpl(/*enforce_cap=*/true, slot, c,
                                        chunk.data(c), chunk_row);
        !st.ok()) {
      return st;
    }
  }

  ++row_count_;
  return Status::Ok();
}

uint64_t TupleDataCollection::AppendRowFromVectors(std::span<const Vector> cols,
                                                   size_t row_idx) {
  assert(cols.size() == layout_.column_count());
  uint8_t* slot = nullptr;
  (void)AllocateRowSlotImpl(/*enforce_cap=*/false, &slot);
  const uint64_t row_id = row_count_++;

  for (size_t c = 0; c < cols.size(); ++c) {
    (void)WriteVectorCellImpl(/*enforce_cap=*/false, slot, c, cols[c], row_idx);
  }

  return row_id;
}

uint64_t TupleDataCollection::AppendRowFromUnified(
    std::span<const Vector> cols, std::span<const UnifiedVectorFormat> fmts,
    size_t row_idx) {
  assert(cols.size() == layout_.column_count());
  assert(fmts.size() == cols.size());

  uint8_t* slot = nullptr;
  (void)AllocateRowSlotImpl(/*enforce_cap=*/false, &slot);
  const uint64_t row_id = row_count_++;

  for (size_t c = 0; c < cols.size(); ++c) {
    const TypeId tid = layout_.types()[c].id;
    const UnifiedVectorFormat& fmt = fmts[c];
    const uint32_t phys = fmt.get_index(row_idx);

    if (tid == TypeId::SQL_NULL || !fmt.IsValid(phys)) {
      RowLayout::SetNull(slot, c);
      continue;
    }

    uint8_t* col_ptr = slot + layout_.column_offset(c);
    if (VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
          using StorageT = typename TypeTraits<T>::VectorStorageType;
          StorageT v = fmt.GetData<StorageT>()[phys];
          if constexpr (T == TypeId::BOOLEAN) {
            v = (v != 0) ? uint8_t{1} : uint8_t{0};
          }
          tuple_data_detail::WritePod<StorageT>(col_ptr, v);
        })) {
      continue;
    }

    if (layout_.types()[c].UsesCompactSlot()) {
      std::string composite_buf;
      std::string_view sv;
      if (layout_.types()[c].IsComposite()) {
        // `Vector::GetValue` expects the *logical* row index `row_idx` so
        // `DICTIONARY`-sliced `ARRAY`/`STRUCT` vectors apply `sel_` once.
        EncodeCompositeCell(cols[c].GetValue(row_idx), &composite_buf);
        sv = composite_buf;
      } else {
        sv = fmt.GetData<std::string_view>()[phys];
      }

      if (sv.size() <= CompactStringSlot::kInlineMaxBytes) {
        CompactStringSlot::WriteInline(col_ptr, sv);
      } else {
        const char* heap_ptr = nullptr;
        (void)CopyVarLenToArenaImpl(/*enforce_cap=*/false, sv, &heap_ptr);
        CompactStringSlot::WriteOutOfLine(col_ptr, sv, heap_ptr);
      }
      continue;
    }

    RowLayout::SetNull(slot, c);
  }

  return row_id;
}

Status TupleDataCollection::AppendChunkImpl(bool enforce_cap,
                                            const DataChunk& chunk) {
  if (chunk.column_count() != layout_.column_count()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "TupleDataCollection::TryAppendChunk column count mismatch");
  }

  const size_t n = chunk.size();
  if (n == 0) {
    return Status::Ok();
  }

  // Snapshot all mutable collection state BEFORE allocating any data/heap
  // blocks so a mid-chunk `OUT_OF_MEMORY` in `TryAppendChunk` rolls back
  // atomically with zero leaked blocks, reservations, or partial rows.
  const size_t prev_data_blocks = data_blocks_.size();
  const size_t prev_heap_blocks = heap_blocks_.size();
  const size_t prev_large_heap_blocks = large_heap_blocks_.size();
  const size_t prev_heap_used =
      heap_blocks_.empty() ? 0u : heap_blocks_.back().used;
  const uint64_t prev_tracked_bytes = tracked_bytes_;
  const uint64_t prev_row_count = row_count_;

  auto rollback = [&]() noexcept {
    if (data_blocks_.size() > prev_data_blocks) {
      data_blocks_.resize(prev_data_blocks);
    }
    if (heap_blocks_.size() > prev_heap_blocks) {
      heap_blocks_.resize(prev_heap_blocks);
    }
    if (!heap_blocks_.empty()) {
      heap_blocks_.back().used = prev_heap_used;
    }
    if (large_heap_blocks_.size() > prev_large_heap_blocks) {
      large_heap_blocks_.resize(prev_large_heap_blocks);
    }
    if (tracked_bytes_ > prev_tracked_bytes) {
      const uint64_t delta = tracked_bytes_ - prev_tracked_bytes;
      if (tracker_ != nullptr) {
        tracker_->Release(delta);
      }
      tracked_bytes_ = prev_tracked_bytes;
    }
    row_count_ = prev_row_count;
  };

  // Phase 1: Ensure enough `DataBlock`s exist to hold `[prev_row_count ..
  // prev_row_count + n)` (supporting arbitrary multi-block spans including
  // wide rows where `rows_per_block_ < n`).
  const uint64_t last_row_id = prev_row_count + static_cast<uint64_t>(n - 1u);
  const size_t required_blocks =
      static_cast<size_t>(last_row_id >> rows_per_block_shift_) + 1u;
  const size_t new_blocks = (required_blocks > data_blocks_.size())
                                ? (required_blocks - data_blocks_.size())
                                : 0u;

  if (new_blocks > 0) {
    const uint64_t per_block = static_cast<uint64_t>(block_bytes_);
    if (enforce_cap) {
      if (static_cast<uint64_t>(new_blocks) >
          std::numeric_limits<uint64_t>::max() / per_block) {
        return Status::Error(SqlState::OUT_OF_MEMORY,
                             "TupleDataCollection data block size overflow");
      }
      const uint64_t total_new_bytes =
          static_cast<uint64_t>(new_blocks) * per_block;
      if (Status st = TryTrackAdditionalBytes(total_new_bytes); !st.ok()) {
        return st;
      }
      data_blocks_.reserve(required_blocks);
      for (size_t b = 0; b < new_blocks; ++b) {
        std::unique_ptr<uint8_t[]> block(new (std::nothrow)
                                             uint8_t[block_bytes_]);
        if (!block) {
          rollback();
          return Status::Error(
              SqlState::OUT_OF_MEMORY,
              "TupleDataCollection data block allocation failed");
        }
        data_blocks_.push_back(std::move(block));
      }
    } else {
      data_blocks_.reserve(required_blocks);
      for (size_t b = 0; b < new_blocks; ++b) {
        data_blocks_.push_back(std::make_unique<uint8_t[]>(block_bytes_));
      }
      TrackAdditionalBytes(static_cast<uint64_t>(new_blocks) * per_block);
    }
  }

  // Helper visiting contiguous single-block segments `[seg_start .. seg_end)`
  // across the target rows so inner column loops perform pure strided stores
  // (`row_ptr += row_width_`) without per-row block-pointer lookups.
  auto for_each_segment = [&](auto&& fn) -> Status {
    size_t seg_start = 0;
    while (seg_start < n) {
      const uint64_t first_id =
          prev_row_count + static_cast<uint64_t>(seg_start);
      const size_t block_idx =
          static_cast<size_t>(first_id >> rows_per_block_shift_);
      const size_t row_in_block =
          static_cast<size_t>(first_id & rows_per_block_mask_);
      const size_t seg_len =
          std::min(n - seg_start, rows_per_block_ - row_in_block);
      uint8_t* seg_base =
          data_blocks_[block_idx].get() + row_in_block * row_width_;
      if (Status st = fn(seg_start, seg_len, seg_base); !st.ok()) {
        return st;
      }
      seg_start += seg_len;
    }
    return Status::Ok();
  };

  // Phase 2: Bulk zero-initialize target row slots across each contiguous block
  // segment so null bitmaps start cleared and padding bytes stay deterministic.
  (void)for_each_segment(
      [&](size_t /*seg_start*/, size_t seg_len, uint8_t* seg_base) -> Status {
        std::memset(seg_base, 0, seg_len * row_width_);
        return Status::Ok();
      });

  // Phase 3: Column-major batch writes. Hoist `ToUnifiedFormat` and `TypeId`
  // dispatch once per column across all `n` rows.
  UnifiedVectorFormat fmt;
  std::string composite_buf;

  for (size_t c = 0; c < layout_.column_count(); ++c) {
    const TypeId tid = layout_.types()[c].id;
    const Vector& vec = chunk.data(c);
    const size_t null_byte = c >> 3;
    const uint8_t null_mask = static_cast<uint8_t>(1U << (c & 7U));
    const size_t col_off = layout_.column_offset(c);

    auto mark_column_all_null = [&]() {
      (void)for_each_segment([&](size_t /*seg_start*/, size_t seg_len,
                                 uint8_t* seg_base) -> Status {
        uint8_t* row_ptr = seg_base;
        for (size_t i = 0; i < seg_len; ++i) {
          row_ptr[null_byte] |= null_mask;
          row_ptr += row_width_;
        }
        return Status::Ok();
      });
    };

    if (tid == TypeId::SQL_NULL || tid == TypeId::INVALID ||
        vec.type().id == TypeId::SQL_NULL ||
        (vec.vector_type() == VectorType::CONSTANT && vec.IsNull(0))) {
      mark_column_all_null();
      continue;
    }

    vec.ToUnifiedFormat(n, &fmt);
    if (fmt.type.id == TypeId::SQL_NULL || fmt.type.id == TypeId::INVALID ||
        fmt.validity == nullptr) {
      mark_column_all_null();
      continue;
    }

    const uint32_t* sel = fmt.sel;
    const bool all_valid = fmt.all_valid;
    const bool is_flat = (fmt.vector_type == VectorType::FLAT);

    if (VisitFixedType(tid, [&]<TypeId T>(TypeTag<T>) {
          using StorageT = typename TypeTraits<T>::VectorStorageType;
          const auto* data = fmt.GetData<StorageT>();
          auto write_val = [&](uint8_t* row_ptr, StorageT v) noexcept {
            if constexpr (T == TypeId::BOOLEAN) {
              v = (v != 0) ? uint8_t{1} : uint8_t{0};
            }
            tuple_data_detail::WritePod<StorageT>(row_ptr + col_off, v);
          };

          (void)for_each_segment([&](size_t seg_start, size_t seg_len,
                                     uint8_t* seg_base) -> Status {
            uint8_t* row_ptr = seg_base;
            if (all_valid) {
              if (is_flat) {
                for (size_t i = 0; i < seg_len; ++i) {
                  write_val(row_ptr, data[seg_start + i]);
                  row_ptr += row_width_;
                }
              } else {
                for (size_t i = 0; i < seg_len; ++i) {
                  write_val(row_ptr, data[sel[seg_start + i]]);
                  row_ptr += row_width_;
                }
              }
            } else if (is_flat) {
              for (size_t i = 0; i < seg_len; ++i) {
                const size_t r = seg_start + i;
                if (!fmt.IsValid(r)) {
                  row_ptr[null_byte] |= null_mask;
                } else {
                  write_val(row_ptr, data[r]);
                }
                row_ptr += row_width_;
              }
            } else {
              for (size_t i = 0; i < seg_len; ++i) {
                const uint32_t phys = sel[seg_start + i];
                if (!fmt.IsValid(phys)) {
                  row_ptr[null_byte] |= null_mask;
                } else {
                  write_val(row_ptr, data[phys]);
                }
                row_ptr += row_width_;
              }
            }
            return Status::Ok();
          });
        })) {
      continue;
    }

    if (layout_.types()[c].IsVarLenBytes()) {
      const auto* data = fmt.GetData<std::string_view>();
      Status st = for_each_segment(
          [&](size_t seg_start, size_t seg_len, uint8_t* seg_base) -> Status {
            uint8_t* row_ptr = seg_base;
            for (size_t i = 0; i < seg_len; ++i) {
              const size_t r = seg_start + i;
              const uint32_t phys = is_flat ? static_cast<uint32_t>(r) : sel[r];
              if (!all_valid && !fmt.IsValid(phys)) {
                row_ptr[null_byte] |= null_mask;
                row_ptr += row_width_;
                continue;
              }
              const std::string_view sv = data[phys];
              uint8_t* col_ptr = row_ptr + col_off;
              if (sv.size() <= CompactStringSlot::kInlineMaxBytes) {
                CompactStringSlot::WriteInline(col_ptr, sv);
              } else {
                const char* heap_ptr = nullptr;
                if (Status copy_st =
                        CopyVarLenToArenaImpl(enforce_cap, sv, &heap_ptr);
                    !copy_st.ok()) {
                  return copy_st;
                }
                CompactStringSlot::WriteOutOfLine(col_ptr, sv, heap_ptr);
              }
              row_ptr += row_width_;
            }
            return Status::Ok();
          });
      if (!st.ok()) {
        if (enforce_cap) {
          rollback();
        }
        return st;
      }
      continue;
    }

    if (layout_.types()[c].IsComposite()) {
      Status st = for_each_segment(
          [&](size_t seg_start, size_t seg_len, uint8_t* seg_base) -> Status {
            uint8_t* row_ptr = seg_base;
            for (size_t i = 0; i < seg_len; ++i) {
              const size_t r = seg_start + i;
              const uint32_t phys = is_flat ? static_cast<uint32_t>(r) : sel[r];
              if (!all_valid && !fmt.IsValid(phys)) {
                row_ptr[null_byte] |= null_mask;
                row_ptr += row_width_;
                continue;
              }
              composite_buf.clear();
              // Pass *logical* row index `r` to `GetValue` so `DICTIONARY`-sliced
              // `ARRAY`/`STRUCT` vectors apply `sel_` once.
              EncodeCompositeCell(vec.GetValue(r), &composite_buf);
              const std::string_view sv(composite_buf);
              uint8_t* col_ptr = row_ptr + col_off;
              if (sv.size() <= CompactStringSlot::kInlineMaxBytes) {
                CompactStringSlot::WriteInline(col_ptr, sv);
              } else {
                const char* heap_ptr = nullptr;
                if (Status copy_st =
                        CopyVarLenToArenaImpl(enforce_cap, sv, &heap_ptr);
                    !copy_st.ok()) {
                  return copy_st;
                }
                CompactStringSlot::WriteOutOfLine(col_ptr, sv, heap_ptr);
              }
              row_ptr += row_width_;
            }
            return Status::Ok();
          });
      if (!st.ok()) {
        if (enforce_cap) {
          rollback();
        }
        return st;
      }
      continue;
    }

    mark_column_all_null();
  }

  // Phase 4: All columns succeeded; publish the newly appended rows atomically.
  row_count_ = prev_row_count + static_cast<uint64_t>(n);
  return Status::Ok();
}

void TupleDataCollection::AppendChunk(const DataChunk& chunk) {
  assert(chunk.column_count() == layout_.column_count());
  (void)AppendChunkImpl(/*enforce_cap=*/false, chunk);
}

Status TupleDataCollection::TryAppendChunk(const DataChunk& chunk) {
  return AppendChunkImpl(/*enforce_cap=*/true, chunk);
}

uint64_t TupleDataCollection::AppendCompactRow(const uint8_t* src_row) {
  const uint64_t row_id = row_count_;
  uint8_t* dst = nullptr;
  (void)AllocateRowSlotImpl(/*enforce_cap=*/false, &dst);
  std::memcpy(dst, src_row, layout_.row_width());

  if (layout_.has_varlen()) {
    for (size_t c = 0; c < layout_.column_count(); ++c) {
      if (layout_.types()[c].UsesCompactSlot() &&
          !RowLayout::IsNull(src_row, c)) {
        const std::string_view sv = layout_.GetStringView(src_row, c);
        if (sv.size() > CompactStringSlot::kInlineMaxBytes) {
          const char* heap_ptr = nullptr;
          (void)CopyVarLenToArenaImpl(/*enforce_cap=*/false, sv, &heap_ptr);
          CompactStringSlot::WriteOutOfLine(dst + layout_.column_offset(c), sv,
                                            heap_ptr);
        }
      }
    }
  }

  ++row_count_;
  return row_id;
}

uint64_t TupleDataCollection::EstimateSerializedRowAdditionalBytes(
    std::string_view bytes) const noexcept {
  uint64_t additional = 0u;
  const size_t block_idx =
      static_cast<size_t>(row_count_ >> rows_per_block_shift_);
  if (block_idx >= data_blocks_.size()) {
    additional += static_cast<uint64_t>(block_bytes_);
  }
  if (!layout_.has_varlen()) {
    return additional;
  }

  const size_t bitmap_bytes = layout_.bitmap_bytes();
  if (bytes.size() < bitmap_bytes) {
    return additional;
  }
  const auto* base = reinterpret_cast<const uint8_t*>(bytes.data());
  size_t pos = bitmap_bytes;
  size_t rem_heap =
      heap_blocks_.empty()
          ? 0u
          : (heap_blocks_.back().capacity - heap_blocks_.back().used);

  for (size_t c = 0; c < layout_.column_count(); ++c) {
    const TypeId tid = layout_.types()[c].id;
    if (tid == TypeId::SQL_NULL || RowLayout::IsNull(base, c)) {
      continue;
    }
    if (layout_.types()[c].UsesCompactSlot()) {
      if (bytes.size() - pos < 4u) {
        break;
      }
      const uint32_t len = tuple_data_detail::ReadU32Le(base + pos);
      pos += 4u;
      if (bytes.size() - pos < len) {
        break;
      }
      pos += len;
      if (len > CompactStringSlot::kInlineMaxBytes) {
        if (len > heap_block_bytes_) {
          additional += static_cast<uint64_t>(len);
        } else if (len <= rem_heap) {
          rem_heap -= len;
        } else {
          additional += static_cast<uint64_t>(heap_block_bytes_);
          rem_heap = heap_block_bytes_ - len;
        }
      }
    } else {
      const size_t col_bytes = RowLayout::FixedColumnSize(tid);
      if (bytes.size() - pos < col_bytes) {
        break;
      }
      pos += col_bytes;
    }
  }
  return additional;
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
      const uint32_t len = tuple_data_detail::ReadU32Le(base + pos);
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

  uint8_t* slot = nullptr;
  (void)AllocateRowSlotImpl(/*enforce_cap=*/false, &slot);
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
      const uint32_t len = tuple_data_detail::ReadU32Le(base + pos);
      pos += 4;
      const std::string_view sv(reinterpret_cast<const char*>(base + pos), len);
      pos += len;

      if (len <= CompactStringSlot::kInlineMaxBytes) {
        CompactStringSlot::WriteInline(col_dst, sv);
      } else {
        const char* heap_ptr = nullptr;
        (void)CopyVarLenToArenaImpl(/*enforce_cap=*/false, sv, &heap_ptr);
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

    VisitType(tid, [&]<TypeId T>(TypeTag<T>) {
      using Traits = TypeTraits<T>;
      if constexpr (T == TypeId::BOOLEAN) {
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
      } else if constexpr (Traits::kIsFixedWidth) {
        using StorageT = typename Traits::VectorStorageType;
        gather_fixed.template operator()<StorageT>();
      } else if constexpr (Traits::kIsVarLenBytes) {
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
      } else if constexpr (Traits::kIsComposite) {
        for (size_t i = 0; i < n; ++i) {
          const uint8_t* row = ptrs[i];
          if (row == nullptr || (row[null_byte] & null_mask) != 0) {
            dst_vec.SetNull(dst_row_offset + i);
            continue;
          }
          tuple_data_detail::WriteCompactCellToVector(
              layout, row, src_col, &dst_vec, dst_row_offset + i);
        }
      } else {
        ValidityMask& dst_val = dst_vec.validity();
        for (size_t i = 0; i < n; ++i) {
          dst_val.SetInvalid(dst_row_offset + i);
        }
      }
    });
  }
}

void TupleDataCollection::RebindTracker(
    OperatorMemoryPool* new_tracker) noexcept {
  if (tracker_ == new_tracker) {
    return;
  }

  if (tracked_bytes_ > 0) {
    if (tracker_ != nullptr && new_tracker != nullptr) {
      // Zero-spike in-place byte handoff when both pools share the same
      // `RootMemoryPool`, avoiding 2x `QueryPeakBytes()` inflation during
      // parallel finalize transfers.
      tracker_->TransferTo(*new_tracker, tracked_bytes_);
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
