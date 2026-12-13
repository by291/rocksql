// =============================================================================
// execution/operators/window_frame.cpp — Window Partition Store, Segment Tree
//                                        & Frame Bound Evaluator
// =============================================================================
//
// Implements the core data structures and frame semantics shared by the single
// unified paged window evaluator (`window.cpp`):
//
//   1. `ScopedAggState`:
//      64-byte-aligned RAII aggregate accumulator replacing both legacy
//      `ScopedAggState` and `StreamingAggSlot`.
//
//   2. `WindowPartitionStore` (over `SpillEngine`):
//      Single-representation paged partition storage:
//        - In-memory fast path keeps sealed `DataChunk` pages resident with
//          zero serialization and zero disk I/O.
//        - Oversized partitions cut pages in O(1) (`min = 1` row, bounded by
//          both `target_page_bytes` and `max_page_rows`), destroy resident
//          chunks strictly BEFORE calling `SpillEngine::CreateBlock()`
//          (zero double-bill spike), and decode at most 2 spilled pages at a
//          time (`PRIMARY` + `AUX`) with `AuxSwitchHook` ref-release discipline.
//
//   3. `WindowPageSegmentTree`:
//      Power-of-2 iterative bottom-up strict left-to-right Segment Tree over
//      pages `0 .. P-1` with shared fixed + dynamic byte budget tracking.
//
//   4. Frame Semantics (`FindRangeOffsetBound`, `ComputeFrameBounds`,
//      `ApplyFrameExclude`, `ComputeNtileBucket`):
//      Single implementation of all 5 SQL `RANGE` offset type families,
//      `ROWS`/`GROUPS` offset bounds (INT4 + INT8), strict NULL isolation, and
//      all 4 PostgreSQL `EXCLUDE` modes.
// =============================================================================

#include "execution/operators/window_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/flight_recorder.hpp"
#include "common/logging.hpp"
#include "common/types/timezone.hpp"
#include "execution/spill_telemetry.hpp"
#include "execution/tuple_utils.hpp"

namespace rocksql::window_detail {
namespace {

constexpr uint64_t kSmallWorkMemInitCapThreshold = 256ULL * 1024ULL;
constexpr size_t kMinInitChunkCapacity = 16;
constexpr uint32_t kActiveSyncRowStride = 64;

// Rounds `size` up to the next multiple of power-of-2 `align`.
[[nodiscard]] size_t AlignUp(size_t size, size_t align) noexcept {
  return (size + align - 1) & ~(align - 1);
}

// Appends a length-prefixed serialized row (`[uint32_t len][row_bytes]`) onto
// a block payload buffer destined for `SpillEngine::CreateBlock`.
void AppendLengthPrefixedRow(std::string_view row_bytes,
                             std::vector<uint8_t>* out) {
  const uint32_t len = static_cast<uint32_t>(row_bytes.size());
  const size_t pos = out->size();
  out->resize(pos + sizeof(uint32_t) + row_bytes.size());
  std::memcpy(out->data() + pos, &len, sizeof(uint32_t));
  if (!row_bytes.empty()) {
    std::memcpy(out->data() + pos + sizeof(uint32_t), row_bytes.data(),
                row_bytes.size());
  }
}

// Computes `10^exp` as `Int128` for exact decimal rescaling (`exp <= 38`).
[[nodiscard]] Int128 Pow10Int128(uint8_t exp) noexcept {
  Int128 p = 1;
  for (uint8_t i = 0; i < exp; ++i) {
    p *= 10;
  }
  return p;
}

// Computes `10^exp` as `long double` for fallback comparisons when rescaling
// overflows `Int128`.
[[nodiscard]] long double Pow10LongDouble(uint8_t exp) noexcept {
  long double p = 1.0L;
  for (uint8_t i = 0; i < exp; ++i) {
    p *= 10.0L;
  }
  return p;
}

// Converts an exact numeric value (`INT4`, `INT8`, `FLOAT8`, `NUMERIC`) to
// `double`.
[[nodiscard]] double NumericToDouble(const Value& v) noexcept {
  switch (v.Type().id) {
    case TypeId::INT4:
      return static_cast<double>(v.GetInt4());
    case TypeId::INT8:
      return static_cast<double>(v.GetInt8());
    case TypeId::FLOAT8:
      return v.GetFloat8();
    case TypeId::NUMERIC: {
      double scale_div = 1.0;
      for (uint8_t i = 0; i < v.Type().scale; ++i) {
        scale_div *= 10.0;
      }
      return static_cast<double>(v.GetNumeric()) / scale_div;
    }
    default:
      return 0.0;
  }
}

// Extracts an `Int128` scaled by `10^target_scale` from an `INT4`/`INT8`/
// `NUMERIC` value (returning `false` if scaling overflows `Int128`).
[[nodiscard]] bool NumericToScaledInt128(const Value& v, uint8_t target_scale,
                                         Int128* out) noexcept {
  Int128 raw = 0;
  uint8_t src_scale = 0;
  switch (v.Type().id) {
    case TypeId::INT4:
      raw = static_cast<Int128>(v.GetInt4());
      break;
    case TypeId::INT8:
      raw = static_cast<Int128>(v.GetInt8());
      break;
    case TypeId::NUMERIC:
      raw = v.GetNumeric();
      src_scale = v.Type().scale;
      break;
    default:
      return false;
  }

  const uint8_t diff =
      (target_scale >= src_scale) ? (target_scale - src_scale) : 0;
  if (diff == 0) {
    *out = raw;
    return true;
  }

  const Int128 mult = Pow10Int128(diff);
  if (__builtin_mul_overflow(raw, mult, out)) {
    return false;
  }
  return true;
}

}  // namespace

// =============================================================================
// ScopedAggState
// =============================================================================

ScopedAggState::ScopedAggState(AggregateExecSpec spec)
    : spec_(std::move(spec)) {
  const size_t align =
      std::max<size_t>(spec_.func->state_align, alignof(std::max_align_t));
  buf_.resize(spec_.func->state_size + align);

  const uintptr_t addr = reinterpret_cast<uintptr_t>(buf_.data());
  const uintptr_t aligned = (addr + align - 1) & ~(align - 1);
  ptr_ = reinterpret_cast<uint8_t*>(aligned);
  spec_.func->init(spec_, ptr_);
}

ScopedAggState::~ScopedAggState() noexcept {
  if (ptr_ != nullptr && spec_.func != nullptr &&
      spec_.func->destroy != nullptr) {
    spec_.func->destroy(spec_, ptr_);
  }
  ptr_ = nullptr;
}

// =============================================================================
// WindowPartitionStore
// =============================================================================

WindowPartitionStore::WindowPartitionStore(
    const std::vector<LogicalType>& child_types, const RowLayout& child_layout,
    OperatorMemoryPool* tracker, const ExecContext* exec_ctx,
    const std::string& spill_dir, SpillEngineResolver spill_engine_resolver)
    : child_types_(&child_types),
      child_layout_(&child_layout),
      tracker_(tracker),
      exec_ctx_(exec_ctx),
      spill_dir_(spill_dir),
      spill_engine_resolver_(std::move(spill_engine_resolver)) {}

WindowPartitionStore::~WindowPartitionStore() noexcept {
  Reset();
}

void WindowPartitionStore::BeginPartition(uint64_t target_page_bytes,
                                          uint32_t max_page_rows) {
  Reset();

  target_page_bytes_ = std::max<uint64_t>(1u, target_page_bytes);
  max_page_rows_ = std::max<uint32_t>(1u, max_page_rows);

  // Choose initial chunk capacity from fixed column slot width so tight
  // `work_mem` wide-schema partitions avoid oversized fixed buffers while
  // generous/unlimited budgets use full `max_page_rows_` chunks.
  const uint64_t eff_wm =
      (tracker_ != nullptr) ? tracker_->EffectiveWorkMemBytes() : 0;
  if (eff_wm == 0 || eff_wm > kSmallWorkMemInitCapThreshold) {
    init_cap_ = static_cast<size_t>(max_page_rows_);
  } else {
    size_t fixed_slot_bytes = 0;
    for (const LogicalType& t : *child_types_) {
      fixed_slot_bytes += RowLayout::FixedColumnSize(t.id) + 1;
    }
    fixed_slot_bytes = std::max<size_t>(8, fixed_slot_bytes);
    const size_t cap_est =
        static_cast<size_t>(target_page_bytes_ / fixed_slot_bytes);
    init_cap_ = std::clamp<size_t>(cap_est, kMinInitChunkCapacity,
                                   static_cast<size_t>(max_page_rows_));
  }
}

void WindowPartitionStore::EnsureActiveChunkInitialized() {
  if (active_chunk_.capacity() == 0) {
    active_chunk_.Initialize(*child_types_, init_cap_);
    SyncActiveChunkTrackedBytes();
  }
}

void WindowPartitionStore::SyncActiveChunkTrackedBytes() noexcept {
  const uint64_t now = (active_chunk_.capacity() > 0)
                           ? EstimateChunkMemoryBytes(active_chunk_)
                           : 0;
  if (tracker_ != nullptr) {
    if (now > active_tracked_bytes_) {
      tracker_->Reserve(now - active_tracked_bytes_);
    } else if (active_tracked_bytes_ > now) {
      tracker_->Release(active_tracked_bytes_ - now);
    }
  }
  active_tracked_bytes_ = now;
}

void WindowPartitionStore::SealActiveResidentChunk() {
  if (active_chunk_.size() == 0) {
    return;
  }

  // Reconcile exact chunk footprint once on page seal, then transfer ownership
  // and tracked bytes into `WindowPageMeta` with zero copy.
  SyncActiveChunkTrackedBytes();

  WindowPageMeta meta;
  meta.start_row = active_page_start_row_;
  meta.row_count = static_cast<uint32_t>(active_chunk_.size());
  meta.resident_tracked_bytes = active_tracked_bytes_;
  meta.resident_chunk = std::move(active_chunk_);

  max_page_rows_observed_ = std::max(max_page_rows_observed_, meta.row_count);
  active_page_start_row_ += meta.row_count;
  pages_.push_back(std::move(meta));

  active_chunk_ = DataChunk{};
  active_tracked_bytes_ = 0;
  active_row_bytes_ = 0;
  rows_since_sync_ = 0;
}

Status WindowPartitionStore::CreateSpilledBlockPage(
    uint64_t start_row, uint32_t row_count, std::vector<uint8_t> block_buf,
    SpillEngine* spill_engine, std::vector<WindowPageMeta>* out) {
  auto id_res = spill_engine->CreateBlock(std::move(block_buf), tracker_,
                                          SpillCompressionForExec(exec_ctx_));
  if (!id_res.ok()) {
    return id_res.status();
  }

  const SpillBlockId block_id = id_res.value();
  SpillBlockHandle handle(spill_engine, block_id);

  // If cooperative pressure remains above `work_mem` after block creation,
  // explicitly evict this block so RAM returns strictly below budget.
  if (tracker_ != nullptr && tracker_->ShouldSpill()) {
    if (Status st = spill_engine->EvictBlock(block_id); !st.ok()) {
      return st;
    }
  }

  WindowPageMeta meta;
  meta.start_row = start_row;
  meta.row_count = row_count;
  meta.block = std::move(handle);
  out->push_back(std::move(meta));
  return Status::Ok();
}

Status WindowPartitionStore::FlushActiveSpillPage() {
  if (active_spill_rows_ == 0) {
    return Status::Ok();
  }

  SpillEngine* spill_engine = spill_engine_resolver_();
  if (spill_engine == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "WindowPartitionStore::FlushActiveSpillPage: missing SpillEngine");
  }

  const uint32_t rows = active_spill_rows_;
  const uint64_t start_row = active_page_start_row_;
  std::vector<uint8_t> block_buf;
  block_buf.swap(active_spill_buf_);

  active_spill_rows_ = 0;
  active_page_start_row_ += rows;
  max_page_rows_observed_ = std::max(max_page_rows_observed_, rows);

  return CreateSpilledBlockPage(start_row, rows, std::move(block_buf),
                                spill_engine, &pages_);
}

Status WindowPartitionStore::TransitionToSpilled() {
  if (spilled_) {
    return Status::Ok();
  }

  SpillEngine* spill_engine = spill_engine_resolver_();
  if (spill_engine == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "WindowPartitionStore::TransitionToSpilled: missing SpillEngine");
  }

  // Recompute `target_page_bytes_` from current cooperative `eff_wm` so any
  // mid-partition memory arbitration shrinkage is respected immediately.
  const uint64_t eff_wm =
      (tracker_ != nullptr && tracker_->EffectiveWorkMemBytes() > 0)
          ? tracker_->EffectiveWorkMemBytes()
          : RootMemoryPool::kMinArbitratedWorkMemBytes;
  target_page_bytes_ =
      std::max<uint64_t>(kMinWindowPageTargetBytes, eff_wm / 8u);

  const uint64_t used_bytes =
      (tracker_ != nullptr) ? tracker_->UsedBytes() : 0u;
  RecordFlightEvent(LogComp::EXEC, FlightEvent::OP_SPILL_START,
                    static_cast<int64_t>(total_rows_),
                    static_cast<int64_t>(used_bytes),
                    static_cast<int64_t>(eff_wm));
  RSQL_LOG(EXEC, DEBUG, "window_spill_started", KV("rows", total_rows_),
           KV("used_bytes", used_bytes), KV("work_mem_bytes", eff_wm));

  // Seal any partially filled active chunk and drop the staging buffer so zero
  // idle `DataChunk` bytes remain allocated during spill mode.
  if (active_chunk_.size() > 0) {
    SealActiveResidentChunk();
  } else if (active_tracked_bytes_ > 0 || active_chunk_.capacity() > 0) {
    active_chunk_.Clear();
    if (tracker_ != nullptr && active_tracked_bytes_ > 0) {
      tracker_->Release(active_tracked_bytes_);
    }
    active_tracked_bytes_ = 0;
  }

  struct SerializedSubPage {
    uint64_t start_row = 0;
    uint32_t row_count = 0;
    std::vector<uint8_t> buf;
  };

  std::vector<WindowPageMeta> spilled_pages;
  spilled_pages.reserve(pages_.size());
  uint32_t new_max_rows = 0;

  for (WindowPageMeta& p : pages_) {
    if (exec_ctx_ != nullptr) {
      if (Status st = exec_ctx_->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    if (!p.resident_chunk.has_value()) {
      new_max_rows = std::max(new_max_rows, p.row_count);
      spilled_pages.push_back(std::move(p));
      continue;
    }

    // Serialize `p.resident_chunk` into one or more sub-pages bounded by BOTH
    // `max_page_rows_` and the updated `target_page_bytes_` (`min = 1` row).
    std::vector<SerializedSubPage> sub_pages;
    SerializedSubPage cur;
    cur.start_row = p.start_row;

    const DataChunk& src = *p.resident_chunk;
    for (uint32_t r = 0; r < p.row_count; ++r) {
      if (Status st =
              child_layout_->SerializeChunkRow(src, r, &row_serialize_scratch_);
          !st.ok()) {
        return st;
      }

      AppendLengthPrefixedRow(row_serialize_scratch_, &cur.buf);
      ++cur.row_count;

      if (cur.row_count >= max_page_rows_ ||
          cur.buf.size() >= target_page_bytes_) {
        const uint64_t next_start = cur.start_row + cur.row_count;
        sub_pages.push_back(std::move(cur));
        cur = SerializedSubPage{};
        cur.start_row = next_start;
      }
    }
    if (cur.row_count > 0) {
      sub_pages.push_back(std::move(cur));
    }

    // ZERO DOUBLE-BILL INVARIANT: destroy `p.resident_chunk` and release its
    // tracked bytes strictly BEFORE creating the replacement
    // `SpillBlockHandle`s.
    p.resident_chunk.reset();
    if (tracker_ != nullptr && p.resident_tracked_bytes > 0) {
      tracker_->Release(p.resident_tracked_bytes);
    }
    p.resident_tracked_bytes = 0;

    for (SerializedSubPage& sub : sub_pages) {
      new_max_rows = std::max(new_max_rows, sub.row_count);
      if (Status st = CreateSpilledBlockPage(sub.start_row, sub.row_count,
                                             std::move(sub.buf), spill_engine,
                                             &spilled_pages);
          !st.ok()) {
        return st;
      }
    }
  }

  pages_ = std::move(spilled_pages);
  max_page_rows_observed_ = new_max_rows;
  active_page_start_row_ = total_rows_;
  active_spill_buf_.clear();
  active_spill_rows_ = 0;
  spilled_ = true;
  return Status::Ok();
}

Status WindowPartitionStore::AppendRow(const DataChunk& input, size_t row_idx) {
  if (!spilled_) {
    EnsureActiveChunkInitialized();

    // O(1) incremental byte estimate (avoids O(R^2) `EstimateChunkMemoryBytes`
    // re-scans and avoids charging full unpopulated vector capacity per row).
    AppendChunkRows(&active_chunk_, input, row_idx, 1);
    const uint64_t row_bytes =
        static_cast<uint64_t>(child_layout_->row_width()) +
        EstimateChunkSlicePayloadBytes(input, row_idx, 1);
    active_row_bytes_ += row_bytes;
    ++total_rows_;
    ++rows_since_sync_;

    if (active_chunk_.size() >= active_chunk_.capacity() ||
        active_chunk_.size() >= max_page_rows_ ||
        active_row_bytes_ >= target_page_bytes_) {
      SealActiveResidentChunk();
    } else if (rows_since_sync_ >= kActiveSyncRowStride) {
      SyncActiveChunkTrackedBytes();
      rows_since_sync_ = 0;
    }

    if (!spill_dir_.empty() && tracker_ != nullptr && tracker_->ShouldSpill()) {
      return TransitionToSpilled();
    }
    return Status::Ok();
  }

  // Spilled ingestion path: serialize directly into the active page buffer
  // without round-tripping through an intermediate `DataChunk`.
  if (Status st = child_layout_->SerializeChunkRow(input, row_idx,
                                                   &row_serialize_scratch_);
      !st.ok()) {
    return st;
  }

  AppendLengthPrefixedRow(row_serialize_scratch_, &active_spill_buf_);
  ++active_spill_rows_;
  ++total_rows_;

  if (active_spill_rows_ >= max_page_rows_ ||
      active_spill_buf_.size() >= target_page_bytes_) {
    return FlushActiveSpillPage();
  }
  return Status::Ok();
}

Status WindowPartitionStore::FinishIngestion() {
  if (!spilled_) {
    if (active_chunk_.size() > 0) {
      SealActiveResidentChunk();
    } else if (active_tracked_bytes_ > 0 || active_chunk_.capacity() > 0) {
      active_chunk_.Clear();
      if (tracker_ != nullptr && active_tracked_bytes_ > 0) {
        tracker_->Release(active_tracked_bytes_);
      }
      active_tracked_bytes_ = 0;
    }

    if (!spill_dir_.empty() && tracker_ != nullptr && tracker_->ShouldSpill()) {
      if (Status st = TransitionToSpilled(); !st.ok()) {
        return st;
      }
    }
  } else {
    if (active_spill_rows_ > 0) {
      if (Status st = FlushActiveSpillPage(); !st.ok()) {
        return st;
      }
    }
    active_spill_buf_.clear();
    active_spill_buf_.shrink_to_fit();
  }

  // Ensure `spill=` telemetry is always recorded when spill mode was entered
  // (e.g., when resident pages shrank below `work_mem` after freeing chunk
  // slack during `TransitionToSpilled()`).
  if (spilled_ && tracker_ != nullptr && tracker_->SpilledBytesDisk() == 0 &&
      !pages_.empty() && pages_[0].block) {
    SpillEngine* spill_engine = spill_engine_resolver_();
    if (spill_engine != nullptr) {
      if (Status st = spill_engine->EvictBlock(pages_[0].block.id());
          !st.ok()) {
        return st;
      }
    }
  }

  return Status::Ok();
}

void WindowPartitionStore::NotifyAuxSwitch() noexcept {
  if (aux_switch_hook_) {
    aux_switch_hook_();
  }
}

void WindowPartitionStore::ReleaseSlot(PinSlot slot) noexcept {
  DecodedSlot& ds = slots_[static_cast<size_t>(slot)];
  if (!ds.valid && ds.tracked_bytes == 0) {
    return;
  }

  ds.chunk.Clear();
  if (tracker_ != nullptr && ds.tracked_bytes > 0) {
    tracker_->Release(ds.tracked_bytes);
  }
  ds.tracked_bytes = 0;
  ds.valid = false;
  ds.page_idx = std::numeric_limits<uint32_t>::max();
}

void WindowPartitionStore::ReleaseDecodedSlots() noexcept {
  NotifyAuxSwitch();
  ReleaseSlot(PinSlot::AUX);
  ReleaseSlot(PinSlot::PRIMARY);
}

Result<const DataChunk*> WindowPartitionStore::LoadPage(uint32_t page_idx,
                                                        PinSlot slot) {
  if (page_idx >= pages_.size()) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "WindowPartitionStore::LoadPage: page {} out of "
                          "range ({})",
                          page_idx, pages_.size());
  }

  const WindowPageMeta& meta = pages_[page_idx];

  // 1. In-memory resident fast path: zero copy, zero lock, zero serialization.
  if (!meta.block) {
    if (!meta.resident_chunk.has_value()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "WindowPartitionStore::LoadPage: empty page backing");
    }
    return &(*meta.resident_chunk);
  }

  const size_t s = static_cast<size_t>(slot);

  // 2. Same-slot hit.
  if (slots_[s].valid && slots_[s].page_idx == page_idx) {
    return &slots_[s].chunk;
  }

  // 3. Cross-slot hit (zero I/O):
  //    - `AUX` reuses `PRIMARY` directly without disturbing `AUX`.
  //    - `PRIMARY` steals `AUX` after notifying `aux_switch_hook_`.
  if (slot == PinSlot::AUX && slots_[0].valid &&
      slots_[0].page_idx == page_idx) {
    return &slots_[0].chunk;
  }
  if (slot == PinSlot::PRIMARY && slots_[1].valid &&
      slots_[1].page_idx == page_idx) {
    NotifyAuxSwitch();
    ReleaseSlot(PinSlot::PRIMARY);
    slots_[0] = std::move(slots_[1]);
    slots_[1] = DecodedSlot{};
    return &slots_[0].chunk;
  }

  // 4. Miss: notify hook (for `AUX`) and release previous decoded chunk
  //    strictly BEFORE pinning the incoming block from `SpillEngine` so
  //    old decoded RAM and incoming raw block bytes never overlap.
  if (slot == PinSlot::AUX) {
    NotifyAuxSwitch();
  }
  ReleaseSlot(slot);

  SpillEngine* spill_engine = spill_engine_resolver_();
  if (spill_engine == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "WindowPartitionStore::LoadPage: missing SpillEngine");
  }

  auto pin_res = spill_engine->PinBlock(meta.block.id());
  if (!pin_res.ok()) {
    return pin_res.status();
  }
  PinnedBlockGuard guard = std::move(pin_res).value();

  DecodedSlot& ds = slots_[s];
  // Allocate exact `meta.row_count` capacity (never `kStandardVectorSize`) so
  // small/wide spilled pages stay tightly bounded in RAM.
  ds.chunk.Initialize(*child_types_, meta.row_count);

  const std::span<const uint8_t> raw = guard.data();
  const size_t col_count = child_layout_->column_count();
  size_t pos = 0;
  uint32_t loaded = 0;

  while (loaded < meta.row_count) {
    if (pos + sizeof(uint32_t) > raw.size()) {
      ds.chunk.Clear();
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "WindowPartitionStore::LoadPage: truncated row length on page {}",
          page_idx);
    }

    uint32_t row_len = 0;
    std::memcpy(&row_len, raw.data() + pos, sizeof(uint32_t));
    pos += sizeof(uint32_t);

    if (pos + row_len > raw.size()) {
      ds.chunk.Clear();
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "WindowPartitionStore::LoadPage: truncated row payload on page {}",
          page_idx);
    }

    const std::string_view sv(reinterpret_cast<const char*>(raw.data() + pos),
                              row_len);
    pos += row_len;

    if (Status st = child_layout_->DeserializeRowToChunk(sv, 0, col_count,
                                                         &ds.chunk, loaded);
        !st.ok()) {
      ds.chunk.Clear();
      return st;
    }
    ++loaded;
  }

  if (pos != raw.size()) {
    ds.chunk.Clear();
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "WindowPartitionStore::LoadPage: trailing bytes on page {} ({} vs {})",
        page_idx, pos, raw.size());
  }

  ds.chunk.SetCardinality(loaded);

  // Release the `SpillEngine` pin BEFORE reserving decoded chunk bytes so
  // `SpillEngine` can freely evict the raw block under tight `work_mem`.
  guard.Reset();

  ds.tracked_bytes = EstimateChunkMemoryBytes(ds.chunk);
  if (tracker_ != nullptr && ds.tracked_bytes > 0) {
    tracker_->Reserve(ds.tracked_bytes);
  }
  ds.valid = true;
  ds.page_idx = page_idx;
  return &ds.chunk;
}

uint32_t WindowPartitionStore::PageIndexForRow(uint64_t g_row) const noexcept {
  size_t lo = 0;
  size_t hi = pages_.size();
  while (lo + 1 < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (pages_[mid].start_row <= g_row) {
      lo = mid;
    } else {
      hi = mid;
    }
  }
  return static_cast<uint32_t>(lo);
}

void WindowPartitionStore::Reset() noexcept {
  ReleaseDecodedSlots();

  if (active_tracked_bytes_ > 0 || active_chunk_.capacity() > 0) {
    active_chunk_.Clear();
    if (tracker_ != nullptr && active_tracked_bytes_ > 0) {
      tracker_->Release(active_tracked_bytes_);
    }
    active_tracked_bytes_ = 0;
  }

  for (WindowPageMeta& p : pages_) {
    if (p.resident_chunk.has_value()) {
      p.resident_chunk.reset();
    }
    if (tracker_ != nullptr && p.resident_tracked_bytes > 0) {
      tracker_->Release(p.resident_tracked_bytes);
    }
    p.resident_tracked_bytes = 0;
    p.block.Reset();
  }
  pages_.clear();

  active_spill_buf_.clear();
  active_spill_rows_ = 0;
  active_page_start_row_ = 0;
  active_row_bytes_ = 0;
  rows_since_sync_ = 0;

  spilled_ = false;
  total_rows_ = 0;
  max_page_rows_observed_ = 0;

  crossing_peer_bounds_.clear();
  total_peer_groups_ = 0;
  global_non_null_begin_ = 0;
  global_non_null_end_ = 0;
}

// =============================================================================
// WindowPageSegmentTree
// =============================================================================

uint64_t WindowPageSegmentTree::EstimateFixedBytes(
    const AggregateExecSpec& spec, size_t page_count) noexcept {
  size_t leaf_base = 1;
  while (leaf_base < page_count) {
    leaf_base <<= 1;
  }
  const size_t align =
      std::max<size_t>(spec.func->state_align, alignof(std::max_align_t));
  const size_t stride = AlignUp(spec.func->state_size, align);
  const size_t total_nodes = 2 * leaf_base;
  return static_cast<uint64_t>(total_nodes * stride + align + total_nodes +
                               total_nodes * sizeof(uint64_t));
}

WindowPageSegmentTree::WindowPageSegmentTree(const AggregateExecSpec& spec,
                                             size_t page_count,
                                             OperatorMemoryPool* tracker)
    : spec_(spec), tracker_(tracker) {
  leaf_base_ = 1;
  while (leaf_base_ < page_count) {
    leaf_base_ <<= 1;
  }

  const size_t align =
      std::max<size_t>(spec_.func->state_align, alignof(std::max_align_t));
  stride_ = AlignUp(spec_.func->state_size, align);
  const size_t total_nodes = 2 * leaf_base_;
  const size_t total_bytes = total_nodes * stride_ + align;

  storage_.resize(total_bytes);
  populated_.assign(total_nodes, 0);
  node_dyn_bytes_.assign(total_nodes, 0);

  const uintptr_t addr = reinterpret_cast<uintptr_t>(storage_.data());
  const uintptr_t aligned = (addr + align - 1) & ~(align - 1);
  base_offset_ = static_cast<size_t>(aligned - addr);

  tracked_bytes_ = static_cast<uint64_t>(total_bytes + total_nodes +
                                         total_nodes * sizeof(uint64_t));
  if (tracker_ != nullptr) {
    tracker_->Reserve(tracked_bytes_);
  }
}

WindowPageSegmentTree::~WindowPageSegmentTree() noexcept {
  if (spec_.func != nullptr && spec_.func->destroy != nullptr) {
    for (size_t idx = 0; idx < populated_.size(); ++idx) {
      if (populated_[idx] != 0) {
        spec_.func->destroy(spec_, NodePtr(idx));
      }
    }
  }
  if (tracker_ != nullptr && tracked_bytes_ > 0) {
    tracker_->Release(tracked_bytes_);
  }
  tracked_bytes_ = 0;
}

Status WindowPageSegmentTree::UpdateLeaf(
    size_t page_idx, const std::vector<const Vector*>& arg_vecs,
    size_t vec_row) {
  const size_t idx = leaf_base_ + page_idx;
  uint8_t* ptr = NodePtr(idx);
  if (populated_[idx] == 0) {
    spec_.func->init(spec_, ptr);
    populated_[idx] = 1;
  }
  return spec_.func->update(spec_, arg_vecs, vec_row, ptr);
}

bool WindowPageSegmentTree::SyncLeafDynamicBytes(size_t page_idx,
                                                 uint64_t* shared_used,
                                                 uint64_t budget) noexcept {
  return SyncNodeDynamicBytes(leaf_base_ + page_idx, shared_used, budget);
}

Result<bool> WindowPageSegmentTree::Build(uint64_t* shared_used,
                                          uint64_t budget,
                                          const ExecContext* exec_ctx) {
  uint64_t visited_nodes = 0;
  for (size_t p = leaf_base_ - 1; p >= 1; --p) {
    if (exec_ctx != nullptr && (++visited_nodes & 4095u) == 0u) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    const size_t lc = 2 * p;
    const size_t rc = 2 * p + 1;
    if (populated_[lc] == 0 && populated_[rc] == 0) {
      continue;
    }

    uint8_t* dst = NodePtr(p);
    spec_.func->init(spec_, dst);
    populated_[p] = 1;

    if (populated_[lc] != 0) {
      if (Status st = spec_.func->combine(spec_, NodePtr(lc), dst); !st.ok()) {
        return st;
      }
    }
    if (populated_[rc] != 0) {
      if (Status st = spec_.func->combine(spec_, NodePtr(rc), dst); !st.ok()) {
        return st;
      }
    }

    if (!SyncNodeDynamicBytes(p, shared_used, budget)) {
      return false;
    }
  }
  return true;
}

Status WindowPageSegmentTree::CombineInterval(
    size_t l, size_t r, uint8_t* dst, std::vector<size_t>* left_nodes,
    std::vector<size_t>* right_nodes) const {
  if (l >= r) {
    return Status::Ok();
  }

  left_nodes->clear();
  right_nodes->clear();

  size_t L = leaf_base_ + l;
  size_t R = leaf_base_ + r;
  while (L < R) {
    if (L & 1U) {
      left_nodes->push_back(L++);
    }
    if (R & 1U) {
      right_nodes->push_back(--R);
    }
    L >>= 1;
    R >>= 1;
  }

  // Strictly left-to-right combine (`left_nodes` ascending, `right_nodes`
  // descending) so non-commutative aggregates (`STRING_AGG`, `ARRAY_AGG`)
  // produce bit-exact results.
  for (size_t idx : *left_nodes) {
    if (populated_[idx] != 0) {
      if (Status st = spec_.func->combine(spec_, NodePtr(idx), dst); !st.ok()) {
        return st;
      }
    }
  }

  for (size_t k = right_nodes->size(); k-- > 0;) {
    const size_t idx = (*right_nodes)[k];
    if (populated_[idx] != 0) {
      if (Status st = spec_.func->combine(spec_, NodePtr(idx), dst); !st.ok()) {
        return st;
      }
    }
  }

  return Status::Ok();
}

bool WindowPageSegmentTree::SyncNodeDynamicBytes(size_t idx,
                                                 uint64_t* shared_used,
                                                 uint64_t budget) noexcept {
  if (populated_[idx] == 0 || spec_.func == nullptr ||
      spec_.func->dynamic_bytes == nullptr) {
    return (*shared_used <= budget);
  }

  const uint64_t old_dyn = node_dyn_bytes_[idx];
  const uint64_t new_dyn = spec_.func->dynamic_bytes(spec_, NodePtr(idx));
  if (new_dyn >= old_dyn) {
    const uint64_t delta = new_dyn - old_dyn;
    if (tracker_ != nullptr && delta > 0) {
      tracker_->Reserve(delta);
    }
    tracked_bytes_ += delta;
    *shared_used += delta;
  } else {
    const uint64_t delta = old_dyn - new_dyn;
    if (tracker_ != nullptr && delta > 0) {
      tracker_->Release(delta);
    }
    tracked_bytes_ = (tracked_bytes_ >= delta) ? (tracked_bytes_ - delta) : 0;
    *shared_used = (*shared_used >= delta) ? (*shared_used - delta) : 0;
  }
  node_dyn_bytes_[idx] = new_dyn;
  return (*shared_used <= budget);
}

uint8_t* WindowPageSegmentTree::NodePtr(size_t idx) noexcept {
  return storage_.data() + base_offset_ + idx * stride_;
}

const uint8_t* WindowPageSegmentTree::NodePtr(size_t idx) const noexcept {
  return storage_.data() + base_offset_ + idx * stride_;
}

// =============================================================================
// Unified Frame & Expression Helpers
// =============================================================================

std::vector<LogicalType> ExtractExprTypes(
    const std::vector<std::unique_ptr<PhysicalExpr>>& exprs) {
  std::vector<LogicalType> types;
  types.reserve(exprs.size());
  for (const auto& e : exprs) {
    types.push_back(e != nullptr ? e->return_type
                                 : LogicalType{TypeId::SQL_NULL});
  }
  return types;
}

std::vector<LogicalType> ExtractOrderTypes(
    const std::vector<PhysicalOrderByItem>& items) {
  std::vector<LogicalType> types;
  types.reserve(items.size());
  for (const PhysicalOrderByItem& ob : items) {
    types.push_back(ob.expr != nullptr ? ob.expr->return_type
                                       : LogicalType{TypeId::SQL_NULL});
  }
  return types;
}

int32_t ComputeNtileBucket(uint64_t row_idx, uint64_t n,
                           int32_t num_buckets) noexcept {
  const uint64_t b = static_cast<uint64_t>(num_buckets);
  const uint64_t q = n / b;
  const uint64_t rem = n % b;
  const uint64_t big_rows = rem * (q + 1);
  if (row_idx < big_rows) {
    return static_cast<int32_t>(row_idx / (q + 1) + 1);
  }
  return static_cast<int32_t>(rem + (row_idx - big_rows) / q + 1);
}

FrameIntervals ApplyFrameExclude(uint64_t lo, uint64_t hi, uint64_t row_idx,
                                 uint64_t p_lo, uint64_t p_hi,
                                 WindowFrameExclude exclude) noexcept {
  FrameIntervals out;
  if (lo >= hi) {
    return out;
  }

  switch (exclude) {
    case WindowFrameExclude::NO_OTHERS:
      out.Push(lo, hi);
      return out;

    case WindowFrameExclude::CURRENT_ROW:
      out.Push(lo, std::min(hi, row_idx));
      out.Push(std::max(lo, row_idx + 1), hi);
      return out;

    case WindowFrameExclude::GROUP:
      out.Push(lo, std::min(hi, p_lo));
      out.Push(std::max(lo, p_hi), hi);
      return out;

    case WindowFrameExclude::TIES:
      // Exclude all peers of `row_idx` except `row_idx` itself (preserving
      // `row_idx` only when it fell inside `[lo, hi)`).
      out.Push(lo, std::min(hi, p_lo));
      if (lo <= row_idx && row_idx < hi) {
        out.Push(row_idx, row_idx + 1);
      }
      out.Push(std::max(lo, p_hi), hi);
      return out;
  }
  return out;
}

Status ValidateRangeOffsetValue(const Value& off) {
  if (off.IsNull()) {
    return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                         "frame offset must not be null");
  }
  switch (off.Type().id) {
    case TypeId::INT4:
      if (off.GetInt4() < 0) {
        return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                             "frame offset must not be negative");
      }
      return Status::Ok();
    case TypeId::INT8:
      if (off.GetInt8() < 0) {
        return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                             "frame offset must not be negative");
      }
      return Status::Ok();
    case TypeId::FLOAT8: {
      const double d = off.GetFloat8();
      if (std::isnan(d) || d < 0.0) {
        return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                             "frame offset must not be negative or NaN");
      }
      return Status::Ok();
    }
    case TypeId::NUMERIC:
      if (off.GetNumeric() < 0) {
        return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                             "frame offset must not be negative");
      }
      return Status::Ok();
    case TypeId::INTERVAL:
      if (ComparePgInterval(off.GetInterval(), PgInterval{0, 0, 0}) < 0) {
        return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                             "frame offset must not be negative");
      }
      return Status::Ok();
    default:
      return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                           "unsupported RANGE frame offset type");
  }
}

Result<uint64_t> FindRangeOffsetBound(const FrameLookupContext& ctx,
                                      uint32_t local_r, bool is_start,
                                      bool is_following, const Value& off_val) {
  // Always validate offset BEFORE the NULL-order-key early return so PG
  // SQLSTATE `22013` triggers consistently even on NULL order keys.
  if (Status st = ValidateRangeOffsetValue(off_val); !st.ok()) {
    return st;
  }

  // PostgreSQL NULL Isolation Rule: when the current row's sort key is NULL,
  // offset bounds stay strictly on the NULL peer group.
  const Vector& cur_ord0 = (*ctx.cur_order_vecs)[0];
  if (cur_ord0.IsNull(local_r)) {
    return is_start ? ctx.cur_peer_lo[local_r] : ctx.cur_peer_hi[local_r];
  }

  const PhysicalOrderByItem& ob = (*ctx.order_by)[0];
  const bool is_desc = ob.is_desc;
  const bool add_offset = (is_desc != is_following);
  const LogicalType ord_type = ctx.order_layout->types()[0];
  const LogicalType off_type = off_val.Type();
  const Value cur_v = cur_ord0.GetValue(local_r);

  const WindowPartitionStore& store = *ctx.store;
  const uint64_t nn_lo = store.global_non_null_begin();
  const uint64_t nn_hi = store.global_non_null_end();
  if (nn_lo >= nn_hi) {
    return nn_lo;
  }

  auto clamp_inf = [&](bool plus_inf) -> uint64_t {
    if (!is_desc) {
      return plus_inf ? nn_hi : nn_lo;
    }
    return plus_inf ? nn_lo : nn_hi;
  };

  // Two-level O(log P) page-fence binary search followed by at most ONE single
  // page-internal binary search.
  auto search_pages_with = [&](auto&& cmp_val_to_target) -> Result<uint64_t> {
    auto should_advance = [&](int c) noexcept -> bool {
      return is_desc ? (is_start ? (c > 0) : (c >= 0))
                     : (is_start ? (c < 0) : (c <= 0));
    };

    const size_t p_nn_lo = store.PageIndexForRow(nn_lo);
    const size_t p_nn_hi =
        static_cast<size_t>(store.PageIndexForRow(nn_hi - 1)) + 1;

    size_t lo_p = p_nn_lo;
    size_t hi_p = p_nn_hi;
    while (lo_p < hi_p) {
      const size_t mid_p = lo_p + (hi_p - lo_p) / 2;
      const int c =
          cmp_val_to_target(store.page(mid_p).last_non_null_range_val);
      if (should_advance(c)) {
        lo_p = mid_p + 1;
      } else {
        hi_p = mid_p;
      }
    }

    if (lo_p >= p_nn_hi) {
      return nn_hi;
    }

    const WindowPageMeta& pm = store.page(lo_p);
    if (!should_advance(cmp_val_to_target(pm.first_non_null_range_val))) {
      return pm.non_null_begin;
    }

    auto vec_res = ctx.get_order0_vec(static_cast<uint32_t>(lo_p));
    if (!vec_res.ok()) {
      return vec_res.status();
    }
    const Vector* ord_vec_ptr = vec_res.value();

    uint32_t local_lo = static_cast<uint32_t>(pm.non_null_begin - pm.start_row);
    uint32_t local_hi = static_cast<uint32_t>(pm.non_null_end - pm.start_row);
    while (local_lo < local_hi) {
      const uint32_t mid = local_lo + (local_hi - local_lo) / 2;
      const int c = cmp_val_to_target(ord_vec_ptr->GetValue(mid));
      if (should_advance(c)) {
        local_lo = mid + 1;
      } else {
        local_hi = mid;
      }
    }
    return pm.start_row + local_lo;
  };

  // 1. FLOAT8 (either order key or offset is FLOAT8).
  if (ord_type.id == TypeId::FLOAT8 || off_type.id == TypeId::FLOAT8) {
    const double cur_d = NumericToDouble(cur_v);
    const double off_d = NumericToDouble(off_val);

    if (std::isnan(cur_d)) {
      return is_start ? ctx.cur_peer_lo[local_r] : ctx.cur_peer_hi[local_r];
    }

    double target = 0.0;
    if (std::isinf(cur_d) && std::isinf(off_d)) {
      if ((cur_d > 0.0 && !add_offset) || (cur_d < 0.0 && add_offset)) {
        return clamp_inf(add_offset);
      }
      target = cur_d;
    } else {
      target = add_offset ? (cur_d + off_d) : (cur_d - off_d);
    }

    return search_pages_with([&](const Value& jv) -> int {
      const double v = NumericToDouble(jv);
      // PG total order places NaN strictly greater than +Infinity.
      if (std::isnan(v)) {
        return 1;
      }
      if (v < target)
        return -1;
      if (v > target)
        return 1;
      return 0;
    });
  }

  // 2. Exact Integer / NUMERIC (`INT4`, `INT8`, `NUMERIC`).
  if (ord_type.id == TypeId::INT4 || ord_type.id == TypeId::INT8 ||
      ord_type.id == TypeId::NUMERIC) {
    const uint8_t target_scale =
        std::max<uint8_t>(ord_type.id == TypeId::NUMERIC ? ord_type.scale : 0,
                          off_type.id == TypeId::NUMERIC ? off_type.scale : 0);

    Int128 cur_s = 0;
    Int128 off_s = 0;
    Int128 target_s = 0;
    const bool exact_ok =
        NumericToScaledInt128(cur_v, target_scale, &cur_s) &&
        NumericToScaledInt128(off_val, target_scale, &off_s) &&
        (add_offset ? !__builtin_add_overflow(cur_s, off_s, &target_s)
                    : !__builtin_sub_overflow(cur_s, off_s, &target_s));

    if (exact_ok) {
      return search_pages_with([&](const Value& jv) -> int {
        Int128 js = 0;
        if (!NumericToScaledInt128(jv, target_scale, &js)) {
          const long double jd = static_cast<long double>(NumericToDouble(jv));
          const long double td = static_cast<long double>(target_s) /
                                 Pow10LongDouble(target_scale);
          return (jd < td) ? -1 : ((jd > td) ? 1 : 0);
        }
        if (js < target_s)
          return -1;
        if (js > target_s)
          return 1;
        return 0;
      });
    }

    const long double cur_ld = static_cast<long double>(NumericToDouble(cur_v));
    const long double off_ld =
        static_cast<long double>(NumericToDouble(off_val));
    const long double target_ld =
        add_offset ? (cur_ld + off_ld) : (cur_ld - off_ld);
    if (std::isinf(target_ld)) {
      return clamp_inf(target_ld > 0.0L);
    }
    return search_pages_with([&](const Value& jv) -> int {
      const long double jd = static_cast<long double>(NumericToDouble(jv));
      if (jd < target_ld)
        return -1;
      if (jd > target_ld)
        return 1;
      return 0;
    });
  }

  // 3. DATE +/- INT4/INT8 (days) or DATE +/- INTERVAL (TIMESTAMP promotion).
  if (ord_type.id == TypeId::DATE) {
    const int64_t cur_days = static_cast<int64_t>(cur_v.GetDate());
    if (off_type.id == TypeId::INT4 || off_type.id == TypeId::INT8) {
      const int64_t off_days = (off_type.id == TypeId::INT4)
                                   ? static_cast<int64_t>(off_val.GetInt4())
                                   : off_val.GetInt8();
      const Int128 target_days =
          add_offset ? (static_cast<Int128>(cur_days) + off_days)
                     : (static_cast<Int128>(cur_days) - off_days);
      return search_pages_with([&](const Value& jv) -> int {
        const Int128 jd = static_cast<Int128>(jv.GetDate());
        if (jd < target_days)
          return -1;
        if (jd > target_days)
          return 1;
        return 0;
      });
    }

    PgInterval iv = off_val.GetInterval();
    if (!add_offset) {
      auto neg = datetime_utils::NegateInterval(iv);
      if (!neg.ok()) {
        return clamp_inf(false);
      }
      iv = neg.value();
    }
    const int64_t cur_ts = cur_days * kUsecsPerDay;
    auto shifted = datetime_utils::AddIntervalToTimestamp(cur_ts, iv);
    if (!shifted.ok()) {
      return clamp_inf(add_offset);
    }
    const int64_t target_ts = shifted.value();
    return search_pages_with([&](const Value& jv) -> int {
      const int64_t j_ts = static_cast<int64_t>(jv.GetDate()) * kUsecsPerDay;
      if (j_ts < target_ts)
        return -1;
      if (j_ts > target_ts)
        return 1;
      return 0;
    });
  }

  // 4. TIMESTAMP / TIMESTAMPTZ +/- INTERVAL.
  if (ord_type.id == TypeId::TIMESTAMP || ord_type.id == TypeId::TIMESTAMPTZ) {
    PgInterval iv = off_val.GetInterval();
    if (!add_offset) {
      auto neg = datetime_utils::NegateInterval(iv);
      if (!neg.ok()) {
        return clamp_inf(false);
      }
      iv = neg.value();
    }

    const int64_t cur_us = (ord_type.id == TypeId::TIMESTAMP)
                               ? cur_v.GetTimestamp()
                               : cur_v.GetTimestampTz();
    const TimeZoneSpec* tz =
        (ctx.exec_ctx != nullptr) ? ctx.exec_ctx->TimeZone() : nullptr;
    auto shifted =
        (ord_type.id == TypeId::TIMESTAMP)
            ? datetime_utils::AddIntervalToTimestamp(cur_us, iv)
            : datetime_utils::AddIntervalToTimestampTz(cur_us, iv, tz);
    if (!shifted.ok()) {
      return clamp_inf(add_offset);
    }
    const int64_t target_us = shifted.value();
    return search_pages_with([&](const Value& jv) -> int {
      const int64_t j_us = (ord_type.id == TypeId::TIMESTAMP)
                               ? jv.GetTimestamp()
                               : jv.GetTimestampTz();
      if (j_us < target_us)
        return -1;
      if (j_us > target_us)
        return 1;
      return 0;
    });
  }

  // 5. INTERVAL +/- INTERVAL.
  if (ord_type.id == TypeId::INTERVAL) {
    const PgInterval cur_iv = cur_v.GetInterval();
    const PgInterval off_iv = off_val.GetInterval();
    auto shifted = add_offset ? datetime_utils::AddIntervals(cur_iv, off_iv)
                              : datetime_utils::SubIntervals(cur_iv, off_iv);
    if (!shifted.ok()) {
      return clamp_inf(add_offset);
    }
    const PgInterval target_iv = shifted.value();
    return search_pages_with([&](const Value& jv) -> int {
      return ComparePgInterval(jv.GetInterval(), target_iv);
    });
  }

  return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                       "unsupported RANGE frame order type");
}

Result<std::pair<uint64_t, uint64_t>> ComputeFrameBounds(
    const FrameLookupContext& ctx, uint32_t local_r,
    const PhysicalWindowFrame& frame, const Vector* start_off_vec,
    const Vector* end_off_vec) {
  const WindowPartitionStore& store = *ctx.store;
  const uint64_t n = store.total_rows();
  const uint64_t g_row = store.page(ctx.cur_page_idx).start_row + local_r;
  uint64_t lo = 0;
  uint64_t hi = n;

  // Reads a non-NULL, non-negative `INT4` or `INT8` frame offset for `ROWS` /
  // `GROUPS` modes, raising SQLSTATE `22013` on violation.
  auto read_int_offset = [&](const Vector* vec) -> Result<uint64_t> {
    if (vec == nullptr || vec->IsNull(local_r)) {
      return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                           "frame offset must not be null");
    }
    const int64_t v = (vec->type().id == TypeId::INT4)
                          ? static_cast<int64_t>(vec->GetInt4(local_r))
                          : vec->GetInt8(local_r);
    if (v < 0) {
      return Status::Error(SqlState::INVALID_PRECEDING_OR_FOLLOWING_SIZE,
                           "frame offset must not be negative");
    }
    return static_cast<uint64_t>(v);
  };

  if (frame.mode == WindowFrameMode::ROWS) {
    switch (frame.start.kind) {
      case WindowFrameBoundKind::UNBOUNDED_PRECEDING:
        lo = 0;
        break;
      case WindowFrameBoundKind::CURRENT_ROW:
        lo = g_row;
        break;
      case WindowFrameBoundKind::OFFSET_PRECEDING: {
        auto off_res = read_int_offset(start_off_vec);
        if (!off_res.ok())
          return off_res.status();
        lo = (off_res.value() > g_row) ? 0 : (g_row - off_res.value());
        break;
      }
      case WindowFrameBoundKind::OFFSET_FOLLOWING: {
        auto off_res = read_int_offset(start_off_vec);
        if (!off_res.ok())
          return off_res.status();
        lo = (off_res.value() >= n - g_row) ? n : (g_row + off_res.value());
        break;
      }
      case WindowFrameBoundKind::UNBOUNDED_FOLLOWING:
        lo = n;
        break;
    }

    switch (frame.end.kind) {
      case WindowFrameBoundKind::UNBOUNDED_FOLLOWING:
        hi = n;
        break;
      case WindowFrameBoundKind::CURRENT_ROW:
        hi = g_row + 1;
        break;
      case WindowFrameBoundKind::OFFSET_PRECEDING: {
        auto off_res = read_int_offset(end_off_vec);
        if (!off_res.ok())
          return off_res.status();
        hi = (off_res.value() > g_row) ? 0 : (g_row - off_res.value() + 1);
        break;
      }
      case WindowFrameBoundKind::OFFSET_FOLLOWING: {
        auto off_res = read_int_offset(end_off_vec);
        if (!off_res.ok())
          return off_res.status();
        hi = (off_res.value() >= n - 1 - g_row) ? n
                                                : (g_row + off_res.value() + 1);
        break;
      }
      case WindowFrameBoundKind::UNBOUNDED_PRECEDING:
        hi = 0;
        break;
    }
  } else if (frame.mode == WindowFrameMode::GROUPS) {
    const uint64_t g = ctx.cur_peer_group[local_r];
    const uint64_t num_groups = store.total_peer_groups();

    switch (frame.start.kind) {
      case WindowFrameBoundKind::UNBOUNDED_PRECEDING:
        lo = 0;
        break;
      case WindowFrameBoundKind::CURRENT_ROW:
        lo = ctx.cur_peer_lo[local_r];
        break;
      case WindowFrameBoundKind::OFFSET_PRECEDING: {
        auto off_res = read_int_offset(start_off_vec);
        if (!off_res.ok())
          return off_res.status();
        const uint64_t tg = (off_res.value() > g) ? 0 : (g - off_res.value());
        auto sp_res = ctx.find_peer_group(tg);
        if (!sp_res.ok())
          return sp_res.status();
        lo = sp_res.value().lo;
        break;
      }
      case WindowFrameBoundKind::OFFSET_FOLLOWING: {
        auto off_res = read_int_offset(start_off_vec);
        if (!off_res.ok())
          return off_res.status();
        if (off_res.value() >= num_groups - g) {
          lo = n;
        } else {
          auto sp_res = ctx.find_peer_group(g + off_res.value());
          if (!sp_res.ok())
            return sp_res.status();
          lo = sp_res.value().lo;
        }
        break;
      }
      case WindowFrameBoundKind::UNBOUNDED_FOLLOWING:
        lo = n;
        break;
    }

    switch (frame.end.kind) {
      case WindowFrameBoundKind::UNBOUNDED_FOLLOWING:
        hi = n;
        break;
      case WindowFrameBoundKind::CURRENT_ROW:
        hi = ctx.cur_peer_hi[local_r];
        break;
      case WindowFrameBoundKind::OFFSET_PRECEDING: {
        auto off_res = read_int_offset(end_off_vec);
        if (!off_res.ok())
          return off_res.status();
        if (off_res.value() > g) {
          hi = 0;
        } else {
          auto sp_res = ctx.find_peer_group(g - off_res.value());
          if (!sp_res.ok())
            return sp_res.status();
          hi = sp_res.value().hi;
        }
        break;
      }
      case WindowFrameBoundKind::OFFSET_FOLLOWING: {
        auto off_res = read_int_offset(end_off_vec);
        if (!off_res.ok())
          return off_res.status();
        if (off_res.value() >= num_groups - 1 - g) {
          hi = n;
        } else {
          auto sp_res = ctx.find_peer_group(g + off_res.value());
          if (!sp_res.ok())
            return sp_res.status();
          hi = sp_res.value().hi;
        }
        break;
      }
      case WindowFrameBoundKind::UNBOUNDED_PRECEDING:
        hi = 0;
        break;
    }
  } else {
    // `RANGE` mode.
    switch (frame.start.kind) {
      case WindowFrameBoundKind::UNBOUNDED_PRECEDING:
        lo = 0;
        break;
      case WindowFrameBoundKind::CURRENT_ROW:
        lo = ctx.cur_peer_lo[local_r];
        break;
      case WindowFrameBoundKind::OFFSET_PRECEDING:
      case WindowFrameBoundKind::OFFSET_FOLLOWING: {
        const Value off_v = (start_off_vec != nullptr)
                                ? start_off_vec->GetValue(local_r)
                                : Value::Null(TypeId::SQL_NULL);
        auto b_res = FindRangeOffsetBound(
            ctx, local_r, /*is_start=*/true,
            frame.start.kind == WindowFrameBoundKind::OFFSET_FOLLOWING, off_v);
        if (!b_res.ok())
          return b_res.status();
        lo = b_res.value();
        break;
      }
      case WindowFrameBoundKind::UNBOUNDED_FOLLOWING:
        lo = n;
        break;
    }

    switch (frame.end.kind) {
      case WindowFrameBoundKind::UNBOUNDED_FOLLOWING:
        hi = n;
        break;
      case WindowFrameBoundKind::CURRENT_ROW:
        hi = ctx.cur_peer_hi[local_r];
        break;
      case WindowFrameBoundKind::OFFSET_PRECEDING:
      case WindowFrameBoundKind::OFFSET_FOLLOWING: {
        const Value off_v = (end_off_vec != nullptr)
                                ? end_off_vec->GetValue(local_r)
                                : Value::Null(TypeId::SQL_NULL);
        auto b_res = FindRangeOffsetBound(
            ctx, local_r, /*is_start=*/false,
            frame.end.kind == WindowFrameBoundKind::OFFSET_FOLLOWING, off_v);
        if (!b_res.ok())
          return b_res.status();
        hi = b_res.value();
        break;
      }
      case WindowFrameBoundKind::UNBOUNDED_PRECEDING:
        hi = 0;
        break;
    }
  }

  if (lo > hi) {
    hi = lo;
  }
  return std::pair<uint64_t, uint64_t>{lo, hi};
}

}  // namespace rocksql::window_detail
