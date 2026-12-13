#pragma once

// =============================================================================
// execution/operators/window_internal.hpp — Private Unified Window Internals
// =============================================================================
//
// STRICTLY PRIVATE to `src/execution/operators/window*.cpp` (enforced by
// compile-firewall Rule 2s in `scripts/check_layer_deps.py`).
//
// Declares the single unified paged partition store (`WindowPartitionStore`
// over `SpillEngine`), the single bottom-up page segment tree
// (`WindowPageSegmentTree`), the 64-byte-aligned RAII `ScopedAggState`, and
// the single implementation of PostgreSQL `ROWS`/`GROUPS`/`RANGE` frame-bound
// and `EXCLUDE` helpers implemented in `window_frame.cpp`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "execution/exec_context.hpp"
#include "function/aggregate_function.hpp"
#include "planner/physical_expr.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "runtime/resource/spill_engine.hpp"
#include "runtime/vector/data_chunk.hpp"
#include "runtime/vector/tuple_data_collection.hpp"

namespace rocksql::window_detail {

inline constexpr size_t kCancelCheckStride = 1024;
inline constexpr uint64_t kMinWindowPageTargetBytes = 8ULL * 1024ULL;
inline constexpr uint64_t kDefaultUnlimitedPageTargetBytes = 256ULL * 1024ULL;
inline constexpr uint64_t kUnlimitedSummaryBudgetBytes =
    64ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kSlidingMaxPageRows = 256;

// Evaluation strategy assigned to each `BoundWindowExpr` during Pass 1.
enum class AggStrategy : uint8_t {
  NONE = 0,          // Non-aggregate window function
  WHOLE_PARTITION,   // O(N) Pass-1 whole-partition constant (`NO_OTHERS`)
  MONOTONIC_PREFIX,  // O(N) Pass-2 monotonic prefix cursor (`NO_OTHERS`)
  SLIDING_FRAME,     // General sliding frame (page segment tree + edge scans)
};

// Global half-open row span `[lo, hi)` for a peer group that crosses at least
// one page boundary (`O(P)` entries max).
struct CrossingPeerSpan {
  uint64_t lo = 0;
  uint64_t hi = 0;
};

// Half-open row interval `[lo, hi)` within a partition (`0 <= lo < hi <= N`).
struct RowInterval {
  uint64_t lo = 0;
  uint64_t hi = 0;
};

// Fixed-capacity small vector holding the 0..3 disjoint, strictly left-to-right
// contiguous intervals produced by applying `WindowFrameExclude` to `[lo, hi)`.
struct FrameIntervals {
  RowInterval items[3];
  size_t count = 0;

  void Push(uint64_t a, uint64_t b) noexcept {
    if (a < b && count < 3) {
      items[count++] = RowInterval{a, b};
    }
  }
};

// -----------------------------------------------------------------------------
// ScopedAggState — Single 64-Byte-Aligned RAII Aggregate Accumulator
// -----------------------------------------------------------------------------

class ScopedAggState {
 public:
  explicit ScopedAggState(AggregateExecSpec spec);
  ~ScopedAggState() noexcept;

  ScopedAggState(const ScopedAggState&) = delete;
  ScopedAggState& operator=(const ScopedAggState&) = delete;

  [[nodiscard]] const AggregateExecSpec& spec() const noexcept { return spec_; }
  [[nodiscard]] uint8_t* Ptr() noexcept { return ptr_; }
  [[nodiscard]] const uint8_t* Ptr() const noexcept { return ptr_; }

 private:
  AggregateExecSpec spec_;
  std::vector<uint8_t> buf_;
  uint8_t* ptr_ = nullptr;
};

// -----------------------------------------------------------------------------
// WindowPageMeta & WindowPartitionStore (over SpillEngine)
// -----------------------------------------------------------------------------

struct WindowPageMeta {
  uint64_t start_row = 0;  // Inclusive global partition row index
  uint32_t row_count = 0;  // 1 .. max_page_rows (<= 1024)
  uint64_t first_peer_group = 0;
  uint64_t last_peer_group = 0;

  // Single-column non-NULL `RANGE` fence metadata (valid iff
  // `non_null_end > non_null_begin`).
  uint64_t non_null_begin = 0;
  uint64_t non_null_end = 0;
  Value first_non_null_range_val;
  Value last_non_null_range_val;

  // Exactly one backing is populated once sealed:
  //   - In-memory fast path: `resident_chunk` holds decoded rows directly
  //     (zero serialization, zero disk I/O), tracked via `resident_tracked_bytes`.
  //   - Spilled path: `block` owns a `SpillBlockHandle` managed by
  //     `SpillEngine` (LRU eviction + compression governed by `tracker_`).
  std::optional<DataChunk> resident_chunk;
  uint64_t resident_tracked_bytes = 0;
  SpillBlockHandle block;
};

// Single-representation paged storage for one window partition.
//
// Lifetime & Memory Accounting Invariants:
//   - Resident `DataChunk`s, the active ingestion chunk, and the two spilled
//     decode slots (`PRIMARY` and `AUX`) are all accounted against `tracker_`.
//   - `TransitionToSpilled()` ALWAYS destroys `resident_chunk` and releases
//     `resident_tracked_bytes` strictly BEFORE calling `engine->CreateBlock(...)`
//     (zero double-bill spike).
//   - `LoadPage(p, slot)` ALWAYS invokes `aux_switch_hook_()` (when switching
//     `AUX`) and releases the previous slot chunk strictly BEFORE pinning the
//     incoming block from `SpillEngine`.
class WindowPartitionStore {
 public:
  enum class PinSlot : uint8_t { PRIMARY = 0, AUX = 1 };

  // Invoked strictly BEFORE `slots_[AUX]` is cleared, moved, or overwritten so
  // Pass 2 consumers drop any shallow `VectorBuffer` refs and invalidate cached
  // auxiliary page indices.
  using AuxSwitchHook = std::function<void()>;
  using SpillEngineResolver = std::function<SpillEngine*()>;

  WindowPartitionStore(const std::vector<LogicalType>& child_types,
                       const RowLayout& child_layout,
                       OperatorMemoryPool* tracker, const ExecContext* exec_ctx,
                       const std::string& spill_dir,
                       SpillEngineResolver spill_engine_resolver);
  ~WindowPartitionStore() noexcept;

  WindowPartitionStore(const WindowPartitionStore&) = delete;
  WindowPartitionStore& operator=(const WindowPartitionStore&) = delete;

  void SetAuxSwitchHook(AuxSwitchHook hook) noexcept {
    aux_switch_hook_ = std::move(hook);
  }

  // Starts ingestion for a fresh partition with the specified byte/row page
  // limits (`min = 1` row per page; no 64-row minimum floor).
  void BeginPartition(uint64_t target_page_bytes, uint32_t max_page_rows);

  // Appends one row from `input` at `row_idx`, cutting pages in O(1) and
  // transparently transitioning to `SpillEngine` blocks if
  // `!spill_dir_.empty() && tracker_->ShouldSpill()`.
  [[nodiscard]] Status AppendRow(const DataChunk& input, size_t row_idx);

  // Seals any trailing partial page and ensures spill telemetry consistency
  // when spill mode was entered.
  [[nodiscard]] Status FinishIngestion();

  // Returns a pointer to decoded page `page_idx` bound to `slot`:
  //   - In-memory resident pages return `&*resident_chunk` in O(1) zero-copy.
  //   - Spilled pages reuse same-page hits across `PRIMARY`/`AUX` with zero I/O,
  //     and pin + deserialize into an exact-capacity `DataChunk` on miss.
  [[nodiscard]] Result<const DataChunk*> LoadPage(uint32_t page_idx,
                                                  PinSlot slot);

  // Releases both spilled decode slots (`PRIMARY` and `AUX`) immediately.
  void ReleaseDecodedSlots() noexcept;

  // Releases all resident chunks, `SpillBlockHandle`s, decoded slots, and
  // partition metadata (guaranteed `0` retained tracked bytes).
  void Reset() noexcept;

  // Binary-searches `pages_` to locate the page containing global row `g_row`.
  [[nodiscard]] uint32_t PageIndexForRow(uint64_t g_row) const noexcept;

  [[nodiscard]] uint64_t total_rows() const noexcept { return total_rows_; }
  [[nodiscard]] size_t page_count() const noexcept { return pages_.size(); }
  [[nodiscard]] bool spilled() const noexcept { return spilled_; }
  [[nodiscard]] uint32_t max_page_rows_observed() const noexcept {
    return max_page_rows_observed_;
  }

  [[nodiscard]] const WindowPageMeta& page(size_t idx) const noexcept {
    return pages_[idx];
  }
  [[nodiscard]] WindowPageMeta& mutable_page(size_t idx) noexcept {
    return pages_[idx];
  }
  [[nodiscard]] const std::vector<WindowPageMeta>& pages() const noexcept {
    return pages_;
  }

  // Partition-level peer-group & single-column `RANGE` non-NULL metadata
  // populated by Pass 1 and queried in Pass 2.
  [[nodiscard]] std::unordered_map<uint64_t, CrossingPeerSpan>&
  crossing_peer_bounds() noexcept {
    return crossing_peer_bounds_;
  }
  [[nodiscard]] const std::unordered_map<uint64_t, CrossingPeerSpan>&
  crossing_peer_bounds() const noexcept {
    return crossing_peer_bounds_;
  }

  [[nodiscard]] uint64_t total_peer_groups() const noexcept {
    return total_peer_groups_;
  }
  void set_total_peer_groups(uint64_t g) noexcept { total_peer_groups_ = g; }

  [[nodiscard]] uint64_t global_non_null_begin() const noexcept {
    return global_non_null_begin_;
  }
  [[nodiscard]] uint64_t global_non_null_end() const noexcept {
    return global_non_null_end_;
  }
  void set_global_non_null_range(uint64_t begin, uint64_t end) noexcept {
    global_non_null_begin_ = begin;
    global_non_null_end_ = end;
  }

 private:
  struct DecodedSlot {
    bool valid = false;
    uint32_t page_idx = std::numeric_limits<uint32_t>::max();
    uint64_t tracked_bytes = 0;
    DataChunk chunk;
  };

  void EnsureActiveChunkInitialized();
  void SyncActiveChunkTrackedBytes() noexcept;
  void SealActiveResidentChunk();
  [[nodiscard]] Status FlushActiveSpillPage();
  [[nodiscard]] Status TransitionToSpilled();
  [[nodiscard]] Status CreateSpilledBlockPage(uint64_t start_row,
                                              uint32_t row_count,
                                              std::vector<uint8_t> block_buf,
                                              SpillEngine* spill_engine,
                                              std::vector<WindowPageMeta>* out);
  void ReleaseSlot(PinSlot slot) noexcept;
  void NotifyAuxSwitch() noexcept;

  const std::vector<LogicalType>* child_types_ = nullptr;
  const RowLayout* child_layout_ = nullptr;
  OperatorMemoryPool* tracker_ = nullptr;
  const ExecContext* exec_ctx_ = nullptr;
  std::string spill_dir_;
  SpillEngineResolver spill_engine_resolver_;
  AuxSwitchHook aux_switch_hook_;

  // Page-cutting parameters for the current partition.
  uint64_t target_page_bytes_ = kDefaultUnlimitedPageTargetBytes;
  uint32_t max_page_rows_ = static_cast<uint32_t>(kStandardVectorSize);
  size_t init_cap_ = kStandardVectorSize;
  bool spilled_ = false;
  uint64_t total_rows_ = 0;
  uint32_t max_page_rows_observed_ = 0;

  // In-memory ingestion staging buffer (dropped once `spilled_ == true`).
  DataChunk active_chunk_;
  uint64_t active_page_start_row_ = 0;
  uint64_t active_row_bytes_ = 0;
  uint64_t active_tracked_bytes_ = 0;
  uint32_t rows_since_sync_ = 0;

  // Spilled ingestion staging buffer (`[uint32_t row_len][row_bytes]...`).
  std::vector<uint8_t> active_spill_buf_;
  uint32_t active_spill_rows_ = 0;
  std::string row_serialize_scratch_;

  // Sealed pages (`0 .. P-1`) and at-most-2 spilled decode slots.
  std::vector<WindowPageMeta> pages_;
  DecodedSlot slots_[2];

  // Pass-1 partition metadata (cleared on `Reset()`).
  std::unordered_map<uint64_t, CrossingPeerSpan> crossing_peer_bounds_;
  uint64_t total_peer_groups_ = 0;
  uint64_t global_non_null_begin_ = 0;
  uint64_t global_non_null_end_ = 0;
};

// -----------------------------------------------------------------------------
// WindowPageSegmentTree — Unified Strict Left-to-Right Page Segment Tree
// -----------------------------------------------------------------------------

class WindowPageSegmentTree {
 public:
  [[nodiscard]] static uint64_t EstimateFixedBytes(
      const AggregateExecSpec& spec, size_t page_count) noexcept;

  WindowPageSegmentTree(const AggregateExecSpec& spec, size_t page_count,
                        OperatorMemoryPool* tracker);
  ~WindowPageSegmentTree() noexcept;

  WindowPageSegmentTree(const WindowPageSegmentTree&) = delete;
  WindowPageSegmentTree& operator=(const WindowPageSegmentTree&) = delete;

  [[nodiscard]] uint64_t tracked_bytes() const noexcept {
    return tracked_bytes_;
  }

  // Folds one row (`vec_row`) into page leaf `page_idx`.
  [[nodiscard]] Status UpdateLeaf(size_t page_idx,
                                  const std::vector<const Vector*>& arg_vecs,
                                  size_t vec_row);

  // Synchronizes `dynamic_bytes()` for page leaf `page_idx` into `tracker_`
  // and `*shared_used`, returning `false` if `*shared_used > budget`.
  [[nodiscard]] bool SyncLeafDynamicBytes(size_t page_idx,
                                          uint64_t* shared_used,
                                          uint64_t budget) noexcept;

  // Builds bottom-up internal nodes strictly left child (`2*p`) then right
  // child (`2*p + 1`). Returns `false` if dynamic bytes breach `budget`. When
  // `exec_ctx` is non-null, checks cooperative cancellation every 4,096 nodes.
  [[nodiscard]] Result<bool> Build(uint64_t* shared_used, uint64_t budget,
                                   const ExecContext* exec_ctx = nullptr);

  // Combines all populated page leaves in half-open `[l, r)` into `dst`
  // strictly left-to-right so non-commutative aggregates (`STRING_AGG`,
  // `ARRAY_AGG`) preserve exact row order.
  [[nodiscard]] Status CombineInterval(size_t l, size_t r, uint8_t* dst,
                                       std::vector<size_t>* left_nodes,
                                       std::vector<size_t>* right_nodes) const;

 private:
  [[nodiscard]] bool SyncNodeDynamicBytes(size_t idx, uint64_t* shared_used,
                                          uint64_t budget) noexcept;
  [[nodiscard]] uint8_t* NodePtr(size_t idx) noexcept;
  [[nodiscard]] const uint8_t* NodePtr(size_t idx) const noexcept;

  AggregateExecSpec spec_;
  OperatorMemoryPool* tracker_ = nullptr;
  size_t leaf_base_ = 1;
  size_t stride_ = 0;
  size_t base_offset_ = 0;
  uint64_t tracked_bytes_ = 0;
  std::vector<uint8_t> storage_;
  std::vector<uint8_t> populated_;
  std::vector<uint64_t> node_dyn_bytes_;
};

// -----------------------------------------------------------------------------
// Unified Frame & Expression Helpers (window_frame.cpp)
// -----------------------------------------------------------------------------

[[nodiscard]] std::vector<LogicalType> ExtractExprTypes(
    const std::vector<std::unique_ptr<PhysicalExpr>>& exprs);
[[nodiscard]] std::vector<LogicalType> ExtractOrderTypes(
    const std::vector<PhysicalOrderByItem>& items);

// Computes PostgreSQL 1-based `NTILE(num_buckets)` bucket index for `row_idx`
// inside a partition of `n` rows.
[[nodiscard]] int32_t ComputeNtileBucket(uint64_t row_idx, uint64_t n,
                                         int32_t num_buckets) noexcept;

// Applies PostgreSQL frame exclusion (`NO_OTHERS`, `CURRENT_ROW`, `GROUP`,
// `TIES`) to `[lo, hi)` for row `row_idx` with peer bounds `[p_lo, p_hi)`.
[[nodiscard]] FrameIntervals ApplyFrameExclude(
    uint64_t lo, uint64_t hi, uint64_t row_idx, uint64_t p_lo, uint64_t p_hi,
    WindowFrameExclude exclude) noexcept;

// Validates that a `RANGE` offset value is non-NULL, non-negative, and
// non-NaN, returning SQLSTATE `22013` on violation.
[[nodiscard]] Status ValidateRangeOffsetValue(const Value& off);

// Lightweight context passed into `FindRangeOffsetBound` and
// `ComputeFrameBounds` during Pass 2 evaluation of `cur_page_idx`.
struct FrameLookupContext {
  const WindowPartitionStore* store = nullptr;
  uint32_t cur_page_idx = 0;
  const std::vector<PhysicalOrderByItem>* order_by = nullptr;
  const RowLayout* order_layout = nullptr;
  const std::vector<Vector>* cur_order_vecs = nullptr;
  std::span<const uint64_t> cur_peer_group;
  std::span<const uint64_t> cur_peer_lo;
  std::span<const uint64_t> cur_peer_hi;
  const ExecContext* exec_ctx = nullptr;

  // Callback returning the evaluated `order_by[0]` vector for `page_idx`
  // (reusing `PRIMARY` for `cur_page_idx` or loading/caching via `AUX`).
  std::function<Result<const Vector*>(uint32_t page_idx)> get_order0_vec;

  // Callback resolving global `[lo, hi)` bounds for peer group `target_group`.
  std::function<Result<CrossingPeerSpan>(uint64_t target_group)>
      find_peer_group;
};

// Two-level O(log P) paged binary search for single-column `RANGE` offset
// bounds across all 5 SQL type families (`FLOAT8`, `INT4/INT8/NUMERIC`,
// `DATE`, `TIMESTAMP/TIMESTAMPTZ`, `INTERVAL`) with strict NULL isolation.
[[nodiscard]] Result<uint64_t> FindRangeOffsetBound(
    const FrameLookupContext& ctx, uint32_t local_r, bool is_start,
    bool is_following, const Value& off_val);

// Computes base half-open frame bounds `[lo, hi)` (before `EXCLUDE`) for row
// `local_r` on `ctx.cur_page_idx` across `ROWS`, `GROUPS`, and `RANGE` modes.
[[nodiscard]] Result<std::pair<uint64_t, uint64_t>> ComputeFrameBounds(
    const FrameLookupContext& ctx, uint32_t local_r,
    const PhysicalWindowFrame& frame, const Vector* start_off_vec,
    const Vector* end_off_vec);

}  // namespace rocksql::window_detail
