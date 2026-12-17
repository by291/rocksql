#pragma once

// =============================================================================
// common/types/str_tree.hpp — Reusable Flat-Array Sort-Tile-Recursive R-Tree
// =============================================================================
//
// Defines RockSQL's cache-friendly, pointer-free 2D STR-Tree kernel shared by
// persistent `.rtree` sidecar indexes (`src/spatial_index/`) and ephemeral
// in-memory `SPATIAL_JOIN` build tables:
//   - `StrTreeNode` / `StrTreeItem`: tightly packed 40-byte POD structures with
//     deterministic contiguous level layout (for every internal node at index
//     `i`, children occupy `[child_offset, child_offset + child_count)` strictly
//     below `i`, ensuring an acyclic DAG verifiable in O(N)).
//   - `StrTree`: bottom-up Leutenegger STR packing, validated zero-copy buffer
//     rehydration (`FromRawBuffers`), and iterative DFS `QueryBBox`.
//   - `StrTreeKnnCursor`: Best-First incremental KNN cursor yielding items in
//     strictly non-decreasing `BBoxMinDistSq` (`EUCLIDEAN_SQ`) or
//     `BBoxMinSphericalDistMeters` (`SPHERICAL_METERS`) order, with optional
//     `clip_bbox` window pruning.
//
// Dependency Invariant:
//   Depends ONLY on C++20 standard library headers, `common/base/status.hpp`,
//   and `common/types/geometry_types.hpp`.
// =============================================================================

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <queue>
#include <type_traits>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/geometry_types.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// STR-Tree Capacity & Layout Constants
// -----------------------------------------------------------------------------

inline constexpr uint16_t kDefaultStrTreeNodeCapacity = 16;
inline constexpr uint16_t kMinStrTreeNodeCapacity = 4;
inline constexpr uint16_t kMaxStrTreeNodeCapacity = 64;
inline constexpr uint32_t kStrTreeEmptyRoot = UINT32_MAX;
inline constexpr uint32_t kStrTreeLeafFlag = 1u << 31;
inline constexpr uint32_t kStrTreeCountMask = ~kStrTreeLeafFlag;

// -----------------------------------------------------------------------------
// 40-Byte POD Tree Structures
// -----------------------------------------------------------------------------

// 40-byte tightly packed internal or leaf R-Tree node.
struct StrTreeNode {
  BBox2D bbox{};                      // 32B union MBR of all descendants
  uint32_t child_offset = 0;          // Start index in `items_` or `nodes_`
  uint32_t child_count_and_leaf = 0;  // bit 31 = is_leaf; bits 0..30 = count

  [[nodiscard]] constexpr bool is_leaf() const noexcept {
    return (child_count_and_leaf & kStrTreeLeafFlag) != 0;
  }

  [[nodiscard]] constexpr uint32_t child_count() const noexcept {
    return child_count_and_leaf & kStrTreeCountMask;
  }

  constexpr bool operator==(const StrTreeNode&) const noexcept = default;
};
static_assert(sizeof(StrTreeNode) == 40);

// 40-byte leaf entry pairing an item's 2D MBR with an opaque dense ID
// (e.g., index into SpatialSegment's PK table or SPATIAL_JOIN build row).
struct StrTreeItem {
  BBox2D bbox{};
  uint64_t payload_id = 0;

  constexpr bool operator==(const StrTreeItem&) const noexcept = default;
};
static_assert(sizeof(StrTreeItem) == 40);

namespace detail {

[[nodiscard]] constexpr BBox2D EmptyStrTreeBBox() noexcept {
  const double inf = std::numeric_limits<double>::infinity();
  return BBox2D{inf, inf, -inf, -inf};
}

[[nodiscard]] inline bool IsValidFiniteBBox(const BBox2D& bbox) noexcept {
  return std::isfinite(bbox.min_x) && std::isfinite(bbox.min_y) &&
         std::isfinite(bbox.max_x) && std::isfinite(bbox.max_y) &&
         bbox.min_x <= bbox.max_x && bbox.min_y <= bbox.max_y;
}

}  // namespace detail

// -----------------------------------------------------------------------------
// Flat-Array STR-Tree
// -----------------------------------------------------------------------------

class StrTree {
 public:
  StrTree() noexcept = default;

  // Packs `items` bottom-up using Leutenegger Sort-Tile-Recursive clustering.
  // Rejects out-of-range `node_capacity` (`[4, 64]`), oversized item counts
  // (`> 2^30`), or non-finite/inverted bounding boxes with SQLSTATE `22023`.
  [[nodiscard]] static Result<StrTree> Build(
      std::vector<StrTreeItem> items,
      uint16_t node_capacity = kDefaultStrTreeNodeCapacity);

  // Reconstructs a `StrTree` from serialized raw buffers after enforcing full
  // structural safety invariants in O(N + M) time: valid `node_capacity`,
  // matching emptiness, finite/non-inverted MBRs, `1 <= child_count <=
  // node_capacity`, overflow-safe bounds, strictly lower internal child indices
  // (`child_offset + child_count <= i`), disjoint tree-partition in-degree
  // (`1` parent for every item and non-root node, `0` for root), and
  // parent/root MBR containment.
  [[nodiscard]] static Result<StrTree> FromRawBuffers(
      uint16_t node_capacity,
      std::vector<StrTreeNode> nodes,
      std::vector<StrTreeItem> items);

  [[nodiscard]] bool empty() const noexcept { return items_.empty(); }
  [[nodiscard]] size_t item_count() const noexcept { return items_.size(); }
  [[nodiscard]] size_t node_count() const noexcept { return nodes_.size(); }
  [[nodiscard]] uint16_t node_capacity() const noexcept {
    return node_capacity_;
  }
  [[nodiscard]] uint32_t root_index() const noexcept { return root_index_; }
  [[nodiscard]] const BBox2D& extent_bbox() const noexcept {
    return extent_bbox_;
  }
  [[nodiscard]] const std::vector<StrTreeNode>& nodes() const noexcept {
    return nodes_;
  }
  [[nodiscard]] const std::vector<StrTreeItem>& items() const noexcept {
    return items_;
  }

  [[nodiscard]] size_t EstimatedMemoryBytes() const noexcept {
    return nodes_.capacity() * sizeof(StrTreeNode) +
           items_.capacity() * sizeof(StrTreeItem);
  }

  // Iterative DFS window query emitting every `payload_id` whose item MBR
  // overlaps `query_bbox`. Supports both `void(uint64_t)` and early-stopping
  // `bool(uint64_t)` callbacks (returning `false` stops traversal cleanly).
  // When `nodes_visited != nullptr`, sets `*nodes_visited` to the number of
  // tree nodes popped and scanned.
  template <typename EmitFn>
  void QueryBBox(const BBox2D& query_bbox,
                 EmitFn&& emit_payload_id,
                 uint64_t* nodes_visited = nullptr) const {
    using ReturnT = std::invoke_result_t<EmitFn&, uint64_t>;
    static_assert(std::is_void_v<ReturnT> || std::is_convertible_v<ReturnT, bool>,
                  "QueryBBox callback must return void or bool");

    if (nodes_visited != nullptr) {
      *nodes_visited = 0;
    }

    // Reject empty trees and inverted/NaN query boxes before checking overlaps.
    if (empty() || !(query_bbox.min_x <= query_bbox.max_x &&
                     query_bbox.min_y <= query_bbox.max_y)) {
      return;
    }
    if (!BBoxOverlaps(nodes_[root_index_].bbox, query_bbox)) {
      return;
    }

    constexpr size_t kInlineStackCap = 64;
    std::array<uint32_t, kInlineStackCap> stack_buf{};
    size_t inline_top = 0;
    std::vector<uint32_t> overflow_stack;
    bool use_overflow = false;

    auto push_node = [&](uint32_t idx) {
      if (!use_overflow) {
        if (inline_top < kInlineStackCap) {
          stack_buf[inline_top++] = idx;
          return;
        }
        overflow_stack.reserve(kInlineStackCap * 2u);
        overflow_stack.assign(stack_buf.data(), stack_buf.data() + inline_top);
        use_overflow = true;
      }
      overflow_stack.push_back(idx);
    };

    auto has_nodes = [&]() noexcept -> bool {
      return use_overflow ? !overflow_stack.empty() : inline_top > 0u;
    };

    auto pop_node = [&]() noexcept -> uint32_t {
      if (use_overflow) {
        const uint32_t idx = overflow_stack.back();
        overflow_stack.pop_back();
        return idx;
      }
      return stack_buf[--inline_top];
    };

    push_node(root_index_);
    while (has_nodes()) {
      const uint32_t node_idx = pop_node();
      if (nodes_visited != nullptr) {
        ++(*nodes_visited);
      }

      const StrTreeNode& node = nodes_[node_idx];
      const uint32_t begin = node.child_offset;
      const uint32_t count = node.child_count();

      if (node.is_leaf()) {
        for (uint32_t k = 0; k < count; ++k) {
          const StrTreeItem& item = items_[begin + k];
          if (!BBoxOverlaps(item.bbox, query_bbox)) {
            continue;
          }
          if constexpr (std::is_void_v<ReturnT>) {
            emit_payload_id(item.payload_id);
          } else {
            if (!emit_payload_id(item.payload_id)) {
              return;
            }
          }
        }
      } else {
        // Push in reverse so the DFS pops children in left-to-right order.
        for (uint32_t k = count; k > 0; --k) {
          const uint32_t child_idx = begin + (k - 1u);
          if (BBoxOverlaps(nodes_[child_idx].bbox, query_bbox)) {
            push_node(child_idx);
          }
        }
      }
    }
  }

 private:
  uint16_t node_capacity_ = kDefaultStrTreeNodeCapacity;
  uint32_t root_index_ = kStrTreeEmptyRoot;
  BBox2D extent_bbox_ = detail::EmptyStrTreeBBox();
  std::vector<StrTreeNode> nodes_;
  std::vector<StrTreeItem> items_;
};

// -----------------------------------------------------------------------------
// Best-First Incremental KNN Cursor (Euclidean & Spherical)
// -----------------------------------------------------------------------------

// Distance metric used by `StrTreeKnnCursor` to order Best-First traversal.
enum class StrTreeDistanceMetric : uint8_t {
  EUCLIDEAN_SQ = 0,      // BBoxMinDistSq(query_bbox, target_bbox)
  SPHERICAL_METERS = 1,  // BBoxMinSphericalDistMeters(query_bbox, target_bbox)
};

class StrTreeKnnCursor {
 public:
  StrTreeKnnCursor(
      const StrTree* tree,
      BBox2D query_bbox,
      StrTreeDistanceMetric metric = StrTreeDistanceMetric::EUCLIDEAN_SQ,
      std::optional<BBox2D> clip_bbox = std::nullopt);

  // Advances to the next closest item in strictly non-decreasing lower-bound
  // distance order according to `metric_` (`BBoxMinDistSq` or
  // `BBoxMinSphericalDistMeters`), optionally restricted to items overlapping
  // `clip_bbox_`. Returns `false` when exhausted. When
  // `nodes_visited != nullptr`, increments `*nodes_visited` by the number of
  // tree nodes popped while advancing to the next item.
  [[nodiscard]] bool Next(uint64_t* out_payload_id,
                          double* out_min_dist,
                          uint64_t* nodes_visited = nullptr);

  // Peeks the lower-bound distance key of the next unvisited node or item
  // without popping (returns `false` iff the heap is empty).
  [[nodiscard]] bool PeekMinDist(double* out_min_dist) const noexcept;

  // Backward-compatible Stage 2A alias for `PeekMinDist`.
  [[nodiscard]] bool PeekMinDistSq(double* out_min_dist_sq) const noexcept {
    return PeekMinDist(out_min_dist_sq);
  }

  [[nodiscard]] bool Empty() const noexcept;

 private:
  struct HeapEntry {
    double min_dist = 0.0;
    uint32_t idx = 0;
    bool is_item = false;
  };

  struct HeapEntryGreater {
    [[nodiscard]] constexpr bool operator()(const HeapEntry& a,
                                            const HeapEntry& b) const noexcept {
      if (a.min_dist != b.min_dist) {
        return a.min_dist > b.min_dist;
      }
      // Yield ready items before expanding nodes at equal lower-bound distance.
      if (a.is_item != b.is_item) {
        return !a.is_item && b.is_item;
      }
      return a.idx > b.idx;
    }
  };

  const StrTree* tree_ = nullptr;
  BBox2D query_bbox_{};
  StrTreeDistanceMetric metric_ = StrTreeDistanceMetric::EUCLIDEAN_SQ;
  std::optional<BBox2D> clip_bbox_;
  std::priority_queue<HeapEntry, std::vector<HeapEntry>, HeapEntryGreater> heap_;
};

}  // namespace rocksql
