// =============================================================================
// common/types/str_tree.cpp — Flat-Array STR-Tree Packing & Best-First KNN
// =============================================================================
//
// Implements bottom-up Leutenegger Sort-Tile-Recursive packing, exhaustive
// structural validation for `StrTree::FromRawBuffers`, and incremental Best-First
// traversal in `StrTreeKnnCursor`.
// =============================================================================

#include "common/types/str_tree.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

namespace rocksql {
namespace {

constexpr size_t kMaxStrTreeItems = static_cast<size_t>(1u) << 30;

[[nodiscard]] constexpr double CenterX(const BBox2D& bbox) noexcept {
  // Halving before addition avoids +/-inf overflow near DBL_MAX bounds.
  return bbox.min_x * 0.5 + bbox.max_x * 0.5;
}

[[nodiscard]] constexpr double CenterY(const BBox2D& bbox) noexcept {
  return bbox.min_y * 0.5 + bbox.max_y * 0.5;
}

[[nodiscard]] size_t ComputeSliceCount(size_t parent_node_count) noexcept {
  if (parent_node_count <= 1u) {
    return 1u;
  }
  size_t slices = static_cast<size_t>(
      std::ceil(std::sqrt(static_cast<double>(parent_node_count))));
  if (slices == 0u) {
    slices = 1u;
  }
  while (slices * slices < parent_node_count) {
    ++slices;
  }
  return slices;
}

[[nodiscard]] size_t ComputeTotalNodeCount(size_t item_count,
                                           uint16_t node_capacity) noexcept {
  size_t total = 0;
  size_t level_count = item_count;
  while (level_count > 0u) {
    const size_t parents = (level_count + node_capacity - 1u) / node_capacity;
    total += parents;
    if (parents <= 1u) {
      break;
    }
    level_count = parents;
  }
  return total;
}

// Applies Leutenegger 2D Sort-Tile-Recursive clustering in place over
// `[data, data + count)`: sorts globally by X-center, then sorts each vertical
// slice of up to `ceil(sqrt(L)) * node_capacity` elements by Y-center.
template <typename ElemT, typename TieKeyFn>
void SortLevelStr2D(ElemT* data, size_t count, uint16_t node_capacity,
                    TieKeyFn&& tie_key) {
  if (count <= 1u) {
    return;
  }

  const size_t parent_count = (count + node_capacity - 1u) / node_capacity;
  const size_t slice_count = ComputeSliceCount(parent_count);
  const size_t slice_size = slice_count * static_cast<size_t>(node_capacity);

  std::sort(data, data + count, [&tie_key](const ElemT& a, const ElemT& b) {
    const double ax = CenterX(a.bbox);
    const double bx = CenterX(b.bbox);
    if (ax != bx) {
      return ax < bx;
    }
    const double ay = CenterY(a.bbox);
    const double by = CenterY(b.bbox);
    if (ay != by) {
      return ay < by;
    }
    return tie_key(a) < tie_key(b);
  });

  for (size_t offset = 0; offset < count; offset += slice_size) {
    const size_t slice_end = std::min(offset + slice_size, count);
    std::sort(data + offset, data + slice_end,
              [&tie_key](const ElemT& a, const ElemT& b) {
                const double ay = CenterY(a.bbox);
                const double by = CenterY(b.bbox);
                if (ay != by) {
                  return ay < by;
                }
                const double ax = CenterX(a.bbox);
                const double bx = CenterX(b.bbox);
                if (ax != bx) {
                  return ax < bx;
                }
                return tie_key(a) < tie_key(b);
              });
  }
}

template <typename ElemT>
[[nodiscard]] StrTreeNode PackChildGroup(const ElemT* children, uint32_t offset,
                                         uint32_t count,
                                         bool is_leaf) noexcept {
  BBox2D mbr = children[offset].bbox;
  for (uint32_t k = 1; k < count; ++k) {
    const BBox2D& child_box = children[offset + k].bbox;
    mbr.min_x = std::min(mbr.min_x, child_box.min_x);
    mbr.min_y = std::min(mbr.min_y, child_box.min_y);
    mbr.max_x = std::max(mbr.max_x, child_box.max_x);
    mbr.max_y = std::max(mbr.max_y, child_box.max_y);
  }
  return StrTreeNode{
      mbr,
      offset,
      (is_leaf ? kStrTreeLeafFlag : 0u) | count,
  };
}

[[nodiscard]] double ComputeKnnBoxDist(StrTreeDistanceMetric metric,
                                       const BBox2D& query_bbox,
                                       const BBox2D& target_bbox) noexcept {
  switch (metric) {
    case StrTreeDistanceMetric::EUCLIDEAN_SQ:
      return BBoxMinDistSq(query_bbox, target_bbox);
    case StrTreeDistanceMetric::SPHERICAL_METERS:
      return BBoxMinSphericalDistMeters(query_bbox, target_bbox);
  }
  return BBoxMinDistSq(query_bbox, target_bbox);
}

}  // namespace

// -----------------------------------------------------------------------------
// StrTree::Build & StrTree::FromRawBuffers
// -----------------------------------------------------------------------------

Result<StrTree> StrTree::Build(std::vector<StrTreeItem> items,
                               uint16_t node_capacity) {
  if (node_capacity < kMinStrTreeNodeCapacity ||
      node_capacity > kMaxStrTreeNodeCapacity) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "STR-Tree node_capacity {} out of supported range [{}, {}]",
        node_capacity, kMinStrTreeNodeCapacity, kMaxStrTreeNodeCapacity);
  }
  if (items.size() > kMaxStrTreeItems) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "STR-Tree item count {} exceeds maximum supported count {}",
        items.size(), kMaxStrTreeItems);
  }

  for (size_t i = 0; i < items.size(); ++i) {
    if (!detail::IsValidFiniteBBox(items[i].bbox)) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "STR-Tree item {} has non-finite or inverted bounding box", i);
    }
  }

  StrTree tree;
  tree.node_capacity_ = node_capacity;
  if (items.empty()) {
    return tree;
  }

  // 1. Pack leaf level into contiguous slices of `items`.
  auto item_tie_key = [](const StrTreeItem& it) noexcept {
    return std::tuple(it.payload_id, it.bbox.min_x, it.bbox.min_y,
                      it.bbox.max_x, it.bbox.max_y);
  };
  SortLevelStr2D(items.data(), items.size(), node_capacity, item_tie_key);

  std::vector<StrTreeNode> nodes;
  nodes.reserve(ComputeTotalNodeCount(items.size(), node_capacity));

  for (size_t offset = 0; offset < items.size(); offset += node_capacity) {
    const uint32_t count = static_cast<uint32_t>(
        std::min<size_t>(node_capacity, items.size() - offset));
    nodes.push_back(PackChildGroup(items.data(), static_cast<uint32_t>(offset),
                                   count, /*is_leaf=*/true));
  }

  // 2. Pack upper levels bottom-up. Reordering `[level_start, level_end)` in
  // place keeps every internal node's children strictly contiguous and below its
  // own index without disturbing already-finalized child offsets below
  // `level_start`.
  size_t level_start = 0;
  size_t level_end = nodes.size();
  auto node_tie_key = [](const StrTreeNode& n) noexcept {
    return std::tuple(n.bbox.min_x, n.bbox.min_y, n.bbox.max_x, n.bbox.max_y,
                      n.child_offset);
  };

  while (level_end - level_start > 1u) {
    const size_t level_count = level_end - level_start;
    SortLevelStr2D(nodes.data() + level_start, level_count, node_capacity,
                   node_tie_key);

    const size_t next_level_start = nodes.size();
    for (size_t offset = level_start; offset < level_end;
         offset += node_capacity) {
      const uint32_t count = static_cast<uint32_t>(
          std::min<size_t>(node_capacity, level_end - offset));
      nodes.push_back(PackChildGroup(nodes.data(),
                                     static_cast<uint32_t>(offset), count,
                                     /*is_leaf=*/false));
    }
    level_start = next_level_start;
    level_end = nodes.size();
  }

  tree.root_index_ = static_cast<uint32_t>(nodes.size() - 1u);
  tree.extent_bbox_ = nodes[tree.root_index_].bbox;
  tree.nodes_ = std::move(nodes);
  tree.items_ = std::move(items);
  return tree;
}

Result<StrTree> StrTree::FromRawBuffers(uint16_t node_capacity,
                                        std::vector<StrTreeNode> nodes,
                                        std::vector<StrTreeItem> items) {
  if (node_capacity < kMinStrTreeNodeCapacity ||
      node_capacity > kMaxStrTreeNodeCapacity) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "STR-Tree node_capacity {} out of supported range [{}, {}]",
        node_capacity, kMinStrTreeNodeCapacity, kMaxStrTreeNodeCapacity);
  }
  if (items.size() > kMaxStrTreeItems ||
      nodes.size() >= static_cast<size_t>(kStrTreeEmptyRoot)) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "STR-Tree buffer sizes exceed uint32 indexing bounds "
                          "(nodes={}, items={})",
                          nodes.size(), items.size());
  }
  if (items.empty() && nodes.empty()) {
    StrTree empty_tree;
    empty_tree.node_capacity_ = node_capacity;
    return empty_tree;
  }
  if (items.empty() != nodes.empty()) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "STR-Tree nodes ({}) and items ({}) must both be empty or non-empty",
        nodes.size(), items.size());
  }

  for (size_t i = 0; i < items.size(); ++i) {
    if (!detail::IsValidFiniteBBox(items[i].bbox)) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "STR-Tree item {} has non-finite or inverted bounding box", i);
    }
  }

  const uint32_t root_index = static_cast<uint32_t>(nodes.size() - 1u);
  const BBox2D& root_bbox = nodes[root_index].bbox;
  if (!detail::IsValidFiniteBBox(root_bbox)) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "STR-Tree root node {} has non-finite or inverted bounding box",
        root_index);
  }

  std::vector<uint8_t> item_parents(items.size(), 0u);
  std::vector<uint8_t> node_parents(nodes.size(), 0u);

  auto validate_children = [&](size_t parent_idx, const StrTreeNode& parent,
                               uint32_t count, size_t bound,
                               const char* child_kind, const auto& child_vec,
                               std::vector<uint8_t>& parent_counts) -> Status {
    const uint64_t child_end = static_cast<uint64_t>(parent.child_offset) +
                               static_cast<uint64_t>(count);
    if (child_end > bound) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "STR-Tree {} node {} child range [{}, {}) exceeds bound {}",
          parent.is_leaf() ? "leaf" : "internal", parent_idx,
          parent.child_offset, child_end, bound);
    }
    for (uint32_t k = 0; k < count; ++k) {
      const uint32_t child_idx = parent.child_offset + k;
      if (parent_counts[child_idx] != 0u) {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "STR-Tree {} node {} re-references {} {} "
                              "(overlapping slice / diamond DAG)",
                              parent.is_leaf() ? "leaf" : "internal",
                              parent_idx, child_kind, child_idx);
      }
      parent_counts[child_idx] = 1u;
      if (!BBoxContains(parent.bbox, child_vec[child_idx].bbox)) {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "STR-Tree {} node {} bbox does not enclose {} {}",
                              parent.is_leaf() ? "leaf" : "internal",
                              parent_idx, child_kind, child_idx);
      }
    }
    return Status::Ok();
  };

  for (size_t i = 0; i < nodes.size(); ++i) {
    const StrTreeNode& node = nodes[i];
    if (!detail::IsValidFiniteBBox(node.bbox)) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "STR-Tree node {} has non-finite or inverted bounding box", i);
    }

    const uint32_t count = node.child_count();
    if (count == 0u || count > node_capacity) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "STR-Tree node {} child count {} out of valid range [1, {}]", i,
          count, node_capacity);
    }

    if (node.is_leaf()) {
      Status st = validate_children(i, node, count, items.size(), "item", items,
                                    item_parents);
      if (!st.ok()) {
        return st;
      }
    } else {
      // Strictly acyclic DAG invariant: every internal child index < i.
      Status st = validate_children(i, node, count, i, "child node", nodes,
                                    node_parents);
      if (!st.ok()) {
        return st;
      }
    }

    if (!BBoxContains(root_bbox, node.bbox)) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "STR-Tree root bbox does not enclose node {}", i);
    }
  }

  // Enforce a complete, disjoint rooted tree partition (no orphan items/nodes).
  for (size_t j = 0; j < items.size(); ++j) {
    if (item_parents[j] != 1u) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "STR-Tree item {} has parent count {} (expected 1)",
                            j, item_parents[j]);
    }
    if (!BBoxContains(root_bbox, items[j].bbox)) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "STR-Tree root bbox does not enclose item {}", j);
    }
  }

  for (size_t i = 0; i < root_index; ++i) {
    if (node_parents[i] != 1u) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "STR-Tree non-root node {} has parent count {} (expected 1)", i,
          node_parents[i]);
    }
  }
  if (node_parents[root_index] != 0u) {
    return Status::Errorf(
        SqlState::INVALID_PARAMETER_VALUE,
        "STR-Tree root node {} must have 0 parents (found {})", root_index,
        node_parents[root_index]);
  }

  StrTree tree;
  tree.node_capacity_ = node_capacity;
  tree.root_index_ = root_index;
  tree.extent_bbox_ = root_bbox;
  tree.nodes_ = std::move(nodes);
  tree.items_ = std::move(items);
  return tree;
}

// -----------------------------------------------------------------------------
// StrTreeKnnCursor
// -----------------------------------------------------------------------------

StrTreeKnnCursor::StrTreeKnnCursor(const StrTree* tree, BBox2D query_bbox,
                                   StrTreeDistanceMetric metric,
                                   std::optional<BBox2D> clip_bbox)
    : tree_(tree),
      query_bbox_(query_bbox),
      metric_(metric),
      clip_bbox_(clip_bbox) {
  if (tree_ == nullptr || tree_->empty() ||
      !detail::IsValidFiniteBBox(query_bbox_)) {
    return;
  }
  if (clip_bbox_.has_value() && !detail::IsValidFiniteBBox(*clip_bbox_)) {
    return;
  }

  const uint32_t root_idx = tree_->root_index();
  const BBox2D& root_bbox = tree_->nodes()[root_idx].bbox;
  if (clip_bbox_.has_value() && !BBoxOverlaps(root_bbox, *clip_bbox_)) {
    return;
  }

  const double root_dist = ComputeKnnBoxDist(metric_, query_bbox_, root_bbox);
  heap_.push(HeapEntry{root_dist, root_idx, /*is_item=*/false});
}

bool StrTreeKnnCursor::Next(uint64_t* out_payload_id, double* out_min_dist,
                            uint64_t* nodes_visited) {
  if (heap_.empty() || tree_ == nullptr) {
    return false;
  }
  const auto& nodes = tree_->nodes();
  const auto& items = tree_->items();
  while (!heap_.empty()) {
    const HeapEntry top = heap_.top();
    heap_.pop();

    if (top.is_item) {
      if (out_payload_id != nullptr) {
        *out_payload_id = items[top.idx].payload_id;
      }
      if (out_min_dist != nullptr) {
        *out_min_dist = top.min_dist;
      }
      return true;
    }

    if (nodes_visited != nullptr) {
      ++(*nodes_visited);
    }

    const StrTreeNode& node = nodes[top.idx];
    const uint32_t begin = node.child_offset;
    const uint32_t end = begin + node.child_count();

    auto push_children = [&](const auto& children, bool is_item) {
      for (uint32_t i = begin; i < end; ++i) {
        const BBox2D& child_bbox = children[i].bbox;
        if (clip_bbox_.has_value() && !BBoxOverlaps(child_bbox, *clip_bbox_)) {
          continue;
        }
        const double dist = ComputeKnnBoxDist(metric_, query_bbox_, child_bbox);
        heap_.push(HeapEntry{dist, i, is_item});
      }
    };

    if (node.is_leaf()) {
      push_children(items, /*is_item=*/true);
    } else {
      push_children(nodes, /*is_item=*/false);
    }
  }
  return false;
}

bool StrTreeKnnCursor::PeekMinDist(double* out_min_dist) const noexcept {
  if (heap_.empty()) {
    return false;
  }
  if (out_min_dist != nullptr) {
    *out_min_dist = heap_.top().min_dist;
  }
  return true;
}

bool StrTreeKnnCursor::Empty() const noexcept {
  return heap_.empty();
}

}  // namespace rocksql
