// =============================================================================
// graph_index/graph_read_view.cpp — Lock-Free Unified MVCC + RYOW Read View
// =============================================================================

#include "graph_index/graph_read_view.hpp"

#include <utility>

namespace rocksql {

GraphReadView::GraphReadView(
    std::shared_ptr<const GraphSegment> base_segment,
    std::shared_ptr<const GraphTombstoneMap> base_tombstones,
    std::shared_ptr<const GraphDeltaSnapshot> delta_snapshot,
    std::shared_ptr<const GraphRyowOverlay> ryow_overlay,
    uint64_t read_ts) noexcept
    : base_(std::move(base_segment)),
      tombstones_(std::move(base_tombstones)),
      delta_(std::move(delta_snapshot)),
      ryow_(std::move(ryow_overlay)),
      read_ts_(read_ts) {
  if (base_ != nullptr) {
    schema_ = base_->schema();
    base_node_count_ = base_->num_nodes();
  } else if (delta_ != nullptr) {
    schema_ = delta_->schema;
  }

  const uint32_t delta_nodes =
      (delta_ != nullptr) ? delta_->extra_nodes.size() : 0u;
  const uint32_t ryow_nodes =
      (ryow_ != nullptr) ? ryow_->extra_nodes().size() : 0u;
  delta_node_end_ = base_node_count_ + delta_nodes;
  // RYOW overlays MUST be constructed against the same `(base_, delta_)` pair
  // so their extra `vid` range starts contiguously at `delta_node_end_`.
  assert(ryow_ == nullptr ||
         ryow_->extra_nodes().base_vid_offset() == delta_node_end_);
  max_vid_exclusive_ = delta_node_end_ + ryow_nodes;

  const bool no_tombstones = (tombstones_ == nullptr || tombstones_->empty());
  const bool no_delta = (delta_ == nullptr || delta_->empty());
  const bool no_ryow = (ryow_ == nullptr || ryow_->empty());
  clean_dense_segment_ = base_ != nullptr && no_tombstones && no_delta &&
                         no_ryow && base_->all_edges_always_live() &&
                         base_->max_create_ts() <= read_ts_;
}

std::optional<GraphVid> GraphReadView::LookupNode(
    GraphNodeKeyView key) const noexcept {
  if (key.kind() != schema_.key_kind) {
    return std::nullopt;
  }

  if (base_ != nullptr) {
    if (const auto vid = base_->node_dict().Find(key); vid.has_value()) {
      return vid;
    }
  }
  if (delta_ != nullptr) {
    if (const auto vid = delta_->extra_nodes.Find(key); vid.has_value()) {
      return vid;
    }
  }
  if (ryow_ != nullptr) {
    if (const auto vid = ryow_->extra_nodes().Find(key); vid.has_value()) {
      return vid;
    }
  }
  return std::nullopt;
}

GraphNodeKeyView GraphReadView::ResolveNode(GraphVid vid) const noexcept {
  assert(vid < max_vid_exclusive_);
  if (vid < base_node_count_) {
    return base_->node_dict().Resolve(vid);
  }
  if (vid < delta_node_end_) {
    return delta_->extra_nodes.Resolve(vid);
  }
  return ryow_->extra_nodes().Resolve(vid);
}

GraphLabelFilter GraphReadView::PrepareLabelFilter(
    std::optional<std::string_view> label) const noexcept {
  GraphLabelFilter f;
  if (!label.has_value()) {
    return f;
  }

  f.active = true;
  if (!schema_.has_labels) {
    return f;
  }

  if (base_ != nullptr) {
    f.base_id = base_->label_dict().Find(*label);
  }
  if (delta_ != nullptr) {
    f.delta_id = delta_->extra_labels.Find(*label);
  }
  if (ryow_ != nullptr) {
    f.ryow_id = ryow_->extra_labels().Find(*label);
  }
  return f;
}

std::optional<std::string_view> GraphReadView::ResolveEdgeLabel(
    uint32_t raw_label_tag) const noexcept {
  const GraphLabelId id = raw_label_tag & kLabelIdMask;
  if (id == kNullGraphLabelId) {
    return std::nullopt;
  }

  const uint32_t layer = raw_label_tag >> kLayerShift;
  switch (layer) {
    case kLayerBase:
      return (base_ != nullptr) ? base_->label_dict().LabelOf(id)
                                : std::nullopt;
    case kLayerDelta:
      return (delta_ != nullptr) ? delta_->extra_labels.LabelOf(id)
                                 : std::nullopt;
    case kLayerRyow:
      return (ryow_ != nullptr) ? ryow_->extra_labels().LabelOf(id)
                                : std::nullopt;
    default:
      return std::nullopt;
  }
}

std::span<const GraphVid> GraphReadView::TryGetCleanCsrSlice(
    GraphVid u, GraphDirection dir) const noexcept {
  if (!clean_dense_segment_ || base_ == nullptr || u >= base_node_count_) {
    return {};
  }
  if (schema_.directed && dir == GraphDirection::BOTH) {
    return {};
  }

  const bool is_in = schema_.directed && (dir == GraphDirection::IN);
  const auto offsets = is_in ? base_->in_offsets() : base_->out_offsets();
  const auto vids = is_in ? base_->in_src_vids() : base_->out_dst_vids();
  const uint64_t begin = offsets[u];
  const uint64_t end = offsets[u + 1];
  return vids.subspan(static_cast<size_t>(begin),
                      static_cast<size_t>(end - begin));
}

uint64_t GraphReadView::Degree(
    GraphVid u, GraphDirection dir, const GraphLabelFilter& filter,
    GraphTraversalCounters* counters) const noexcept {
  if (u >= max_vid_exclusive_ || filter.matches_nothing()) {
    return 0u;
  }

  // O(1) fast path on clean dense segments when no label filter is active and
  // the query reads a single CSR or CSC slice.
  if (clean_dense_segment_ && !filter.active &&
      (!schema_.directed || dir != GraphDirection::BOTH)) {
    const auto slice = TryGetCleanCsrSlice(u, dir);
    if (counters != nullptr) {
      counters->csr_hits += slice.size();
    }
    return static_cast<uint64_t>(slice.size());
  }

  uint64_t deg = 0;
  (void)ForEachNeighbor(
      u, dir, filter,
      [&](const GraphNeighborEdge&) noexcept {
        ++deg;
        return true;
      },
      counters);
  return deg;
}

}  // namespace rocksql
