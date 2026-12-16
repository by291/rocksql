#pragma once

// =============================================================================
// graph_index/graph_read_view.hpp — Lock-Free Unified MVCC + RYOW Read View
// =============================================================================
//
// `GraphReadView` is the single architectural decoupling seam between graph
// storage (`GraphSegment`, `GraphTombstoneMap`, `GraphDeltaSnapshot`,
// `GraphRyowOverlay`) and every graph traversal/analytics algorithm (and future
// SQL/PGQ pattern-matching operators).
//
// Properties:
//   - Lock-Free Reads: Pins immutable `std::shared_ptr<const ...>` handles at
//     construction time; holds ZERO mutexes during traversal or analytics.
//   - Zero String Work in Hot Loops: `PrepareLabelFilter()` resolves an
//     optional SQL label string once into per-layer integer IDs; yielded
//     `GraphNeighborEdge`s carry a compact 32-bit layer-tagged label handle
//     (`ResolveEdgeLabel()` decodes strings ONLY for emitted output rows).
//   - Clean Dense Fast Paths: When no tombstones, delta edges, RYOW overlays,
//     or future/deleted base edges affect `read_ts_`, `IsCleanDenseSegment()`
//     enables O(1) `Degree()` and zero-allocation `TryGetCleanCsrSlice()`
//     two-pointer intersection.
//   - Exact Self-Loop Semantics: Undirected graphs (`directed == false`) and
//     directed `GraphDirection::BOTH` scans emit/count self-loops `(u, u)`
//     strictly once.
//
// Dependency Invariant (Rule 3j):
//   Depends ONLY on `common/` and `graph_index/{graph_types,graph_segment,
//   graph_delta_store}`.
// =============================================================================

#include <cassert>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string_view>

#include "graph_index/graph_delta_store.hpp"
#include "graph_index/graph_segment.hpp"
#include "graph_index/graph_types.hpp"

namespace rocksql {

// Pre-resolved per-layer integer label filter produced by
// `GraphReadView::PrepareLabelFilter()`.
struct GraphLabelFilter {
  bool active = false;
  std::optional<GraphLabelId> base_id;
  std::optional<GraphLabelId> delta_id;
  std::optional<GraphLabelId> ryow_id;

  // True iff a label filter is active and no storage layer contains that label,
  // enabling O(1) empty short-circuiting before touching CSR slices.
  [[nodiscard]] bool matches_nothing() const noexcept {
    return active && !base_id.has_value() && !delta_id.has_value() &&
           !ryow_id.has_value();
  }
};

// Compact neighbor edge yielded by `GraphReadView::ForEachNeighbor`.
// `raw_label_tag` packs the layer in bits `[31:30]` (`0=base, 1=delta, 2=ryow`)
// and the layer-local `GraphLabelId` in bits `[29:0]` (`0 = NULL`).
struct GraphNeighborEdge {
  GraphVid neighbor = kInvalidGraphVid;
  double weight = 1.0;
  uint32_t raw_label_tag = 0;
};

// Compact logical edge yielded once per live edge by `ForEachLiveEdge`.
struct GraphLogicalEdge {
  GraphVid src = kInvalidGraphVid;
  GraphVid dst = kInvalidGraphVid;
  double weight = 1.0;
  uint32_t raw_label_tag = 0;
};

// Immutable, lock-free MVCC + RYOW read view over one graph index snapshot.
class GraphReadView {
 public:
  static constexpr uint32_t kLayerShift = 30u;
  static constexpr uint32_t kLabelIdMask = (1u << 30u) - 1u;
  static constexpr uint32_t kLayerBase = 0u;
  static constexpr uint32_t kLayerDelta = 1u;
  static constexpr uint32_t kLayerRyow = 2u;

  GraphReadView(std::shared_ptr<const GraphSegment> base_segment,
                std::shared_ptr<const GraphTombstoneMap> base_tombstones,
                std::shared_ptr<const GraphDeltaSnapshot> delta_snapshot,
                std::shared_ptr<const GraphRyowOverlay> ryow_overlay,
                uint64_t read_ts) noexcept;

  // --- Metadata & Key/Label Resolution ---------------------------------------

  [[nodiscard]] const GraphSchemaConfig& schema() const noexcept {
    return schema_;
  }
  [[nodiscard]] uint64_t read_ts() const noexcept { return read_ts_; }
  [[nodiscard]] uint32_t MaxVidExclusive() const noexcept {
    return max_vid_exclusive_;
  }
  [[nodiscard]] bool IsCleanDenseSegment() const noexcept {
    return clean_dense_segment_;
  }

  // Returns the underlying immutable `GraphSegment*` strictly when
  // `IsCleanDenseSegment()` holds (zero tombstones, delta, RYOW, deleted, or
  // future base edges), enabling zero-copy global analytics over raw CSR/CSC
  // arrays; returns `nullptr` otherwise.
  [[nodiscard]] const GraphSegment* TryGetCleanBaseSegment() const noexcept {
    return clean_dense_segment_ ? base_.get() : nullptr;
  }

  [[nodiscard]] std::optional<GraphVid> LookupNode(
      GraphNodeKeyView key) const noexcept;
  [[nodiscard]] GraphNodeKeyView ResolveNode(GraphVid vid) const noexcept;

  [[nodiscard]] GraphLabelFilter PrepareLabelFilter(
      std::optional<std::string_view> label) const noexcept;

  [[nodiscard]] std::optional<std::string_view> ResolveEdgeLabel(
      uint32_t raw_label_tag) const noexcept;

  // Returns the raw sorted `GraphVid` CSR/CSC slice for `u` when
  // `IsCleanDenseSegment()` is true and `dir` maps to a single slice (`OUT`/`IN`
  // on directed graphs, or any direction on undirected graphs). Returns an
  // empty span if `u >= base_nodes` or if the clean fast path does not apply.
  [[nodiscard]] std::span<const GraphVid> TryGetCleanCsrSlice(
      GraphVid u, GraphDirection dir) const noexcept;

  // Computes exact live degree of `u` along `dir` and `filter` (O(1) when
  // `IsCleanDenseSegment() && !filter.active && dir != BOTH` or undirected).
  [[nodiscard]] uint64_t Degree(
      GraphVid u, GraphDirection dir, const GraphLabelFilter& filter,
      GraphTraversalCounters* counters = nullptr) const noexcept;

  // Iterates every MVCC-visible, non-suppressed neighbor edge of `u` along
  // `dir` matching `filter`. Callback `fn(const GraphNeighborEdge&)` returns
  // `true` to continue or `false` to stop early. Returns `false` iff stopped
  // early by `fn`.
  template <typename Fn>
  bool ForEachNeighbor(GraphVid u, GraphDirection dir,
                       const GraphLabelFilter& filter, Fn&& fn,
                       GraphTraversalCounters* counters = nullptr) const {
    if (u >= max_vid_exclusive_ || filter.matches_nothing()) {
      return true;
    }

    if (!schema_.directed) {
      // Undirected graphs store symmetric entries in `out` (with self-loops
      // stored strictly once), so OUT / IN / BOTH all scan `out` once.
      return ScanDirection(u, /*is_in=*/false, /*skip_self_loops=*/false,
                           filter, fn, counters);
    }

    if (dir == GraphDirection::OUT) {
      return ScanDirection(u, /*is_in=*/false, /*skip_self_loops=*/false,
                           filter, fn, counters);
    }
    if (dir == GraphDirection::IN) {
      return ScanDirection(u, /*is_in=*/true, /*skip_self_loops=*/false, filter,
                           fn, counters);
    }

    // Directed `BOTH`: scan `out`, then scan `in` while skipping self-loops
    // (`neighbor == u`) so self-loop rows are never double-counted.
    if (!ScanDirection(u, /*is_in=*/false, /*skip_self_loops=*/false, filter,
                       fn, counters)) {
      return false;
    }
    return ScanDirection(u, /*is_in=*/true, /*skip_self_loops=*/true, filter,
                         fn, counters);
  }

  // Iterates every MVCC-visible, non-suppressed logical edge `(src, dst, w,
  // raw_label_tag)` strictly once across base + delta + RYOW (used by global
  // algorithms `GraphPageRank` and `GraphWcc`). Callback returns `false` to
  // stop early.
  template <typename Fn>
  bool ForEachLiveEdge(Fn&& fn,
                       GraphTraversalCounters* counters = nullptr) const {
    if (base_ != nullptr) {
      const uint32_t n = base_->num_nodes();
      const auto offsets = base_->out_offsets();
      const auto dsts = base_->out_dst_vids();
      const auto eids = base_->out_edge_ids();
      const auto weights = base_->out_weights();
      const auto labels = base_->out_label_ids();
      const bool has_w = schema_.has_weights;
      const bool has_l = schema_.has_labels;

      for (uint32_t u = 0; u < n; ++u) {
        const uint64_t begin = offsets[u];
        const uint64_t end = offsets[u + 1];
        for (uint64_t pos = begin; pos < end; ++pos) {
          const GraphVid v = dsts[pos];
          if (!schema_.directed && u > v) {
            continue;  // Undirected mirror copy already visited at `v < u`.
          }
          const GraphEdgeId eid = eids[pos];
          if (!IsBaseEdgeVisible(eid)) {
            continue;
          }
          if (counters != nullptr) {
            ++counters->csr_hits;
          }
          const uint32_t tag =
              has_l ? MakeLabelTag(kLayerBase, labels[pos]) : 0u;
          if (!fn(GraphLogicalEdge{u, v, has_w ? weights[pos] : 1.0, tag})) {
            return false;
          }
        }
      }
    }

    if (delta_ != nullptr && !delta_->edges.empty()) {
      for (uint32_t idx = 0; idx < delta_->edges.size(); ++idx) {
        const auto& e = delta_->edges[idx];
        if (!IsDeltaEdgeVisible(idx, e.create_ts, e.delete_ts)) {
          continue;
        }
        if (counters != nullptr) {
          ++counters->delta_hits;
        }
        const uint32_t tag =
            schema_.has_labels ? MakeLabelTag(kLayerDelta, e.label_id) : 0u;
        if (!fn(GraphLogicalEdge{e.src_vid, e.dst_vid, e.weight, tag})) {
          return false;
        }
      }
    }

    if (ryow_ != nullptr && !ryow_->edges().empty()) {
      for (const auto& e : ryow_->edges()) {
        if (counters != nullptr) {
          ++counters->ryow_edges;
        }
        const uint32_t tag =
            schema_.has_labels ? MakeLabelTag(kLayerRyow, e.label_id) : 0u;
        if (!fn(GraphLogicalEdge{e.src_vid, e.dst_vid, e.weight, tag})) {
          return false;
        }
      }
    }

    return true;
  }

 private:
  [[nodiscard]] static constexpr uint32_t MakeLabelTag(
      uint32_t layer, GraphLabelId id) noexcept {
    return (id == kNullGraphLabelId)
               ? 0u
               : ((layer << kLayerShift) | (id & kLabelIdMask));
  }

  [[nodiscard]] bool IsBaseEdgeVisible(GraphEdgeId eid) const noexcept {
    if (clean_dense_segment_) {
      return true;
    }
    if (base_->edge_create_ts()[eid] > read_ts_) {
      return false;
    }
    uint64_t dts = base_->edge_delete_ts()[eid];
    if (tombstones_ != nullptr && !tombstones_->empty()) {
      if (const auto it = tombstones_->find(eid);
          it != tombstones_->end() && it->second < dts) {
        dts = it->second;
      }
    }
    if (read_ts_ >= dts) {
      return false;
    }
    if (ryow_ != nullptr && ryow_->IsBaseEdgeSuppressed(eid)) {
      return false;
    }
    return true;
  }

  [[nodiscard]] bool IsDeltaEdgeVisible(uint32_t delta_edge_idx,
                                        uint64_t create_ts,
                                        uint64_t delete_ts) const noexcept {
    if (create_ts > read_ts_ || read_ts_ >= delete_ts) {
      return false;
    }
    if (ryow_ != nullptr && ryow_->IsDeltaEdgeSuppressed(delta_edge_idx)) {
      return false;
    }
    return true;
  }

  template <typename Fn>
  bool ScanDirection(GraphVid u, bool is_in, bool skip_self_loops,
                     const GraphLabelFilter& filter, Fn&& fn,
                     GraphTraversalCounters* counters) const {
    // 1. Base segment CSR/CSC slice.
    if (base_ != nullptr && u < base_node_count_ &&
        (!filter.active || filter.base_id.has_value())) {
      const auto offsets = is_in ? base_->in_offsets() : base_->out_offsets();
      const auto neighbors =
          is_in ? base_->in_src_vids() : base_->out_dst_vids();
      const auto eids = is_in ? base_->in_edge_ids() : base_->out_edge_ids();
      const auto weights = is_in ? base_->in_weights() : base_->out_weights();
      const auto labels =
          is_in ? base_->in_label_ids() : base_->out_label_ids();
      const bool has_w = schema_.has_weights;
      const bool has_l = schema_.has_labels;
      const GraphLabelId want_l = filter.base_id.value_or(kNullGraphLabelId);

      const uint64_t begin = offsets[u];
      const uint64_t end = offsets[u + 1];
      for (uint64_t pos = begin; pos < end; ++pos) {
        const GraphVid nb = neighbors[pos];
        if (skip_self_loops && nb == u) {
          continue;
        }
        if (filter.active && (!has_l || labels[pos] != want_l)) {
          continue;
        }
        if (!IsBaseEdgeVisible(eids[pos])) {
          continue;
        }
        if (counters != nullptr) {
          ++counters->csr_hits;
        }
        const uint32_t tag = has_l ? MakeLabelTag(kLayerBase, labels[pos]) : 0u;
        if (!fn(GraphNeighborEdge{nb, has_w ? weights[pos] : 1.0, tag})) {
          return false;
        }
      }
    }

    // 2. Post-checkpoint committed delta snapshot.
    if (delta_ != nullptr && !delta_->edges.empty() &&
        (!filter.active || filter.delta_id.has_value())) {
      const auto& adj_map = is_in ? delta_->in_adj : delta_->out_adj;
      if (const auto it = adj_map.find(u); it != adj_map.end()) {
        const GraphLabelId want_l = filter.delta_id.value_or(kNullGraphLabelId);
        for (const auto& entry : it->second) {
          if (skip_self_loops && entry.neighbor == u) {
            continue;
          }
          if (filter.active && entry.label_id != want_l) {
            continue;
          }
          if (!IsDeltaEdgeVisible(entry.edge_idx, entry.create_ts,
                                  entry.delete_ts)) {
            continue;
          }
          if (counters != nullptr) {
            ++counters->delta_hits;
          }
          const uint32_t tag = schema_.has_labels
                                   ? MakeLabelTag(kLayerDelta, entry.label_id)
                                   : 0u;
          if (!fn(GraphNeighborEdge{entry.neighbor, entry.weight, tag})) {
            return false;
          }
        }
      }
    }

    // 3. Uncommitted RYOW overlay.
    if (ryow_ != nullptr && !ryow_->edges().empty() &&
        (!filter.active || filter.ryow_id.has_value())) {
      const auto& adj_map = is_in ? ryow_->in_adj() : ryow_->out_adj();
      if (const auto it = adj_map.find(u); it != adj_map.end()) {
        const GraphLabelId want_l = filter.ryow_id.value_or(kNullGraphLabelId);
        for (const auto& entry : it->second) {
          if (skip_self_loops && entry.neighbor == u) {
            continue;
          }
          if (filter.active && entry.label_id != want_l) {
            continue;
          }
          if (counters != nullptr) {
            ++counters->ryow_edges;
          }
          const uint32_t tag = schema_.has_labels
                                   ? MakeLabelTag(kLayerRyow, entry.label_id)
                                   : 0u;
          if (!fn(GraphNeighborEdge{entry.neighbor, entry.weight, tag})) {
            return false;
          }
        }
      }
    }

    return true;
  }

  std::shared_ptr<const GraphSegment> base_;
  std::shared_ptr<const GraphTombstoneMap> tombstones_;
  std::shared_ptr<const GraphDeltaSnapshot> delta_;
  std::shared_ptr<const GraphRyowOverlay> ryow_;

  GraphSchemaConfig schema_{};
  uint64_t read_ts_ = 0;
  uint32_t base_node_count_ = 0;
  uint32_t delta_node_end_ = 0;
  uint32_t max_vid_exclusive_ = 0;
  bool clean_dense_segment_ = false;
};

}  // namespace rocksql
