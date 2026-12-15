#pragma once

// =============================================================================
// graph_index/graph_segment.hpp — Immutable CSR/CSC Graph Segment & Builder
// =============================================================================
//
// Defines RockSQL's immutable in-memory CSR/CSC graph segment and its builder:
//   - Section 1 & 2: Canonical key-ordered `GraphNodeDict` (`vid = 0 .. N-1`)
//     and `GraphLabelDict` (`0 = NULL`, `1 .. L`).
//   - Section 3 (Forward CSR `out_*`):
//       * Directed graphs: stores all outgoing edges `(u -> v)`.
//       * Undirected graphs (`directed == false`): stores symmetric entries
//         `(u -> v)` and `(v -> u)` for `u != v`, and strictly ONE entry
//         `(u -> u)` for self-loops.
//       * Each vertex's slice `[offsets[u], offsets[u+1])` is sorted ascending
//         by `(neighbor_vid, edge_id)` so clean segments support O(deg_a+deg_b)
//         two-pointer set intersection and deterministic tie-breaking.
//   - Section 4 (Reverse CSC `in_*`):
//       * Populated ONLY when `schema.directed == true`, storing incoming edges
//         with inline `weights` and `label_ids` for L1/L2 cache-friendly
//         reverse BFS, bidirectional shortest path, and incoming traversal.
//   - Section 5 (Logical Edge MVCC & Primary Key Table):
//       * `edge_create_ts[edge_id]` / `edge_delete_ts[edge_id]` (`UINT64_MAX`
//         = live), contiguous `logical_pk` arena, plus O(1) `live_pk_to_edge_id_`
//         and sparse `historical_pk_to_edge_ids_` for multi-version MVCC/RYOW.
//
// Dependency Invariant (Rule 3j):
//   Depends ONLY on `common/` and `graph_index/{graph_types,graph_node_dict}`.
// =============================================================================

#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/base/status.hpp"
#include "graph_index/graph_node_dict.hpp"
#include "graph_index/graph_types.hpp"

namespace rocksql {

// Raw deserialized arrays passed to `GraphSegment::FromRawParts` by
// `graph_format::LoadSegmentFromFile`.
struct GraphSegmentRawParts {
  GraphSchemaConfig schema;
  GraphNodeDict node_dict;
  GraphLabelDict label_dict;

  std::vector<uint64_t> out_offsets;
  std::vector<GraphVid> out_dst_vids;
  std::vector<GraphEdgeId> out_edge_ids;
  std::vector<double> out_weights;
  std::vector<GraphLabelId> out_label_ids;

  std::vector<uint64_t> in_offsets;
  std::vector<GraphVid> in_src_vids;
  std::vector<GraphEdgeId> in_edge_ids;
  std::vector<double> in_weights;
  std::vector<GraphLabelId> in_label_ids;

  std::vector<uint64_t> edge_create_ts;
  std::vector<uint64_t> edge_delete_ts;
  std::vector<uint32_t> pk_offsets;
  std::vector<uint8_t> pk_arena;
};

// Immutable, thread-safe (read-only) CSR/CSC graph segment shared across
// concurrent `GraphReadView` readers via `std::shared_ptr<const GraphSegment>`.
class GraphSegment {
 public:
  GraphSegment() = default;

  // Non-copyable because PK lookup maps hold `std::string_view` keys pointing
  // into `pk_arena_`; movable because `std::vector` preserves data pointers.
  GraphSegment(const GraphSegment&) = delete;
  GraphSegment& operator=(const GraphSegment&) = delete;
  GraphSegment(GraphSegment&&) noexcept = default;
  GraphSegment& operator=(GraphSegment&&) noexcept = default;

  // Validates all CSR/CSC offset bounds, array sizes, MVCC metadata, and PK
  // offsets, then rebuilds the PK lookup maps and cached memory footprint.
  [[nodiscard]] static Result<GraphSegment> FromRawParts(
      GraphSegmentRawParts parts);

  // --- Metadata --------------------------------------------------------------

  [[nodiscard]] const GraphSchemaConfig& schema() const noexcept {
    return schema_;
  }
  [[nodiscard]] uint32_t num_nodes() const noexcept {
    return node_dict_.size();
  }
  [[nodiscard]] uint32_t num_edges() const noexcept {
    return static_cast<uint32_t>(edge_create_ts_.size());
  }
  [[nodiscard]] uint64_t num_fwd_entries() const noexcept {
    return static_cast<uint64_t>(out_dst_vids_.size());
  }
  [[nodiscard]] uint32_t num_labels() const noexcept {
    return label_dict_.size();
  }
  [[nodiscard]] uint64_t live_edge_count() const noexcept {
    return live_edge_count_;
  }
  [[nodiscard]] uint64_t deleted_edge_count() const noexcept {
    return deleted_edge_count_;
  }
  [[nodiscard]] bool all_edges_always_live() const noexcept {
    return deleted_edge_count_ == 0u;
  }
  [[nodiscard]] uint64_t max_create_ts() const noexcept {
    return max_create_ts_;
  }
  [[nodiscard]] uint64_t EstimatedMemoryBytes() const noexcept {
    return estimated_bytes_;
  }

  // --- Dictionaries ----------------------------------------------------------

  [[nodiscard]] const GraphNodeDict& node_dict() const noexcept {
    return node_dict_;
  }
  [[nodiscard]] const GraphLabelDict& label_dict() const noexcept {
    return label_dict_;
  }

  // --- Forward CSR (`out_*`) -------------------------------------------------

  [[nodiscard]] std::span<const uint64_t> out_offsets() const noexcept {
    return out_offsets_;
  }
  [[nodiscard]] std::span<const GraphVid> out_dst_vids() const noexcept {
    return out_dst_vids_;
  }
  [[nodiscard]] std::span<const GraphEdgeId> out_edge_ids() const noexcept {
    return out_edge_ids_;
  }
  [[nodiscard]] std::span<const double> out_weights() const noexcept {
    return out_weights_;
  }
  [[nodiscard]] std::span<const GraphLabelId> out_label_ids() const noexcept {
    return out_label_ids_;
  }

  // --- Reverse CSC (`in_*`, populated ONLY when `schema().directed`) ---------

  [[nodiscard]] std::span<const uint64_t> in_offsets() const noexcept {
    return in_offsets_;
  }
  [[nodiscard]] std::span<const GraphVid> in_src_vids() const noexcept {
    return in_src_vids_;
  }
  [[nodiscard]] std::span<const GraphEdgeId> in_edge_ids() const noexcept {
    return in_edge_ids_;
  }
  [[nodiscard]] std::span<const double> in_weights() const noexcept {
    return in_weights_;
  }
  [[nodiscard]] std::span<const GraphLabelId> in_label_ids() const noexcept {
    return in_label_ids_;
  }

  // --- Logical Edge MVCC & Primary Keys --------------------------------------

  [[nodiscard]] std::span<const uint64_t> edge_create_ts() const noexcept {
    return edge_create_ts_;
  }
  [[nodiscard]] std::span<const uint64_t> edge_delete_ts() const noexcept {
    return edge_delete_ts_;
  }
  [[nodiscard]] std::span<const uint32_t> pk_offsets() const noexcept {
    return pk_offsets_;
  }
  [[nodiscard]] std::span<const uint8_t> pk_arena() const noexcept {
    return pk_arena_;
  }

  // Returns the encoded logical primary key bytes for `edge_id`.
  [[nodiscard]] std::string_view LogicalPkOf(
      GraphEdgeId edge_id) const noexcept;

  // Looks up the currently live (`delete_ts == UINT64_MAX`) edge matching
  // `logical_pk`, if any.
  [[nodiscard]] std::optional<GraphEdgeId> FindLiveEdgeByPk(
      std::string_view logical_pk) const noexcept;

  // Invokes `fn(GraphEdgeId)` for every edge in this segment (both live and
  // retained historical versions) sharing `logical_pk`.
  template <typename Fn>
  void ForEachEdgeByPk(std::string_view logical_pk, Fn&& fn) const {
    if (const auto it = live_pk_to_edge_id_.find(logical_pk);
        it != live_pk_to_edge_id_.end()) {
      fn(it->second);
    }
    if (!historical_pk_to_edge_ids_.empty()) {
      if (const auto hit = historical_pk_to_edge_ids_.find(logical_pk);
          hit != historical_pk_to_edge_ids_.end()) {
        for (const GraphEdgeId eid : hit->second) {
          fn(eid);
        }
      }
    }
  }

 private:
  [[nodiscard]] Status RebuildPkMapsAndStats();

  GraphSchemaConfig schema_{};
  GraphNodeDict node_dict_{};
  GraphLabelDict label_dict_{};

  std::vector<uint64_t> out_offsets_;
  std::vector<GraphVid> out_dst_vids_;
  std::vector<GraphEdgeId> out_edge_ids_;
  std::vector<double> out_weights_;
  std::vector<GraphLabelId> out_label_ids_;

  std::vector<uint64_t> in_offsets_;
  std::vector<GraphVid> in_src_vids_;
  std::vector<GraphEdgeId> in_edge_ids_;
  std::vector<double> in_weights_;
  std::vector<GraphLabelId> in_label_ids_;

  std::vector<uint64_t> edge_create_ts_;
  std::vector<uint64_t> edge_delete_ts_;
  std::vector<uint32_t> pk_offsets_;
  std::vector<uint8_t> pk_arena_;

  // O(1) lookup for live edges (`delete_ts == UINT64_MAX`).
  ankerl::unordered_dense::map<std::string_view, GraphEdgeId,
                               graph_detail::TransparentGraphStrHash,
                               std::equal_to<>>
      live_pk_to_edge_id_;

  // Sparse multi-version lookup populated ONLY when retained historical
  // (`delete_ts < UINT64_MAX`) edges exist in the segment.
  ankerl::unordered_dense::map<std::string_view, std::vector<GraphEdgeId>,
                               graph_detail::TransparentGraphStrHash,
                               std::equal_to<>>
      historical_pk_to_edge_ids_;

  uint64_t live_edge_count_ = 0;
  uint64_t deleted_edge_count_ = 0;
  uint64_t max_create_ts_ = 0;
  uint64_t estimated_bytes_ = 0;
};

// Accumulates `GraphEdgeInput` records and compiles them into an immutable,
// canonical key-ordered CSR/CSC `GraphSegment`.
class GraphSegmentBuilder {
 public:
  explicit GraphSegmentBuilder(GraphSchemaConfig schema) noexcept
      : schema_(schema) {}

  // Validates and appends one logical edge. Normalizes `NaN` weights to `1.0`
  // (SQL NULL weight callers also pass `1.0`); strips weights/labels when not
  // enabled by `schema_`.
  [[nodiscard]] Status AddEdge(GraphEdgeInput edge);

  // Compiles all buffered edges into an immutable `GraphSegment`. Consumes
  // internal staging buffers so repeated builds require a fresh builder.
  [[nodiscard]] Result<GraphSegment> Build();

  [[nodiscard]] size_t edge_count() const noexcept { return edges_.size(); }

 private:
  GraphSchemaConfig schema_{};
  std::vector<GraphEdgeInput> edges_;
};

}  // namespace rocksql
