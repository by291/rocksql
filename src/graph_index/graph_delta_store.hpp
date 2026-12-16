#pragma once

// =============================================================================
// graph_index/graph_delta_store.hpp — Multi-Version Delta, RYOW & Compaction
// =============================================================================
//
// Buffers committed post-checkpoint graph edge mutations (`INSERT` / `UPDATE` /
// `DELETE`) with exact MVCC `[create_ts, delete_ts)` lifespans and publishes
// lock-free immutable snapshots (`GraphDeltaSnapshot` + `GraphTombstoneMap`) so
// concurrent `GraphReadView` readers execute traversals with ZERO locks held:
//   - `GraphDeltaStore`:
//       * Maintains per-`logical_pk` version chains + base-segment tombstones.
//       * Deduplicates identical `commit_ts` retries idempotently.
//       * Lazily builds and caches `std::shared_ptr<const GraphDeltaSnapshot>`
//         and `std::shared_ptr<const GraphTombstoneMap>` (zero copy across
//         consecutive readers when no new writes arrived).
//       * Re-anchors surviving `commit_ts > compact_ts` mutations cleanly onto
//         a newly compacted `GraphSegment` in `PruneAtOrBelow(...)`.
//   - `GraphRyowOverlay`:
//       * Transaction/statement-scoped overlay capturing uncommitted same-txn
//         `DELETE` / `UPDATE` suppressions (pre-resolved to compact integer
//         base & delta edge ID sets) plus uncommitted inserted/updated edges
//         and temporary `vid >= base_nodes + delta_nodes`.
//   - `CompactGraphSegment`:
//       * Folds `base + tombstones + delta` up to `compact_ts`, retaining
//         historical versions with `delete_ts > safe_gc_ts` for active
//         `REPEATABLE READ` / `SERIALIZABLE` snapshots while purging older
//         deleted edges, orphaned vertices, and unused labels.
//
// Dependency Invariant (Rule 3j):
//   Depends ONLY on `common/` and `graph_index/{graph_types,graph_node_dict,
//   graph_segment}`.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "common/base/status.hpp"
#include "graph_index/graph_node_dict.hpp"
#include "graph_index/graph_segment.hpp"
#include "graph_index/graph_types.hpp"

namespace rocksql {

// Maps base-segment `GraphEdgeId` -> post-checkpoint `delete_ts`.
using GraphTombstoneMap = ankerl::unordered_dense::map<GraphEdgeId, uint64_t>;

// One adjacency list entry inside `GraphDeltaSnapshot` or `GraphRyowOverlay`.
struct GraphDeltaAdjEntry {
  GraphVid neighbor = kInvalidGraphVid;
  uint32_t edge_idx = 0;
  double weight = 1.0;
  GraphLabelId label_id = kNullGraphLabelId;
  uint64_t create_ts = 0;
  uint64_t delete_ts = std::numeric_limits<uint64_t>::max();
};

// Metadata for one logical edge version inside `GraphDeltaSnapshot` or
// `GraphRyowOverlay`.
struct GraphDeltaEdgeMeta {
  std::string logical_pk;
  GraphVid src_vid = kInvalidGraphVid;
  GraphVid dst_vid = kInvalidGraphVid;
  double weight = 1.0;
  GraphLabelId label_id = kNullGraphLabelId;
  uint64_t create_ts = 0;
  uint64_t delete_ts = std::numeric_limits<uint64_t>::max();
};

// Immutable, lock-free delta snapshot shared by concurrent `GraphReadView`s.
struct GraphDeltaSnapshot {
  GraphSchemaConfig schema{};
  GraphNodeDict extra_nodes;
  GraphLabelDict extra_labels;
  std::vector<GraphDeltaEdgeMeta> edges;
  ankerl::unordered_dense::map<GraphVid, std::vector<GraphDeltaAdjEntry>>
      out_adj;
  // Populated ONLY when `schema.directed == true`.
  ankerl::unordered_dense::map<GraphVid, std::vector<GraphDeltaAdjEntry>>
      in_adj;
  // Lookup for RYOW suppression: maps `logical_pk` -> all delta edge indices.
  ankerl::unordered_dense::map<std::string, std::vector<uint32_t>,
                               graph_detail::TransparentGraphStrHash,
                               std::equal_to<>>
      pk_to_edge_indices;
  uint64_t version = 0;
  uint64_t estimated_bytes = 0;

  explicit GraphDeltaSnapshot(GraphSchemaConfig s, GraphVid base_vid_offset)
      : schema(s), extra_nodes(s.key_kind, base_vid_offset) {}

  GraphDeltaSnapshot(const GraphDeltaSnapshot&) = delete;
  GraphDeltaSnapshot& operator=(const GraphDeltaSnapshot&) = delete;

  [[nodiscard]] bool empty() const noexcept { return edges.empty(); }
  [[nodiscard]] uint64_t EstimatedMemoryBytes() const noexcept {
    return estimated_bytes;
  }
};

// Committed multi-version delta version stored inside `GraphDeltaStore` keyed
// by `logical_pk` (using external `GraphNodeKey`s so surviving mutations can
// be re-anchored cleanly across segment compactions).
struct GraphDeltaVersion {
  uint64_t create_ts = 0;
  uint64_t delete_ts = std::numeric_limits<uint64_t>::max();
  GraphNodeKey src;
  GraphNodeKey dst;
  double weight = 1.0;
  std::optional<std::string> label;
};

// Mutable post-checkpoint delta buffer (synchronized externally by
// `GraphIndex::state_mu_` in Stage 2).
class GraphDeltaStore {
 public:
  GraphDeltaStore(GraphSchemaConfig schema, const GraphSegment* base_segment);

  // Records a committed `INSERT` or `UPDATE` for `logical_pk` at `commit_ts`.
  // Closes any previously live base-segment or delta version at `delete_ts =
  // commit_ts` and deduplicates identical `commit_ts` retries idempotently.
  [[nodiscard]] Status ApplyPut(std::string_view logical_pk, uint64_t commit_ts,
                                GraphNodeKeyView src, GraphNodeKeyView dst,
                                double weight,
                                std::optional<std::string_view> label);

  // Records a committed `DELETE` for `logical_pk` at `commit_ts`. Marks any
  // live base-segment or delta version with `delete_ts = commit_ts`.
  [[nodiscard]] Status ApplyDelete(std::string_view logical_pk,
                                   uint64_t commit_ts);

  // Returns an immutable lock-free `GraphDeltaSnapshot` (reusing the cached
  // instance whenever `version_` has not advanced).
  [[nodiscard]] std::shared_ptr<const GraphDeltaSnapshot> BuildSnapshot() const;

  // Returns an immutable lock-free `GraphTombstoneMap` (reusing the cached
  // instance whenever `tombstone_version_` has not advanced).
  [[nodiscard]] std::shared_ptr<const GraphTombstoneMap>
  BuildTombstoneSnapshot() const;

  // Discards mutations folded into `new_base_segment` (`<= compact_ts`) and
  // re-anchors any concurrent post-compact mutations (`> compact_ts`, including
  // post-compact deletes of newly compacted live edges) onto `new_base_segment`.
  void PruneAtOrBelow(uint64_t compact_ts,
                      const GraphSegment* new_base_segment);

  void Clear(const GraphSegment* new_base_segment) noexcept;

  [[nodiscard]] const GraphSchemaConfig& schema() const noexcept {
    return schema_;
  }
  [[nodiscard]] size_t MutationCount() const noexcept { return version_count_; }
  [[nodiscard]] size_t TombstoneCount() const noexcept {
    return base_tombstones_.size();
  }
  [[nodiscard]] bool Empty() const noexcept {
    return version_count_ == 0u && base_tombstones_.empty();
  }
  [[nodiscard]] uint64_t EstimatedMemoryBytes() const noexcept;

  // Exposed for `CompactGraphSegment` to fold committed delta chains.
  [[nodiscard]] const ankerl::unordered_dense::map<
      std::string, std::vector<GraphDeltaVersion>,
      graph_detail::TransparentGraphStrHash, std::equal_to<>>&
  chains() const noexcept {
    return chains_;
  }

 private:
  void MarkBaseEdgeTombstone(std::string_view logical_pk,
                             uint64_t commit_ts) noexcept;
  void RecomputeEstimatedBytes() noexcept;

  GraphSchemaConfig schema_{};
  const GraphSegment* base_segment_ = nullptr;

  // Per-`logical_pk` ascending `create_ts` committed delta versions.
  ankerl::unordered_dense::map<std::string, std::vector<GraphDeltaVersion>,
                               graph_detail::TransparentGraphStrHash,
                               std::equal_to<>>
      chains_;

  // Base-segment edge tombstones (`edge_id -> delete_ts`) plus PK-keyed record
  // of post-checkpoint deletes so `PruneAtOrBelow` can re-anchor concurrent
  // deletes with `delete_ts > compact_ts` onto a compacted segment.
  GraphTombstoneMap base_tombstones_;
  ankerl::unordered_dense::map<std::string, uint64_t,
                               graph_detail::TransparentGraphStrHash,
                               std::equal_to<>>
      pending_delete_pks_;

  size_t version_count_ = 0;
  uint64_t raw_estimated_bytes_ = 0;

  uint64_t version_ = 0;
  uint64_t tombstone_version_ = 0;

  mutable std::shared_ptr<const GraphDeltaSnapshot> cached_snapshot_;
  mutable uint64_t cached_snapshot_version_ =
      std::numeric_limits<uint64_t>::max();
  mutable std::shared_ptr<const GraphTombstoneMap> cached_tombstones_;
  mutable uint64_t cached_tombstones_version_ =
      std::numeric_limits<uint64_t>::max();
};

// Statement/transaction-scoped Read-Your-Own-Writes (RYOW) overlay capturing
// uncommitted `INSERT`, `UPDATE`, and `DELETE` mutations for the owning edge
// table. Built once per statement (`LATERAL` queries reuse it across all outer
// rows) and pinned by `GraphReadView`.
class GraphRyowOverlay {
 public:
  GraphRyowOverlay(GraphSchemaConfig schema, const GraphSegment* base_segment,
                   const GraphDeltaSnapshot* delta_snapshot);

  GraphRyowOverlay(const GraphRyowOverlay&) = delete;
  GraphRyowOverlay& operator=(const GraphRyowOverlay&) = delete;

  // Suppresses all base-segment and delta-snapshot edges belonging to
  // `logical_pk` (for uncommitted `DELETE` or the pre-image of an `UPDATE`).
  void SuppressPk(std::string_view logical_pk);

  // Appends an uncommitted `INSERT` or post-image `UPDATE` edge.
  [[nodiscard]] Status AddUncommittedEdge(
      std::string_view logical_pk, GraphNodeKeyView src, GraphNodeKeyView dst,
      double weight, std::optional<std::string_view> label);

  [[nodiscard]] bool IsBaseEdgeSuppressed(GraphEdgeId edge_id) const noexcept {
    return suppressed_base_edges_.contains(edge_id);
  }
  [[nodiscard]] bool IsDeltaEdgeSuppressed(
      uint32_t delta_edge_idx) const noexcept {
    return suppressed_delta_edges_.contains(delta_edge_idx);
  }
  [[nodiscard]] bool IsPkSuppressed(std::string_view pk) const noexcept {
    return suppressed_pks_.contains(pk);
  }

  [[nodiscard]] bool empty() const noexcept {
    return edges_.empty() && suppressed_pks_.empty();
  }
  [[nodiscard]] const GraphNodeDict& extra_nodes() const noexcept {
    return extra_nodes_;
  }
  [[nodiscard]] const GraphLabelDict& extra_labels() const noexcept {
    return extra_labels_;
  }
  [[nodiscard]] const std::vector<GraphDeltaEdgeMeta>& edges() const noexcept {
    return edges_;
  }
  [[nodiscard]] const ankerl::unordered_dense::map<
      GraphVid, std::vector<GraphDeltaAdjEntry>>&
  out_adj() const noexcept {
    return out_adj_;
  }
  [[nodiscard]] const ankerl::unordered_dense::map<
      GraphVid, std::vector<GraphDeltaAdjEntry>>&
  in_adj() const noexcept {
    return in_adj_;
  }
  [[nodiscard]] uint64_t EstimatedMemoryBytes() const noexcept;

 private:
  [[nodiscard]] Result<GraphVid> ResolveOrAllocVid(GraphNodeKeyView key);

  GraphSchemaConfig schema_{};
  const GraphSegment* base_segment_ = nullptr;
  const GraphDeltaSnapshot* delta_snapshot_ = nullptr;

  GraphNodeDict extra_nodes_;
  GraphLabelDict extra_labels_;

  ankerl::unordered_dense::set<
      std::string, graph_detail::TransparentGraphStrHash, std::equal_to<>>
      suppressed_pks_;
  ankerl::unordered_dense::set<GraphEdgeId> suppressed_base_edges_;
  ankerl::unordered_dense::set<uint32_t> suppressed_delta_edges_;

  std::vector<GraphDeltaEdgeMeta> edges_;
  ankerl::unordered_dense::map<GraphVid, std::vector<GraphDeltaAdjEntry>>
      out_adj_;
  ankerl::unordered_dense::map<GraphVid, std::vector<GraphDeltaAdjEntry>>
      in_adj_;
};

// Compacts `base + base_tombstones + delta` at `compact_ts` into a fresh,
// canonical key-ordered `GraphSegment`:
//   - Includes every base or delta edge with `create_ts <= compact_ts` whose
//     effective `delete_ts` (capped at `UINT64_MAX` if `> compact_ts`) is
//     strictly `> safe_gc_ts`.
//   - Purges edges with `delete_ts <= safe_gc_ts` and automatically drops
//     orphaned vertices and unused labels when rebuilding dense dictionaries.
//   - When `min_visible_snapshot_ts > 0` and every surviving edge satisfies
//     `create_ts <= min_visible_snapshot_ts`, elides the per-edge
//     `edge_create_ts_` array via `GraphSegmentBuildOptions`.
[[nodiscard]] Result<GraphSegment> CompactGraphSegment(
    const GraphSegment& base, const GraphTombstoneMap* base_tombstones,
    const GraphDeltaStore* delta, uint64_t compact_ts, uint64_t safe_gc_ts,
    uint64_t min_visible_snapshot_ts = 0);

}  // namespace rocksql
