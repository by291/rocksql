#pragma once

// =============================================================================
// vector_index/hnsw_graph.hpp — Multi-Version Contiguous HNSW Graph & Cursor
// =============================================================================
//
// Implements a cache-friendly, multi-version Hierarchical Navigable Small World
// (HNSW) approximate nearest-neighbor graph for fixed-dimension `float32`
// vectors (`L2`, `COSINE`, and `IP` metrics):
//
//   - Flat Contiguous Vector Storage (Raw or Quantized):
//       All node vectors live in a single flat contiguous array selected by
//       `HnswVectorEncoding`:
//         - `FLOAT32_RAW`: `std::vector<float>` (`N * dim`, 4 B/dim)
//         - `FLOAT16`: `std::vector<uint16_t>` (`N * dim`, 2 B/dim)
//         - `SQ8_PER_VECTOR`: `std::vector<Sq8Header>` (`16 B/vec`) +
//           `std::vector<uint8_t>` (`N * dim`, 1 B/dim)
//         - `BINARY_1BIT`: `std::vector<uint64_t>` (`N * ceil(dim/64)` words)
//       For `COSINE`, vectors are L2-normalized prior to storage/quantization
//       (with a per-node `is_zero_norm_` byte) so every graph hop evaluates
//       directly without per-hop norm recomputation.
//   - Flat Fixed-Stride Layer-0 Adjacency:
//       Layer-0 neighbor lists live in one flat `uint32_t` array of stride
//       `1 + 2 * M` (`[degree, nbr_0, ..., nbr_{2M-1}]`), eliminating per-node
//       pointer chasing during the hot beam search.
//   - Full Multi-Version MVCC Visibility:
//       Each node carries `NodeMvccTs { insert_ts, delete_ts }` (+16 B/node).
//       Graph traversal visits all nodes (including logically deleted nodes) to
//       preserve connectivity, while `HnswSearchCursor` yields strictly nodes
//       satisfying `insert_ts <= read_ts && read_ts < delete_ts`. Physical
//       removal occurs only during `safe_gc_ts`-gated compaction when
//       `delete_ts <= safe_gc_ts`.
//   - Stateful Iterative Search (`HnswSearchCursor`):
//       Retains the Layer-0 candidate min-heap and visited bitset across
//       `NextBatch()` calls so selective filtered queries (`WHERE ... ORDER BY
//       emb <=> $1 LIMIT k`) expand incrementally without restarting search.
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "vector_index/vector_quant.hpp"

namespace rocksql {

// Vector payload encoding stored inside an `HnswGraph` and its `.hnsw` /
// `manifest.bin` byte-13 header slot.
enum class HnswVectorEncoding : uint8_t {
  FLOAT32_RAW = 0,
  FLOAT16 = 1,
  SQ8_PER_VECTOR = 2,
  BINARY_1BIT = 3,
};

// Maps catalog-level `VectorQuantization` to physical `HnswVectorEncoding`.
[[nodiscard]] inline constexpr HnswVectorEncoding EncodingFromQuantization(
    VectorQuantization quant) noexcept {
  switch (quant) {
    case VectorQuantization::NONE:
      return HnswVectorEncoding::FLOAT32_RAW;
    case VectorQuantization::FP16:
      return HnswVectorEncoding::FLOAT16;
    case VectorQuantization::SQ8:
      return HnswVectorEncoding::SQ8_PER_VECTOR;
    case VectorQuantization::BQ:
      return HnswVectorEncoding::BINARY_1BIT;
  }
  return HnswVectorEncoding::FLOAT32_RAW;
}

// Lightweight non-owning prepared query bundle evaluated against quantized or
// exact graph nodes during HNSW search and insertion.
struct HnswQueryView {
  const float* norm_query = nullptr;
  float query_sum = 0.0f;
  const uint64_t* bq_words = nullptr;
  bool query_zero_norm = false;
};

// Bundle of encoding-specific vector payload buffers passed into
// `HnswGraph::FromDeserialized`. Only the buffer(s) matching `encoding` are
// populated; all other vectors must be empty.
struct HnswDeserializedVectors {
  std::vector<float> vectors;
  std::vector<uint16_t> fp16_vectors;
  std::vector<vector_quant::Sq8Header> sq8_headers;
  std::vector<uint8_t> sq8_codes;
  std::vector<uint64_t> bq_words;
};

// Per-node MVCC visibility lifespan (`[insert_ts, delete_ts)`).
struct NodeMvccTs {
  uint64_t insert_ts = 0;
  uint64_t delete_ts = std::numeric_limits<uint64_t>::max();

  [[nodiscard]] bool VisibleAt(uint64_t read_ts) const noexcept {
    return insert_ts <= read_ts && read_ts < delete_ts;
  }
};

// One candidate yielded by `HnswSearchCursor::NextBatch`.
struct HnswCandidate {
  uint32_t node_id = 0;
  float graph_distance = 0.0f;
  std::string_view logical_pk;
};

class HnswGraph;

// Stateful Layer-0 best-first search cursor supporting incremental filtered
// nearest-neighbor expansion without restarting traversal from the entry point.
class HnswSearchCursor {
 public:
  HnswSearchCursor() = default;

  // Initializes the cursor against `graph` for `query` (must match
  // `graph->dim()`), MVCC snapshot `read_ts`, initial beam width `ef_search`,
  // and hard traversal bound `max_scan_tuples`.
  [[nodiscard]] Status Init(const HnswGraph* graph,
                            std::span<const float> query, uint64_t read_ts,
                            uint32_t ef_search, uint32_t max_scan_tuples);

  // Pulls up to `batch_size` additional MVCC-visible candidates ordered by
  // ascending graph distance into `out` (appended after clearing `out`).
  // Returns `false` when no more candidates remain (either graph exhausted or
  // `max_scan_tuples` budget reached).
  [[nodiscard]] bool NextBatch(size_t batch_size,
                               std::vector<HnswCandidate>* out);

  [[nodiscard]] uint32_t scanned_tuples() const noexcept {
    return scanned_tuples_;
  }

  // True iff the entire reachable Layer-0 component was exhausted (as opposed
  // to hitting `max_scan_tuples` with unexplored candidates still queued).
  [[nodiscard]] bool graph_exhausted() const noexcept {
    return initialized_ && pending_.empty() && deferred_.empty() &&
           buffered_pos_ >= buffered_.size();
  }

  // True iff the cursor cannot yield any more candidates (either exhausted or
  // `scanned_tuples_ >= max_scan_tuples_` with no buffered/deferred items left).
  [[nodiscard]] bool done() const noexcept {
    return !initialized_ ||
           (buffered_pos_ >= buffered_.size() && deferred_.empty() &&
            (pending_.empty() || scanned_tuples_ >= max_scan_tuples_));
  }

 private:
  struct HeapItem {
    float dist = 0.0f;
    uint32_t node_id = 0;
  };

  struct MinDistCmp {
    bool operator()(const HeapItem& a, const HeapItem& b) const noexcept {
      return a.dist > b.dist;
    }
  };

  void ExpandStep(size_t target_visible);
  [[nodiscard]] bool MarkVisited(uint32_t node_id) noexcept;

  const HnswGraph* graph_ = nullptr;
  std::vector<float> norm_query_;
  float query_sum_ = 0.0f;
  std::vector<uint64_t> query_bq_words_;
  bool query_zero_norm_ = false;
  uint64_t read_ts_ = 0;
  uint32_t ef_search_ = 40;
  uint32_t max_scan_tuples_ = 20000;
  uint32_t scanned_tuples_ = 0;
  bool initialized_ = false;

  // Compact 1-bit-per-node visited bitset (`ceil(N / 64)` uint64 words).
  std::vector<uint64_t> visited_bits_;

  // Layer-0 min-heap of unexplored candidate nodes (`pending_.front()` has the
  // smallest graph distance).
  std::vector<HeapItem> pending_;

  // Min-heap of already-expanded visible nodes deferred from earlier waves
  // because their distance exceeded that wave's cutoff; merged cleanly into
  // subsequent waves in strict ascending distance order.
  std::vector<HeapItem> deferred_;

  // Sorted buffer of visible candidates discovered during the current beam
  // expansion step and not yet handed to the caller.
  std::vector<HeapItem> buffered_;
  size_t buffered_pos_ = 0;
};

// Multi-version contiguous HNSW graph supporting incremental inserts, O(1)
// logical tombstone marking, GC-gated compaction, and binary persistence.
class HnswGraph {
 public:
  static constexpr uint32_t kInvalidNode = std::numeric_limits<uint32_t>::max();

  HnswGraph(uint16_t dim, VectorDistanceMetric metric, uint16_t m = 16,
            uint16_t ef_construction = 64,
            HnswVectorEncoding encoding = HnswVectorEncoding::FLOAT32_RAW);

  HnswGraph(const HnswGraph&) = delete;
  HnswGraph& operator=(const HnswGraph&) = delete;
  HnswGraph(HnswGraph&&) noexcept = default;
  HnswGraph& operator=(HnswGraph&&) noexcept = default;

  // --- Configuration & Inspection ------------------------------------------

  [[nodiscard]] uint16_t dim() const noexcept { return dim_; }
  [[nodiscard]] VectorDistanceMetric metric() const noexcept { return metric_; }
  [[nodiscard]] HnswVectorEncoding encoding() const noexcept {
    return encoding_;
  }
  [[nodiscard]] size_t bq_words_per_vec() const noexcept {
    return bq_words_per_vec_;
  }
  [[nodiscard]] uint16_t m() const noexcept { return m_; }
  [[nodiscard]] uint16_t m_max0() const noexcept { return m_max0_; }
  [[nodiscard]] uint16_t ef_construction() const noexcept {
    return ef_construction_;
  }
  [[nodiscard]] uint32_t entry_point() const noexcept { return entry_point_; }
  [[nodiscard]] int max_level() const noexcept { return max_level_; }
  [[nodiscard]] uint32_t num_nodes() const noexcept {
    return static_cast<uint32_t>(node_mvcc_.size());
  }
  [[nodiscard]] uint64_t live_count() const noexcept { return live_count_; }
  [[nodiscard]] uint64_t deleted_count() const noexcept {
    return deleted_count_;
  }

  // Returns approximate resident heap footprint in bytes for `RootMemoryPool`
  // `VECTOR_INDEX` budget governance.
  [[nodiscard]] uint64_t EstimatedMemoryBytes() const noexcept;

  // --- Mutations -----------------------------------------------------------

  // Inserts a new vector version for `logical_pk` at `insert_ts`. If
  // `logical_pk` currently has a live node, that prior node's `delete_ts` is
  // stamped to `insert_ts` (preserving multi-version visibility for older
  // snapshots with `read_ts < insert_ts`).
  [[nodiscard]] Status Insert(std::string_view logical_pk,
                              std::span<const float> vec, uint64_t insert_ts);

  // Marks the currently live node for `logical_pk` as deleted at `delete_ts`.
  // Safe no-op if `logical_pk` has no live node in the graph.
  void MarkDeleted(std::string_view logical_pk, uint64_t delete_ts);

  // Rebuilds a compacted copy of this graph retaining strictly nodes that may
  // still be visible to snapshots with `read_ts >= safe_gc_ts` (i.e.,
  // `node.delete_ts > safe_gc_ts`). Preserves exact `(insert_ts, delete_ts)`
  // pairs for surviving historical versions so active snapshots remain intact.
  [[nodiscard]] Result<HnswGraph> Compact(uint64_t safe_gc_ts) const;

  // --- Read / Distance Accessors (Thread-Safe on Immutable/Shared Lock) ----

  [[nodiscard]] float ComputeGraphDistance(const HnswQueryView& query,
                                           uint32_t node_id) const noexcept;

  // Convenience overload constructing a temporary `HnswQueryView` from a
  // pre-normalized float32 query vector.
  [[nodiscard]] float ComputeGraphDistance(const float* norm_query,
                                           bool query_zero_norm,
                                           uint32_t node_id) const noexcept;

  [[nodiscard]] const float* NodeVector(uint32_t node_id) const noexcept {
    return vectors_.data() + static_cast<size_t>(node_id) * dim_;
  }

  [[nodiscard]] const uint16_t* NodeFp16Vector(
      uint32_t node_id) const noexcept {
    return fp16_vectors_.data() + static_cast<size_t>(node_id) * dim_;
  }

  [[nodiscard]] const vector_quant::Sq8Header& NodeSq8Header(
      uint32_t node_id) const noexcept {
    return sq8_headers_[node_id];
  }

  [[nodiscard]] const uint8_t* NodeSq8Codes(uint32_t node_id) const noexcept {
    return sq8_codes_.data() + static_cast<size_t>(node_id) * dim_;
  }

  [[nodiscard]] const uint64_t* NodeBqWords(uint32_t node_id) const noexcept {
    return bq_words_.data() + static_cast<size_t>(node_id) * bq_words_per_vec_;
  }

  [[nodiscard]] bool NodeIsZeroNorm(uint32_t node_id) const noexcept {
    return is_zero_norm_[node_id] != 0;
  }

  [[nodiscard]] const NodeMvccTs& NodeMvcc(uint32_t node_id) const noexcept {
    return node_mvcc_[node_id];
  }

  [[nodiscard]] std::string_view NodePk(uint32_t node_id) const noexcept {
    return pk_keys_[node_id];
  }

  [[nodiscard]] uint32_t NodeLevel(uint32_t node_id) const noexcept {
    return node_levels_[node_id];
  }

  // Returns a span over the Layer-0 neighbors of `node_id`.
  [[nodiscard]] std::span<const uint32_t> Level0Neighbors(
      uint32_t node_id) const noexcept {
    const size_t base = static_cast<size_t>(node_id) * level0_stride_;
    const uint32_t deg = level0_links_[base];
    return std::span<const uint32_t>(level0_links_.data() + base + 1u, deg);
  }

  // Returns a span over the neighbors of `node_id` at `level >= 1`.
  [[nodiscard]] std::span<const uint32_t> UpperNeighbors(
      uint32_t node_id, uint32_t level) const noexcept {
    const auto& layers = upper_links_[node_id];
    if (level == 0 || level > layers.size()) {
      return {};
    }
    return layers[level - 1u];
  }

  // Direct accessors used by `hnsw_format.{hpp,cpp}` serialization & loading.
  [[nodiscard]] const std::vector<float>& vectors_raw() const noexcept {
    return vectors_;
  }
  [[nodiscard]] const std::vector<uint16_t>& fp16_vectors_raw() const noexcept {
    return fp16_vectors_;
  }
  [[nodiscard]] const std::vector<vector_quant::Sq8Header>& sq8_headers_raw()
      const noexcept {
    return sq8_headers_;
  }
  [[nodiscard]] const std::vector<uint8_t>& sq8_codes_raw() const noexcept {
    return sq8_codes_;
  }
  [[nodiscard]] const std::vector<uint64_t>& bq_words_raw() const noexcept {
    return bq_words_;
  }
  [[nodiscard]] const std::vector<uint8_t>& is_zero_norm_raw() const noexcept {
    return is_zero_norm_;
  }
  [[nodiscard]] const std::vector<uint32_t>& level0_links_raw() const noexcept {
    return level0_links_;
  }
  [[nodiscard]] const std::vector<uint32_t>& node_levels_raw() const noexcept {
    return node_levels_;
  }
  [[nodiscard]] const std::vector<std::vector<std::vector<uint32_t>>>&
  upper_links_raw() const noexcept {
    return upper_links_;
  }
  [[nodiscard]] const std::vector<NodeMvccTs>& node_mvcc_raw() const noexcept {
    return node_mvcc_;
  }
  [[nodiscard]] const std::vector<std::string>& pk_keys_raw() const noexcept {
    return pk_keys_;
  }

  // Restores a validated graph directly from deserialized sections (used by
  // `LoadGraphFromFile`). Rebuilds `live_pk_to_node_` and verifies invariants.
  [[nodiscard]] static Result<HnswGraph> FromDeserialized(
      uint16_t dim, VectorDistanceMetric metric, HnswVectorEncoding encoding,
      uint16_t m, uint16_t ef_construction, uint32_t entry_point, int max_level,
      HnswDeserializedVectors vec_payload, std::vector<uint8_t> is_zero_norm,
      std::vector<uint32_t> level0_links, std::vector<uint32_t> node_levels,
      std::vector<std::vector<std::vector<uint32_t>>> upper_links,
      std::vector<NodeMvccTs> node_mvcc, std::vector<std::string> pk_keys);

 private:
  friend class HnswSearchCursor;

  struct DistNode {
    float dist = 0.0f;
    uint32_t id = 0;
  };

  struct TransparentStringHash {
    using is_transparent = void;
    using is_avalanching = void;
    [[nodiscard]] uint64_t operator()(std::string_view sv) const noexcept {
      return ankerl::unordered_dense::hash<std::string_view>{}(sv);
    }
  };

  [[nodiscard]] uint32_t SampleNodeLevel(uint32_t node_id) const noexcept;
  [[nodiscard]] float NodePairDistance(uint32_t a, uint32_t b) const noexcept;
  [[nodiscard]] uint32_t GreedySearchLayer(const HnswQueryView& query,
                                           uint32_t ep,
                                           uint32_t level) const noexcept;
  [[nodiscard]] uint32_t GreedySearchLayerFromNode(
      uint32_t query_node_id, uint32_t ep, uint32_t level) const noexcept;
  [[nodiscard]] std::vector<DistNode> SearchLayerForInsert(
      const HnswQueryView& query, uint32_t ep, uint32_t ef,
      uint32_t level) const;
  [[nodiscard]] std::vector<DistNode> SearchLayerForInsertFromNode(
      uint32_t query_node_id, uint32_t ep, uint32_t ef, uint32_t level) const;
  void LinkInsertedNode(uint32_t new_id, uint32_t new_level,
                        const HnswQueryView* query_opt);
  void InsertFromExistingNode(const HnswGraph& src, uint32_t old_id,
                              uint64_t insert_ts);
  [[nodiscard]] std::vector<uint32_t> SelectNeighborsHeuristic(
      const std::vector<DistNode>& candidates, uint32_t max_conn) const;
  void SetNeighbors(uint32_t node_id, uint32_t level,
                    std::span<const uint32_t> nbrs);
  void AddBidirectionalEdge(uint32_t from_id, uint32_t to_id, uint32_t level);

  uint16_t dim_ = 0;
  VectorDistanceMetric metric_ = VectorDistanceMetric::L2;
  HnswVectorEncoding encoding_ = HnswVectorEncoding::FLOAT32_RAW;
  size_t bq_words_per_vec_ = 0;
  uint16_t m_ = 16;
  uint16_t m_max0_ = 32;
  uint16_t ef_construction_ = 64;
  size_t level0_stride_ = 33;
  double level_mult_ = 0.0;

  uint32_t entry_point_ = kInvalidNode;
  int max_level_ = -1;
  uint64_t live_count_ = 0;
  uint64_t deleted_count_ = 0;

  // Core flat contiguous graph arrays (strictly one vector storage variant is
  // populated based on `encoding_`).
  std::vector<float> vectors_;
  std::vector<uint16_t> fp16_vectors_;
  std::vector<vector_quant::Sq8Header> sq8_headers_;
  std::vector<uint8_t> sq8_codes_;
  std::vector<uint64_t> bq_words_;
  std::vector<uint8_t> is_zero_norm_;
  std::vector<uint32_t> level0_links_;
  std::vector<uint32_t> node_levels_;
  std::vector<std::vector<std::vector<uint32_t>>> upper_links_;
  std::vector<NodeMvccTs> node_mvcc_;
  std::vector<std::string> pk_keys_;

  // Maps each currently live logical PK -> latest active `node_id` for O(1)
  // delete/update tombstone stamping.
  ankerl::unordered_dense::map<std::string, uint32_t, TransparentStringHash,
                               std::equal_to<>>
      live_pk_to_node_;

  // Reusable visited-tag scratch buffer for single-writer `Insert()` calls so
  // construction incurs zero per-insert allocations.
  mutable std::vector<uint32_t> insert_visited_tag_;
  mutable uint32_t insert_visited_epoch_ = 0;
};

}  // namespace rocksql
