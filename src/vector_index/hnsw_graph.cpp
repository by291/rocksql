// =============================================================================
// vector_index/hnsw_graph.cpp — Multi-Version Contiguous HNSW Graph & Cursor
// =============================================================================

#include "vector_index/hnsw_graph.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <queue>

#include "common/types/vector_ops.hpp"

namespace rocksql {
namespace {

constexpr float kPosInf = std::numeric_limits<float>::infinity();

// Prepares a query vector for internal HNSW distance evaluation. For `COSINE`,
// unit-normalizes the vector so every graph hop executes a single SIMD dot
// product (`1.0f - dot`). Sets `*is_zero_norm` when L2 norm is zero.
void PrepareVectorForMetric(std::span<const float> src,
                            VectorDistanceMetric metric,
                            std::vector<float>* dst, bool* is_zero_norm) {
  const size_t dim = src.size();
  dst->assign(src.begin(), src.end());
  *is_zero_norm = false;

  if (metric != VectorDistanceMetric::COSINE) {
    return;
  }

  if (!vector_ops::NormalizeL2(src.data(), dst->data(), dim)) {
    *is_zero_norm = true;
  }
}

// Fast splitmix64 deterministic PRNG producing a uniform `(0, 1]` double for
// reproducible HNSW level sampling without mutable RNG contention.
[[nodiscard]] double DeterministicUniform01(uint64_t seed) noexcept {
  uint64_t z = seed + 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31u);
  // Map top 53 bits to `(0, 1]` so `std::log(u)` never sees 0.0.
  constexpr double kInv2Pow53 = 1.0 / 9007199254740992.0;
  const uint64_t mantissa = (z >> 11u) | 1ULL;
  return static_cast<double>(mantissa) * kInv2Pow53;
}

}  // namespace

// =============================================================================
// HnswGraph Construction & Accounting
// =============================================================================

HnswGraph::HnswGraph(uint16_t dim, VectorDistanceMetric metric, uint16_t m,
                     uint16_t ef_construction)
    : dim_(dim),
      metric_(metric),
      m_(std::max<uint16_t>(2u, m)),
      m_max0_(static_cast<uint16_t>(std::max<uint16_t>(2u, m) * 2u)),
      ef_construction_(std::max<uint16_t>(4u, ef_construction)),
      level0_stride_(static_cast<size_t>(m_max0_) + 1u),
      level_mult_(1.0 / std::log(static_cast<double>(m_))) {}

uint64_t HnswGraph::EstimatedMemoryBytes() const noexcept {
  uint64_t bytes = sizeof(HnswGraph);
  bytes += vectors_.capacity() * sizeof(float);
  bytes += is_zero_norm_.capacity() * sizeof(uint8_t);
  bytes += level0_links_.capacity() * sizeof(uint32_t);
  bytes += node_levels_.capacity() * sizeof(uint32_t);
  bytes += node_mvcc_.capacity() * sizeof(NodeMvccTs);
  bytes += pk_keys_.capacity() * sizeof(std::string);
  for (const std::string& pk : pk_keys_) {
    bytes += pk.capacity();
  }
  bytes += upper_links_.capacity() * sizeof(std::vector<std::vector<uint32_t>>);
  for (const auto& node_layers : upper_links_) {
    bytes += node_layers.capacity() * sizeof(std::vector<uint32_t>);
    for (const auto& nbrs : node_layers) {
      bytes += nbrs.capacity() * sizeof(uint32_t);
    }
  }
  bytes += live_pk_to_node_.bucket_count() * 32u;
  bytes += insert_visited_tag_.capacity() * sizeof(uint32_t);
  return bytes;
}

uint32_t HnswGraph::SampleNodeLevel(uint32_t node_id) const noexcept {
  const double u = DeterministicUniform01(static_cast<uint64_t>(node_id) + 1u);
  const double raw = -std::log(u) * level_mult_;
  if (!(raw > 0.0)) {
    return 0;
  }
  // Cap maximum level at 31 to bound upper-layer memory and descent loops.
  return std::min<uint32_t>(31u, static_cast<uint32_t>(raw));
}

float HnswGraph::ComputeGraphDistance(const float* norm_query,
                                      bool query_zero_norm,
                                      uint32_t node_id) const noexcept {
  const float* vec = NodeVector(node_id);
  switch (metric_) {
    case VectorDistanceMetric::L2:
      return static_cast<float>(
          vector_ops::L2DistanceSq(norm_query, vec, dim_));

    case VectorDistanceMetric::COSINE:
      if (query_zero_norm || is_zero_norm_[node_id] != 0) {
        return kPosInf;
      }
      return static_cast<float>(
          1.0 - vector_ops::InnerProduct(norm_query, vec, dim_));

    case VectorDistanceMetric::IP:
      return static_cast<float>(
          -vector_ops::InnerProduct(norm_query, vec, dim_));
  }
  return kPosInf;
}

float HnswGraph::NodePairDistance(uint32_t a, uint32_t b) const noexcept {
  return ComputeGraphDistance(NodeVector(a), is_zero_norm_[a] != 0, b);
}

// =============================================================================
// HNSW Search Primitives (Greedy Upper Descent + Beam Search + Heuristic)
// =============================================================================

uint32_t HnswGraph::GreedySearchLayer(const float* norm_query,
                                      bool query_zero_norm, uint32_t ep,
                                      uint32_t level) const noexcept {
  uint32_t cur = ep;
  float cur_dist = ComputeGraphDistance(norm_query, query_zero_norm, cur);

  for (;;) {
    bool improved = false;
    const std::span<const uint32_t> nbrs =
        (level == 0) ? Level0Neighbors(cur) : UpperNeighbors(cur, level);
    for (uint32_t nbr : nbrs) {
      const float d = ComputeGraphDistance(norm_query, query_zero_norm, nbr);
      if (d < cur_dist) {
        cur = nbr;
        cur_dist = d;
        improved = true;
      }
    }
    if (!improved) {
      break;
    }
  }
  return cur;
}

std::vector<HnswGraph::DistNode> HnswGraph::SearchLayerForInsert(
    const float* norm_query, bool query_zero_norm, uint32_t ep, uint32_t ef,
    uint32_t level) const {
  const size_t n = node_mvcc_.size();
  if (insert_visited_tag_.size() < n) {
    insert_visited_tag_.resize(n, 0);
  }
  if (++insert_visited_epoch_ == 0) {
    std::fill(insert_visited_tag_.begin(), insert_visited_tag_.end(), 0);
    insert_visited_epoch_ = 1;
  }
  const uint32_t tag = insert_visited_epoch_;

  auto min_cmp = [](const DistNode& a, const DistNode& b) noexcept {
    return a.dist > b.dist;
  };
  auto max_cmp = [](const DistNode& a, const DistNode& b) noexcept {
    return a.dist < b.dist;
  };

  std::priority_queue<DistNode, std::vector<DistNode>, decltype(min_cmp)>
      candidates(min_cmp);
  std::priority_queue<DistNode, std::vector<DistNode>, decltype(max_cmp)> top_w(
      max_cmp);

  const float ep_dist = ComputeGraphDistance(norm_query, query_zero_norm, ep);
  insert_visited_tag_[ep] = tag;
  candidates.push(DistNode{ep_dist, ep});
  top_w.push(DistNode{ep_dist, ep});

  while (!candidates.empty()) {
    const DistNode cur = candidates.top();
    candidates.pop();

    const float worst_dist = top_w.top().dist;
    if (cur.dist > worst_dist && top_w.size() >= ef) {
      break;
    }

    const std::span<const uint32_t> nbrs =
        (level == 0) ? Level0Neighbors(cur.id) : UpperNeighbors(cur.id, level);
    for (uint32_t nbr : nbrs) {
      if (insert_visited_tag_[nbr] == tag) {
        continue;
      }
      insert_visited_tag_[nbr] = tag;

      const float d = ComputeGraphDistance(norm_query, query_zero_norm, nbr);
      if (top_w.size() < ef || d < top_w.top().dist) {
        candidates.push(DistNode{d, nbr});
        top_w.push(DistNode{d, nbr});
        if (top_w.size() > ef) {
          top_w.pop();
        }
      }
    }
  }

  std::vector<DistNode> result;
  result.reserve(top_w.size());
  while (!top_w.empty()) {
    result.push_back(top_w.top());
    top_w.pop();
  }
  std::sort(result.begin(), result.end(),
            [](const DistNode& a, const DistNode& b) noexcept {
              if (a.dist != b.dist) {
                return a.dist < b.dist;
              }
              return a.id < b.id;
            });
  return result;
}

std::vector<uint32_t> HnswGraph::SelectNeighborsHeuristic(
    const std::vector<DistNode>& candidates, uint32_t max_conn) const {
  if (candidates.size() <= max_conn) {
    std::vector<uint32_t> out;
    out.reserve(candidates.size());
    for (const DistNode& c : candidates) {
      out.push_back(c.id);
    }
    return out;
  }

  // Malkov & Yashunin Algorithm 4 (`SELECT-NEIGHBORS-HEURISTIC` with
  // `keepPrunedConnections = true`): prefer angularly diverse neighbors, then
  // backfill with the closest discarded candidates so degree stays high.
  std::vector<uint32_t> selected;
  selected.reserve(max_conn);
  std::vector<uint32_t> discarded;
  discarded.reserve(candidates.size());

  for (const DistNode& cand : candidates) {
    if (selected.size() >= max_conn) {
      break;
    }

    bool diverse = true;
    for (uint32_t chosen_id : selected) {
      if (NodePairDistance(cand.id, chosen_id) < cand.dist) {
        diverse = false;
        break;
      }
    }

    if (diverse) {
      selected.push_back(cand.id);
    } else {
      discarded.push_back(cand.id);
    }
  }

  for (uint32_t disc_id : discarded) {
    if (selected.size() >= max_conn) {
      break;
    }
    selected.push_back(disc_id);
  }
  return selected;
}

void HnswGraph::SetNeighbors(uint32_t node_id, uint32_t level,
                             std::span<const uint32_t> nbrs) {
  if (level == 0) {
    const size_t base = static_cast<size_t>(node_id) * level0_stride_;
    const uint32_t count =
        static_cast<uint32_t>(std::min<size_t>(nbrs.size(), m_max0_));
    level0_links_[base] = count;
    if (count > 0) {
      std::memcpy(level0_links_.data() + base + 1u, nbrs.data(),
                  static_cast<size_t>(count) * sizeof(uint32_t));
    }
    return;
  }

  auto& layer_vec = upper_links_[node_id][level - 1u];
  const size_t count = std::min<size_t>(nbrs.size(), m_);
  layer_vec.assign(nbrs.begin(), nbrs.begin() + static_cast<ptrdiff_t>(count));
}

void HnswGraph::AddBidirectionalEdge(uint32_t from_id, uint32_t to_id,
                                     uint32_t level) {
  const uint32_t max_conn = (level == 0) ? m_max0_ : m_;
  const std::span<const uint32_t> existing =
      (level == 0) ? Level0Neighbors(to_id) : UpperNeighbors(to_id, level);

  // Deduplicate if already linked.
  for (uint32_t nbr : existing) {
    if (nbr == from_id) {
      return;
    }
  }

  if (existing.size() < max_conn) {
    if (level == 0) {
      const size_t base = static_cast<size_t>(to_id) * level0_stride_;
      const uint32_t deg = level0_links_[base];
      level0_links_[base + 1u + deg] = from_id;
      level0_links_[base] = deg + 1u;
    } else {
      upper_links_[to_id][level - 1u].push_back(from_id);
    }
    return;
  }

  // Neighbor list full: shrink via `SELECT-NEIGHBORS-HEURISTIC` centered on
  // `to_id` so bidirectional graph navigability stays balanced.
  std::vector<DistNode> cands;
  cands.reserve(existing.size() + 1u);
  for (uint32_t nbr : existing) {
    cands.push_back(DistNode{NodePairDistance(to_id, nbr), nbr});
  }
  cands.push_back(DistNode{NodePairDistance(to_id, from_id), from_id});
  std::sort(cands.begin(), cands.end(),
            [](const DistNode& a, const DistNode& b) noexcept {
              if (a.dist != b.dist) {
                return a.dist < b.dist;
              }
              return a.id < b.id;
            });

  const std::vector<uint32_t> pruned =
      SelectNeighborsHeuristic(cands, max_conn);
  SetNeighbors(to_id, level, pruned);
}

// =============================================================================
// Insert, Delete, Compaction & Persistence Restoration
// =============================================================================

Status HnswGraph::Insert(std::string_view logical_pk,
                         std::span<const float> vec, uint64_t insert_ts) {
  if (vec.size() != dim_) {
    return Status::Errorf(SqlState::DATA_EXCEPTION,
                          "HnswGraph::Insert dimension mismatch: expected {}, "
                          "got {}",
                          dim_, vec.size());
  }

  // Stamp `delete_ts` on any prior live version of this primary key to
  // preserve multi-version MVCC visibility for older snapshots.
  if (auto it = live_pk_to_node_.find(logical_pk);
      it != live_pk_to_node_.end()) {
    const uint32_t old_id = it->second;
    if (node_mvcc_[old_id].delete_ts == std::numeric_limits<uint64_t>::max()) {
      node_mvcc_[old_id].delete_ts = insert_ts;
      --live_count_;
      ++deleted_count_;
    }
  }

  const uint32_t new_id = static_cast<uint32_t>(node_mvcc_.size());
  const uint32_t new_level = SampleNodeLevel(new_id);

  std::vector<float> prepared;
  bool zero_norm = false;
  PrepareVectorForMetric(vec, metric_, &prepared, &zero_norm);

  vectors_.insert(vectors_.end(), prepared.begin(), prepared.end());
  is_zero_norm_.push_back(zero_norm ? 1u : 0u);
  level0_links_.resize(static_cast<size_t>(new_id + 1u) * level0_stride_, 0);
  node_levels_.push_back(new_level);
  upper_links_.emplace_back(new_level);
  node_mvcc_.push_back(
      NodeMvccTs{insert_ts, std::numeric_limits<uint64_t>::max()});
  pk_keys_.emplace_back(logical_pk);
  live_pk_to_node_[pk_keys_.back()] = new_id;
  ++live_count_;

  // First node in the graph establishes the entry point directly.
  if (entry_point_ == kInvalidNode) {
    entry_point_ = new_id;
    max_level_ = static_cast<int>(new_level);
    return Status::Ok();
  }

  const float* new_vec = NodeVector(new_id);
  uint32_t cur_ep = entry_point_;

  // Phase 1: Greedy descent through upper layers strictly above `new_level`.
  for (int l = max_level_; l > static_cast<int>(new_level); --l) {
    cur_ep =
        GreedySearchLayer(new_vec, zero_norm, cur_ep, static_cast<uint32_t>(l));
  }

  // Phase 2: Beam search (`ef_construction_`) + heuristic linking from
  // `min(new_level, max_level_)` down to Layer 0.
  const int top_link_level = std::min(static_cast<int>(new_level), max_level_);
  for (int l = top_link_level; l >= 0; --l) {
    const uint32_t ulevel = static_cast<uint32_t>(l);
    const std::vector<DistNode> cands = SearchLayerForInsert(
        new_vec, zero_norm, cur_ep, ef_construction_, ulevel);
    if (!cands.empty()) {
      cur_ep = cands.front().id;
    }

    const uint32_t max_conn = (ulevel == 0) ? m_max0_ : m_;
    const std::vector<uint32_t> selected =
        SelectNeighborsHeuristic(cands, max_conn);
    SetNeighbors(new_id, ulevel, selected);

    for (uint32_t nbr : selected) {
      AddBidirectionalEdge(new_id, nbr, ulevel);
    }
  }

  if (static_cast<int>(new_level) > max_level_) {
    entry_point_ = new_id;
    max_level_ = static_cast<int>(new_level);
  }

  return Status::Ok();
}

void HnswGraph::MarkDeleted(std::string_view logical_pk, uint64_t delete_ts) {
  auto it = live_pk_to_node_.find(logical_pk);
  if (it == live_pk_to_node_.end()) {
    return;
  }

  const uint32_t node_id = it->second;
  if (node_mvcc_[node_id].delete_ts == std::numeric_limits<uint64_t>::max()) {
    node_mvcc_[node_id].delete_ts = delete_ts;
    --live_count_;
    ++deleted_count_;
  }
  live_pk_to_node_.erase(it);
}

Result<HnswGraph> HnswGraph::Compact(uint64_t safe_gc_ts) const {
  HnswGraph compacted(dim_, metric_, m_, ef_construction_);

  // Collect surviving nodes (`delete_ts > safe_gc_ts`) sorted by ascending
  // `insert_ts` so multi-version chains for the same PK replay chronologically
  // and preserve exact `(insert_ts, delete_ts)` spans.
  std::vector<uint32_t> survivors;
  survivors.reserve(node_mvcc_.size());
  for (uint32_t id = 0; id < node_mvcc_.size(); ++id) {
    if (node_mvcc_[id].delete_ts > safe_gc_ts) {
      survivors.push_back(id);
    }
  }

  std::stable_sort(survivors.begin(), survivors.end(),
                   [this](uint32_t a, uint32_t b) noexcept {
                     return node_mvcc_[a].insert_ts < node_mvcc_[b].insert_ts;
                   });

  for (uint32_t old_id : survivors) {
    const NodeMvccTs& ts = node_mvcc_[old_id];
    const std::span<const float> raw_vec(NodeVector(old_id), dim_);
    if (Status st = compacted.Insert(pk_keys_[old_id], raw_vec, ts.insert_ts);
        !st.ok()) {
      return st;
    }
    // Restore finite `delete_ts` for surviving historical versions whose
    // deletion occurred strictly after `safe_gc_ts`.
    if (ts.delete_ts != std::numeric_limits<uint64_t>::max()) {
      const uint32_t new_id = compacted.num_nodes() - 1u;
      if (compacted.node_mvcc_[new_id].delete_ts ==
          std::numeric_limits<uint64_t>::max()) {
        compacted.node_mvcc_[new_id].delete_ts = ts.delete_ts;
        --compacted.live_count_;
        ++compacted.deleted_count_;
        if (auto it = compacted.live_pk_to_node_.find(pk_keys_[old_id]);
            it != compacted.live_pk_to_node_.end() && it->second == new_id) {
          compacted.live_pk_to_node_.erase(it);
        }
      }
    }
  }

  return compacted;
}

Result<HnswGraph> HnswGraph::FromDeserialized(
    uint16_t dim, VectorDistanceMetric metric, uint16_t m,
    uint16_t ef_construction, uint32_t entry_point, int max_level,
    std::vector<float> vectors, std::vector<uint8_t> is_zero_norm,
    std::vector<uint32_t> level0_links, std::vector<uint32_t> node_levels,
    std::vector<std::vector<std::vector<uint32_t>>> upper_links,
    std::vector<NodeMvccTs> node_mvcc, std::vector<std::string> pk_keys) {
  HnswGraph g(dim, metric, m, ef_construction);
  const size_t n = node_mvcc.size();

  if (dim == 0 || vectors.size() != n * dim || is_zero_norm.size() != n ||
      level0_links.size() != n * g.level0_stride_ || node_levels.size() != n ||
      upper_links.size() != n || pk_keys.size() != n) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HnswGraph::FromDeserialized section size mismatch");
  }
  if (n > 0 && entry_point >= n) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HnswGraph::FromDeserialized entry_point out of "
                         "bounds");
  }

  // Validate neighbor bounds so corrupted files can never cause out-of-bounds
  // reads during traversal.
  for (size_t i = 0; i < n; ++i) {
    const size_t base = i * g.level0_stride_;
    const uint32_t deg = level0_links[base];
    if (deg > g.m_max0_) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "HnswGraph::FromDeserialized Layer-0 degree "
                           "exceeds 2*M");
    }
    for (uint32_t j = 0; j < deg; ++j) {
      if (level0_links[base + 1u + j] >= n) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "HnswGraph::FromDeserialized Layer-0 neighbor out "
                             "of bounds");
      }
    }
    if (upper_links[i].size() != node_levels[i]) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "HnswGraph::FromDeserialized upper_links level "
                           "mismatch");
    }
    for (const auto& layer : upper_links[i]) {
      for (uint32_t nbr : layer) {
        if (nbr >= n) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "HnswGraph::FromDeserialized upper neighbor out "
                               "of bounds");
        }
      }
    }
  }

  g.entry_point_ = (n == 0) ? kInvalidNode : entry_point;
  g.max_level_ = (n == 0) ? -1 : max_level;
  g.vectors_ = std::move(vectors);
  g.is_zero_norm_ = std::move(is_zero_norm);
  g.level0_links_ = std::move(level0_links);
  g.node_levels_ = std::move(node_levels);
  g.upper_links_ = std::move(upper_links);
  g.node_mvcc_ = std::move(node_mvcc);
  g.pk_keys_ = std::move(pk_keys);

  g.live_count_ = 0;
  g.deleted_count_ = 0;
  g.live_pk_to_node_.reserve(n);
  for (uint32_t i = 0; i < n; ++i) {
    if (g.node_mvcc_[i].delete_ts == std::numeric_limits<uint64_t>::max()) {
      ++g.live_count_;
      g.live_pk_to_node_[g.pk_keys_[i]] = i;
    } else {
      ++g.deleted_count_;
    }
  }

  return g;
}

// =============================================================================
// HnswSearchCursor — Stateful Iterative Filtered Layer-0 Search
// =============================================================================

Status HnswSearchCursor::Init(const HnswGraph* graph,
                              std::span<const float> query, uint64_t read_ts,
                              uint32_t ef_search, uint32_t max_scan_tuples) {
  if (graph == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "HnswSearchCursor::Init null graph");
  }
  if (query.size() != graph->dim()) {
    return Status::Errorf(SqlState::DATA_EXCEPTION,
                          "HnswSearchCursor::Init dimension mismatch: expected "
                          "{}, got {}",
                          graph->dim(), query.size());
  }

  graph_ = graph;
  read_ts_ = read_ts;
  ef_search_ = std::max<uint32_t>(1u, ef_search);
  max_scan_tuples_ = std::max<uint32_t>(1u, max_scan_tuples);
  scanned_tuples_ = 0;
  pending_.clear();
  deferred_.clear();
  buffered_.clear();
  buffered_pos_ = 0;
  initialized_ = true;

  const uint32_t n = graph_->num_nodes();
  if (n == 0 || graph_->entry_point() == HnswGraph::kInvalidNode) {
    visited_bits_.clear();
    return Status::Ok();
  }

  PrepareVectorForMetric(query, graph_->metric(), &norm_query_,
                         &query_zero_norm_);

  // Greedy descent through upper layers (`max_level_` down to 1) to locate a
  // strong Layer-0 entry point.
  uint32_t ep = graph_->entry_point();
  for (int l = graph_->max_level(); l >= 1; --l) {
    ep = graph_->GreedySearchLayer(norm_query_.data(), query_zero_norm_, ep,
                                   static_cast<uint32_t>(l));
  }

  visited_bits_.assign((static_cast<size_t>(n) + 63u) / 64u, 0);
  (void)MarkVisited(ep);

  const float ep_dist =
      graph_->ComputeGraphDistance(norm_query_.data(), query_zero_norm_, ep);
  pending_.push_back(HeapItem{ep_dist, ep});
  return Status::Ok();
}

bool HnswSearchCursor::MarkVisited(uint32_t node_id) noexcept {
  const size_t word = static_cast<size_t>(node_id) >> 6u;
  const uint64_t mask = uint64_t{1} << (node_id & 63u);
  if ((visited_bits_[word] & mask) != 0) {
    return false;
  }
  visited_bits_[word] |= mask;
  return true;
}

void HnswSearchCursor::ExpandStep(size_t target_visible) {
  buffered_.clear();
  buffered_pos_ = 0;

  if (pending_.empty() || scanned_tuples_ >= max_scan_tuples_) {
    return;
  }

  // Expand best-first until we have explored at least `beam_width` hops (on
  // the first call, `max(ef_search_, target_visible)`) and collected at least
  // `target_visible` MVCC-visible candidates, or until `pending_` drains or
  // `max_scan_tuples_` is reached.
  const size_t desired_visible = std::max<size_t>(
      target_visible, (scanned_tuples_ == 0) ? ef_search_ : target_visible);

  auto max_cmp = [](const HeapItem& a, const HeapItem& b) noexcept {
    return a.dist < b.dist;
  };
  std::priority_queue<HeapItem, std::vector<HeapItem>, decltype(max_cmp)>
      window(max_cmp);

  // Pull previously deferred visible nodes into `window` up to `desired_visible`
  // so closer deferred items compete fairly with unexplored `pending_` nodes.
  while (!deferred_.empty() && (window.size() < desired_visible ||
                                deferred_.front().dist < window.top().dist)) {
    std::pop_heap(deferred_.begin(), deferred_.end(), MinDistCmp{});
    const HeapItem item = deferred_.back();
    deferred_.pop_back();
    window.push(item);
    if (window.size() > desired_visible) {
      deferred_.push_back(window.top());
      std::push_heap(deferred_.begin(), deferred_.end(), MinDistCmp{});
      window.pop();
      break;
    }
  }

  while (!pending_.empty() && scanned_tuples_ < max_scan_tuples_) {
    // Stop early before popping if the best remaining unexplored node is
    // already farther than the worst visible node in our current full wave.
    if (window.size() >= desired_visible &&
        pending_.front().dist > window.top().dist) {
      break;
    }

    std::pop_heap(pending_.begin(), pending_.end(), MinDistCmp{});
    const HeapItem cur = pending_.back();
    pending_.pop_back();
    ++scanned_tuples_;

    if (graph_->NodeMvcc(cur.node_id).VisibleAt(read_ts_)) {
      window.push(cur);
      if (window.size() > desired_visible) {
        deferred_.push_back(window.top());
        std::push_heap(deferred_.begin(), deferred_.end(), MinDistCmp{});
        window.pop();
      }
    }

    const std::span<const uint32_t> nbrs = graph_->Level0Neighbors(cur.node_id);
    for (uint32_t nbr : nbrs) {
      if (!MarkVisited(nbr)) {
        continue;
      }
      const float d = graph_->ComputeGraphDistance(norm_query_.data(),
                                                   query_zero_norm_, nbr);
      pending_.push_back(HeapItem{d, nbr});
      std::push_heap(pending_.begin(), pending_.end(), MinDistCmp{});
    }

    // Stop this incremental beam wave once we hold `desired_visible` visible
    // results and the best remaining unexplored node is already farther than
    // the worst visible node in our current wave.
    if (window.size() >= desired_visible && !pending_.empty() &&
        pending_.front().dist > window.top().dist) {
      break;
    }
  }

  buffered_.reserve(window.size());
  while (!window.empty()) {
    buffered_.push_back(window.top());
    window.pop();
  }
  std::sort(buffered_.begin(), buffered_.end(),
            [](const HeapItem& a, const HeapItem& b) noexcept {
              if (a.dist != b.dist) {
                return a.dist < b.dist;
              }
              return a.node_id < b.node_id;
            });
}

bool HnswSearchCursor::NextBatch(size_t batch_size,
                                 std::vector<HnswCandidate>* out) {
  out->clear();
  if (!initialized_ || batch_size == 0) {
    return false;
  }

  out->reserve(batch_size);
  while (out->size() < batch_size) {
    if (buffered_pos_ < buffered_.size()) {
      const HeapItem& item = buffered_[buffered_pos_++];
      out->push_back(HnswCandidate{
          .node_id = item.node_id,
          .graph_distance = item.dist,
          .logical_pk = graph_->NodePk(item.node_id),
      });
      continue;
    }

    if (pending_.empty() || scanned_tuples_ >= max_scan_tuples_) {
      // No further graph expansion possible; drain any remaining already-
      // discovered visible candidates from `deferred_` in ascending distance
      // order so no visible candidate is ever dropped.
      if (!deferred_.empty()) {
        std::pop_heap(deferred_.begin(), deferred_.end(), MinDistCmp{});
        const HeapItem item = deferred_.back();
        deferred_.pop_back();
        out->push_back(HnswCandidate{
            .node_id = item.node_id,
            .graph_distance = item.dist,
            .logical_pk = graph_->NodePk(item.node_id),
        });
        continue;
      }
      break;
    }

    ExpandStep(batch_size - out->size());
    if (buffered_.empty()) {
      break;
    }
  }

  return !out->empty();
}

}  // namespace rocksql
