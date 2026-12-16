// =============================================================================
// graph_index/graph_segment.cpp — Immutable CSR/CSC Graph Segment & Builder
// =============================================================================

#include "graph_index/graph_segment.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace rocksql {

namespace {

inline constexpr uint64_t kLiveDeleteTs = std::numeric_limits<uint64_t>::max();

// Validates a CSR/CSC adjacency section: monotonic `offsets` of length
// `num_nodes + 1`, `offsets[0] == 0`, `offsets.back() == num_entries`, every
// `neighbor_vid < num_nodes`, every `edge_id < num_edges`, and optional
// `weights` / `label_ids` lengths matching `schema`.
[[nodiscard]] Status ValidateAdjSection(
    std::string_view name, const GraphSchemaConfig& schema, uint32_t num_nodes,
    uint32_t num_edges, uint32_t num_labels, std::span<const uint64_t> offsets,
    std::span<const GraphVid> neighbor_vids,
    std::span<const GraphEdgeId> edge_ids, std::span<const double> weights,
    std::span<const GraphLabelId> label_ids) {
  if (offsets.size() != static_cast<size_t>(num_nodes) + 1u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "GraphSegment {}: offsets size {} != num_nodes+1 {}",
                          name, offsets.size(),
                          static_cast<size_t>(num_nodes) + 1u);
  }
  if (offsets.front() != 0u) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "GraphSegment {}: offsets[0] must be 0", name);
  }
  for (size_t i = 1; i < offsets.size(); ++i) {
    if (offsets[i] < offsets[i - 1]) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "GraphSegment {}: offsets not monotonic at {}",
                            name, i);
    }
  }

  const uint64_t n_entries = offsets.back();
  if (neighbor_vids.size() != n_entries || edge_ids.size() != n_entries) {
    return Status::Errorf(
        SqlState::INTERNAL_ERROR,
        "GraphSegment {}: entry array size mismatch (expected {})", name,
        n_entries);
  }

  if (schema.has_weights) {
    if (weights.size() != n_entries) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "GraphSegment {}: weights size {} != {}", name,
                            weights.size(), n_entries);
    }
  } else if (!weights.empty()) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "GraphSegment {}: unexpected weights on unweighted",
                          name);
  }

  if (schema.has_labels) {
    if (label_ids.size() != n_entries) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "GraphSegment {}: label_ids size {} != {}", name,
                            label_ids.size(), n_entries);
    }
  } else if (!label_ids.empty()) {
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "GraphSegment {}: unexpected labels on unlabeled",
                          name);
  }

  for (size_t i = 0; i < neighbor_vids.size(); ++i) {
    if (neighbor_vids[i] >= num_nodes) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "GraphSegment {}: neighbor vid {} >= num_nodes {}",
                            name, neighbor_vids[i], num_nodes);
    }
    if (edge_ids[i] >= num_edges) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "GraphSegment {}: edge_id {} >= num_edges {}", name,
                            edge_ids[i], num_edges);
    }
    if (schema.has_weights && std::isnan(weights[i])) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "GraphSegment {}: NaN weight at entry {}", name, i);
    }
    if (schema.has_labels && label_ids[i] > num_labels) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "GraphSegment {}: label_id {} > num_labels {}",
                            name, label_ids[i], num_labels);
    }
  }

  return Status::Ok();
}

// Sorts each vertex's CSR/CSC slice `[offsets[u], offsets[u+1])` ascending by
// `(neighbor_vid, edge_id)`, keeping parallel `weights` and `label_ids` aligned.
void SortCsrSlices(uint32_t num_nodes, const std::vector<uint64_t>& offsets,
                   std::vector<GraphVid>* neighbor_vids,
                   std::vector<GraphEdgeId>* edge_ids,
                   std::vector<double>* weights,
                   std::vector<GraphLabelId>* label_ids) {
  const bool has_w = !weights->empty();
  const bool has_l = !label_ids->empty();

  std::vector<size_t> perm;
  std::vector<GraphVid> tmp_v;
  std::vector<GraphEdgeId> tmp_e;
  std::vector<double> tmp_w;
  std::vector<GraphLabelId> tmp_l;

  for (uint32_t u = 0; u < num_nodes; ++u) {
    const size_t begin = static_cast<size_t>(offsets[u]);
    const size_t end = static_cast<size_t>(offsets[u + 1]);
    const size_t len = end - begin;
    if (len <= 1u) {
      continue;
    }

    // Fast check: skip permutation allocation if slice is already sorted.
    bool sorted = true;
    for (size_t i = begin + 1; i < end; ++i) {
      const GraphVid prev_v = (*neighbor_vids)[i - 1];
      const GraphVid cur_v = (*neighbor_vids)[i];
      if (cur_v < prev_v ||
          (cur_v == prev_v && (*edge_ids)[i] < (*edge_ids)[i - 1])) {
        sorted = false;
        break;
      }
    }
    if (sorted) {
      continue;
    }

    perm.resize(len);
    std::iota(perm.begin(), perm.end(), size_t{0});
    std::sort(perm.begin(), perm.end(), [&](size_t a, size_t b) noexcept {
      const GraphVid va = (*neighbor_vids)[begin + a];
      const GraphVid vb = (*neighbor_vids)[begin + b];
      if (va != vb) {
        return va < vb;
      }
      return (*edge_ids)[begin + a] < (*edge_ids)[begin + b];
    });

    tmp_v.resize(len);
    tmp_e.resize(len);
    if (has_w) {
      tmp_w.resize(len);
    }
    if (has_l) {
      tmp_l.resize(len);
    }

    for (size_t i = 0; i < len; ++i) {
      const size_t src_idx = begin + perm[i];
      tmp_v[i] = (*neighbor_vids)[src_idx];
      tmp_e[i] = (*edge_ids)[src_idx];
      if (has_w) {
        tmp_w[i] = (*weights)[src_idx];
      }
      if (has_l) {
        tmp_l[i] = (*label_ids)[src_idx];
      }
    }

    for (size_t i = 0; i < len; ++i) {
      (*neighbor_vids)[begin + i] = tmp_v[i];
      (*edge_ids)[begin + i] = tmp_e[i];
      if (has_w) {
        (*weights)[begin + i] = tmp_w[i];
      }
      if (has_l) {
        (*label_ids)[begin + i] = tmp_l[i];
      }
    }
  }
}

}  // namespace

// -----------------------------------------------------------------------------
// GraphSegment
// -----------------------------------------------------------------------------

Result<GraphSegment> GraphSegment::FromRawParts(GraphSegmentRawParts parts) {
  if (!parts.node_dict.is_immutable() ||
      parts.node_dict.base_vid_offset() != 0u ||
      !parts.label_dict.is_immutable()) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "GraphSegment::FromRawParts: dictionaries must be immutable with "
        "base_vid_offset == 0");
  }
  if (parts.node_dict.key_kind() != parts.schema.key_kind) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "GraphSegment::FromRawParts: node_dict key_kind mismatch");
  }
  if (parts.pk_offsets.empty() || parts.pk_offsets.front() != 0u ||
      parts.pk_offsets.back() != parts.pk_arena.size()) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GraphSegment::FromRawParts: invalid pk_offsets");
  }
  if ((parts.pk_offsets.size() - 1u) >=
      static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "GraphSegment::FromRawParts: edge count exceeds uint32_t limit");
  }

  const uint32_t num_nodes = parts.node_dict.size();
  const uint32_t num_edges =
      static_cast<uint32_t>(parts.pk_offsets.size() - 1u);
  const uint32_t num_labels = parts.label_dict.size();

  if (parts.omit_create_ts) {
    if (!parts.edge_create_ts.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "GraphSegment::FromRawParts: omit_create_ts with non-empty array");
    }
    if (num_edges == 0u && parts.uniform_create_ts != 0u) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "GraphSegment::FromRawParts: non-zero uniform_create_ts on empty "
          "segment");
    }
  } else if (parts.edge_create_ts.size() != num_edges) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "GraphSegment::FromRawParts: edge_create_ts size != num_edges");
  }

  if (parts.omit_delete_ts) {
    if (!parts.edge_delete_ts.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "GraphSegment::FromRawParts: omit_delete_ts with non-empty array");
    }
  } else if (parts.edge_delete_ts.size() != num_edges) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "GraphSegment::FromRawParts: edge_delete_ts size != num_edges");
  }

  for (size_t i = 1; i < parts.pk_offsets.size(); ++i) {
    if (parts.pk_offsets[i] < parts.pk_offsets[i - 1]) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "GraphSegment::FromRawParts: pk_offsets not monotonic");
    }
  }

  Status st = ValidateAdjSection("out_csr", parts.schema, num_nodes, num_edges,
                                 num_labels, parts.out_offsets,
                                 parts.out_dst_vids, parts.out_edge_ids,
                                 parts.out_weights, parts.out_label_ids);
  if (!st.ok()) {
    return st;
  }

  if (parts.schema.directed) {
    st = ValidateAdjSection("in_csc", parts.schema, num_nodes, num_edges,
                            num_labels, parts.in_offsets, parts.in_src_vids,
                            parts.in_edge_ids, parts.in_weights,
                            parts.in_label_ids);
    if (!st.ok()) {
      return st;
    }
    if (parts.out_dst_vids.size() != num_edges ||
        parts.in_src_vids.size() != num_edges) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "GraphSegment::FromRawParts: directed CSR/CSC count != num_edges");
    }
  } else {
    if (!parts.in_offsets.empty() || !parts.in_src_vids.empty() ||
        !parts.in_edge_ids.empty() || !parts.in_weights.empty() ||
        !parts.in_label_ids.empty()) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "GraphSegment::FromRawParts: undirected segment must omit CSC");
    }
    const uint64_t fwd_n = static_cast<uint64_t>(parts.out_dst_vids.size());
    if (fwd_n < static_cast<uint64_t>(num_edges) ||
        fwd_n > 2ULL * static_cast<uint64_t>(num_edges)) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "GraphSegment::FromRawParts: undirected CSR entry count {} outside "
          "[{}, {}]",
          fwd_n, num_edges, 2ULL * static_cast<uint64_t>(num_edges));
    }
  }

  GraphSegment seg;
  seg.schema_ = parts.schema;
  seg.node_dict_ = std::move(parts.node_dict);
  seg.label_dict_ = std::move(parts.label_dict);
  seg.out_offsets_ = std::move(parts.out_offsets);
  seg.out_dst_vids_ = std::move(parts.out_dst_vids);
  seg.out_edge_ids_ = std::move(parts.out_edge_ids);
  seg.out_weights_ = std::move(parts.out_weights);
  seg.out_label_ids_ = std::move(parts.out_label_ids);
  seg.in_offsets_ = std::move(parts.in_offsets);
  seg.in_src_vids_ = std::move(parts.in_src_vids);
  seg.in_edge_ids_ = std::move(parts.in_edge_ids);
  seg.in_weights_ = std::move(parts.in_weights);
  seg.in_label_ids_ = std::move(parts.in_label_ids);
  seg.num_edges_ = num_edges;
  seg.omit_create_ts_ = parts.omit_create_ts;
  seg.uniform_create_ts_ = parts.omit_create_ts ? parts.uniform_create_ts : 0u;
  seg.omit_delete_ts_ = parts.omit_delete_ts;
  seg.edge_create_ts_ = std::move(parts.edge_create_ts);
  seg.edge_delete_ts_ = std::move(parts.edge_delete_ts);
  seg.pk_offsets_ = std::move(parts.pk_offsets);
  seg.pk_arena_ = std::move(parts.pk_arena);

  st = seg.ValidateAndComputeStats();
  if (!st.ok()) {
    return st;
  }
  return seg;
}

std::string_view GraphSegment::LogicalPkOf(GraphEdgeId edge_id) const noexcept {
  assert(edge_id < num_edges_);
  const uint32_t start = pk_offsets_[edge_id];
  const uint32_t len = pk_offsets_[edge_id + 1] - start;
  if (len == 0u) {
    return {};
  }
  return std::string_view(
      reinterpret_cast<const char*>(pk_arena_.data() + start), len);
}

std::pair<GraphEdgeId, GraphEdgeId> GraphSegment::FindPkRangeSorted(
    std::string_view logical_pk) const noexcept {
  if (num_edges_ == 0u) {
    return {0u, 0u};
  }

  // Binary search for the first edge with `LogicalPkOf(eid) >= logical_pk`.
  uint32_t lo = 0;
  uint32_t hi = num_edges_;
  while (lo < hi) {
    const uint32_t mid = lo + ((hi - lo) >> 1u);
    if (LogicalPkOf(mid) < logical_pk) {
      lo = mid + 1u;
    } else {
      hi = mid;
    }
  }

  if (lo >= num_edges_ || LogicalPkOf(lo) != logical_pk) {
    return {lo, lo};
  }

  // Scan forward across all retained MVCC versions sharing `logical_pk`.
  uint32_t end = lo + 1u;
  while (end < num_edges_ && LogicalPkOf(end) == logical_pk) {
    ++end;
  }
  return {lo, end};
}

std::optional<GraphEdgeId> GraphSegment::FindLiveEdgeByPk(
    std::string_view logical_pk) const noexcept {
  if (num_edges_ == 0u) {
    return std::nullopt;
  }

  if (omit_delete_ts_) {
    // All edges are live and PKs are strictly unique: exact binary search.
    uint32_t lo = 0;
    uint32_t hi = num_edges_;
    while (lo < hi) {
      const uint32_t mid = lo + ((hi - lo) >> 1u);
      const int cmp = LogicalPkOf(mid).compare(logical_pk);
      if (cmp < 0) {
        lo = mid + 1u;
      } else if (cmp > 0) {
        hi = mid;
      } else {
        return mid;
      }
    }
    return std::nullopt;
  }

  const auto [begin_eid, end_eid] = FindPkRangeSorted(logical_pk);
  for (GraphEdgeId eid = begin_eid; eid < end_eid; ++eid) {
    if (EdgeDeleteTs(eid) == kLiveDeleteTs) {
      return eid;
    }
  }
  return std::nullopt;
}

Status GraphSegment::ValidateAndComputeStats() {
  live_edge_count_ = 0;
  deleted_edge_count_ = 0;
  max_create_ts_ = omit_create_ts_ ? uniform_create_ts_ : 0u;

  // Single O(E) pass enforcing non-decreasing `logical_pk` order and at most
  // one live version per `logical_pk` with zero hash-table allocation.
  std::string_view prev_pk;
  bool prev_run_has_live = false;

  for (uint32_t eid = 0; eid < num_edges_; ++eid) {
    if (!omit_create_ts_ && edge_create_ts_[eid] > max_create_ts_) {
      max_create_ts_ = edge_create_ts_[eid];
    }

    const std::string_view pk = LogicalPkOf(eid);
    const bool is_live = (EdgeDeleteTs(eid) == kLiveDeleteTs);
    if (is_live) {
      ++live_edge_count_;
    } else {
      ++deleted_edge_count_;
    }

    if (eid > 0u) {
      const int cmp = prev_pk.compare(pk);
      if (cmp > 0) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "GraphSegment: logical_pk is not sorted ascending at edge {}", eid);
      }
      if (cmp == 0) {
        if (is_live && prev_run_has_live) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "GraphSegment: duplicate live logical_pk in segment");
        }
        prev_run_has_live = prev_run_has_live || is_live;
      } else {
        prev_pk = pk;
        prev_run_has_live = is_live;
      }
    } else {
      prev_pk = pk;
      prev_run_has_live = is_live;
    }
  }

  uint64_t bytes = sizeof(GraphSegment);
  bytes += node_dict_.EstimatedMemoryBytes();
  bytes += label_dict_.EstimatedMemoryBytes();
  bytes += out_offsets_.capacity() * sizeof(uint64_t);
  bytes += out_dst_vids_.capacity() * sizeof(GraphVid);
  bytes += out_edge_ids_.capacity() * sizeof(GraphEdgeId);
  bytes += out_weights_.capacity() * sizeof(double);
  bytes += out_label_ids_.capacity() * sizeof(GraphLabelId);
  bytes += in_offsets_.capacity() * sizeof(uint64_t);
  bytes += in_src_vids_.capacity() * sizeof(GraphVid);
  bytes += in_edge_ids_.capacity() * sizeof(GraphEdgeId);
  bytes += in_weights_.capacity() * sizeof(double);
  bytes += in_label_ids_.capacity() * sizeof(GraphLabelId);
  bytes += edge_create_ts_.capacity() * sizeof(uint64_t);
  bytes += edge_delete_ts_.capacity() * sizeof(uint64_t);
  bytes += pk_offsets_.capacity() * sizeof(uint32_t);
  bytes += pk_arena_.capacity() * sizeof(uint8_t);
  estimated_bytes_ = bytes;
  return Status::Ok();
}

// -----------------------------------------------------------------------------
// GraphSegmentBuilder
// -----------------------------------------------------------------------------

Status GraphSegmentBuilder::AddEdge(GraphEdgeInput edge) {
  if (edge.src.kind() != schema_.key_kind ||
      edge.dst.kind() != schema_.key_kind) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "GraphSegmentBuilder::AddEdge: node key kind mismatch");
  }

  if (edges_.size() >=
      static_cast<size_t>(std::numeric_limits<uint32_t>::max()) - 1u) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GraphSegmentBuilder: edge count exceeds uint32_t");
  }

  if (!schema_.has_weights || std::isnan(edge.weight)) {
    edge.weight = 1.0;
  }
  if (!schema_.has_labels) {
    edge.label.reset();
  }

  edges_.push_back(std::move(edge));
  return Status::Ok();
}

Result<GraphSegment> GraphSegmentBuilder::Build(
    GraphSegmentBuildOptions options) {
  // 0. Assign canonical `GraphEdgeId` (`0 .. E - 1`) in ascending
  //    `(logical_pk, create_ts, delete_ts)` order so immutable segments serve
  //    `FindLiveEdgeByPk` / `ForEachEdgeByPk` via zero-hash binary search.
  //    RocksDB `cf_data` scans arrive already PK-sorted, so check `is_sorted`
  //    first; when unsorted, sort lightweight `uint32_t` indices instead of
  //    moving `GraphEdgeInput` structs.
  const uint32_t num_edges = static_cast<uint32_t>(edges_.size());
  auto edge_pk_order = [](const GraphEdgeInput& a,
                          const GraphEdgeInput& b) noexcept {
    const int pk_cmp = a.logical_pk.compare(b.logical_pk);
    if (pk_cmp != 0) {
      return pk_cmp < 0;
    }
    if (a.create_ts != b.create_ts) {
      return a.create_ts < b.create_ts;
    }
    return a.delete_ts < b.delete_ts;
  };
  std::vector<uint32_t> pk_order;
  if (!std::is_sorted(edges_.begin(), edges_.end(), edge_pk_order)) {
    pk_order.resize(num_edges);
    for (uint32_t i = 0; i < num_edges; ++i) {
      pk_order[i] = i;
    }
    std::sort(pk_order.begin(), pk_order.end(),
              [&](uint32_t a, uint32_t b) noexcept {
                return edge_pk_order(edges_[a], edges_[b]);
              });
  }
  auto edge_at = [&](uint32_t eid) noexcept -> const GraphEdgeInput& {
    return pk_order.empty() ? edges_[eid] : edges_[pk_order[eid]];
  };

  // 1. Collect all unique endpoint keys & non-NULL labels and build canonical
  //    sorted immutable dictionaries (`vid = 0 .. N-1`, `label_id = 1 .. L`).
  std::vector<GraphNodeKey> all_keys;
  all_keys.reserve(edges_.size() * 2u);
  std::vector<std::string> all_labels;
  if (schema_.has_labels) {
    all_labels.reserve(edges_.size());
  }

  for (const auto& e : edges_) {
    all_keys.push_back(e.src);
    all_keys.push_back(e.dst);
    if (schema_.has_labels && e.label.has_value()) {
      all_labels.push_back(*e.label);
    }
  }

  auto node_dict_res = GraphNodeDict::BuildImmutableSorted(schema_.key_kind,
                                                           std::move(all_keys));
  if (!node_dict_res.ok()) {
    return node_dict_res.status();
  }
  GraphNodeDict node_dict = std::move(node_dict_res.value());

  auto label_dict_res =
      schema_.has_labels
          ? GraphLabelDict::BuildImmutableSorted(std::move(all_labels))
          : GraphLabelDict::BuildImmutableSorted({});
  if (!label_dict_res.ok()) {
    return label_dict_res.status();
  }
  GraphLabelDict label_dict = std::move(label_dict_res.value());

  const uint32_t num_nodes = node_dict.size();

  // 2. Resolve `(src_vid, dst_vid, label_id)` per edge and count degrees.
  struct ResolvedEdge {
    GraphVid src = 0;
    GraphVid dst = 0;
    GraphLabelId label_id = kNullGraphLabelId;
  };
  std::vector<ResolvedEdge> resolved(num_edges);
  std::vector<uint64_t> out_deg(num_nodes, 0u);
  std::vector<uint64_t> in_deg(schema_.directed ? num_nodes : 0u, 0u);

  for (uint32_t eid = 0; eid < num_edges; ++eid) {
    const auto& e = edge_at(eid);
    const GraphVid u = *node_dict.Find(e.src.AsView());
    const GraphVid v = *node_dict.Find(e.dst.AsView());
    GraphLabelId lid = kNullGraphLabelId;
    if (schema_.has_labels && e.label.has_value()) {
      lid = *label_dict.Find(*e.label);
    }
    resolved[eid] = ResolvedEdge{u, v, lid};

    ++out_deg[u];
    if (schema_.directed) {
      ++in_deg[v];
    } else if (u != v) {
      // Undirected non-self-loop edge emits symmetric entry on `v`.
      ++out_deg[v];
    }
  }

  // 3. Prefix sums for forward CSR (and reverse CSC when directed).
  GraphSegmentRawParts parts;
  parts.schema = schema_;
  parts.node_dict = std::move(node_dict);
  parts.label_dict = std::move(label_dict);

  parts.out_offsets.resize(static_cast<size_t>(num_nodes) + 1u, 0u);
  for (uint32_t u = 0; u < num_nodes; ++u) {
    parts.out_offsets[u + 1] = parts.out_offsets[u] + out_deg[u];
  }
  const uint64_t total_fwd = parts.out_offsets.back();

  parts.out_dst_vids.resize(total_fwd);
  parts.out_edge_ids.resize(total_fwd);
  if (schema_.has_weights) {
    parts.out_weights.resize(total_fwd);
  }
  if (schema_.has_labels) {
    parts.out_label_ids.resize(total_fwd);
  }

  if (schema_.directed) {
    parts.in_offsets.resize(static_cast<size_t>(num_nodes) + 1u, 0u);
    for (uint32_t v = 0; v < num_nodes; ++v) {
      parts.in_offsets[v + 1] = parts.in_offsets[v] + in_deg[v];
    }
    const uint64_t total_in = parts.in_offsets.back();
    parts.in_src_vids.resize(total_in);
    parts.in_edge_ids.resize(total_in);
    if (schema_.has_weights) {
      parts.in_weights.resize(total_in);
    }
    if (schema_.has_labels) {
      parts.in_label_ids.resize(total_in);
    }
  }

  // 4. Scatter edges into CSR/CSC arrays and pack Section 5 compact MVCC +
  //    sorted PK arena.
  std::vector<uint64_t> out_cursor = parts.out_offsets;
  std::vector<uint64_t> in_cursor = parts.in_offsets;

  uint64_t min_create_ts = std::numeric_limits<uint64_t>::max();
  uint64_t max_create_ts = 0u;
  bool has_deleted = false;
  size_t total_pk_bytes = 0;

  for (const auto& e : edges_) {
    if (e.create_ts < min_create_ts) {
      min_create_ts = e.create_ts;
    }
    if (e.create_ts > max_create_ts) {
      max_create_ts = e.create_ts;
    }
    if (e.delete_ts != kLiveDeleteTs) {
      has_deleted = true;
    }
    total_pk_bytes += e.logical_pk.size();
  }

  if (total_pk_bytes >
      static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "GraphSegmentBuilder: pk_arena exceeds 4 GiB limit");
  }

  // Losslessly omit `edge_delete_ts` whenever zero tombstones exist, and omit
  // `edge_create_ts` whenever all edges share one creation timestamp or fall
  // at/below the caller's guaranteed `freeze_create_ts_at` visibility floor.
  parts.omit_delete_ts = !has_deleted;
  parts.omit_create_ts = (num_edges == 0u) ||
                         (min_create_ts == max_create_ts) ||
                         (max_create_ts <= options.freeze_create_ts_at);
  parts.uniform_create_ts =
      (parts.omit_create_ts && num_edges > 0u) ? max_create_ts : 0u;

  if (!parts.omit_create_ts) {
    parts.edge_create_ts.resize(num_edges);
  }
  if (!parts.omit_delete_ts) {
    parts.edge_delete_ts.resize(num_edges);
  }

  parts.pk_offsets.reserve(static_cast<size_t>(num_edges) + 1u);
  parts.pk_offsets.push_back(0u);
  parts.pk_arena.reserve(total_pk_bytes);

  for (uint32_t eid = 0; eid < num_edges; ++eid) {
    const auto& e = edge_at(eid);
    const auto [u, v, lid] = resolved[eid];

    const uint64_t pos_out = out_cursor[u]++;
    parts.out_dst_vids[pos_out] = v;
    parts.out_edge_ids[pos_out] = eid;
    if (schema_.has_weights) {
      parts.out_weights[pos_out] = e.weight;
    }
    if (schema_.has_labels) {
      parts.out_label_ids[pos_out] = lid;
    }

    if (schema_.directed) {
      const uint64_t pos_in = in_cursor[v]++;
      parts.in_src_vids[pos_in] = u;
      parts.in_edge_ids[pos_in] = eid;
      if (schema_.has_weights) {
        parts.in_weights[pos_in] = e.weight;
      }
      if (schema_.has_labels) {
        parts.in_label_ids[pos_in] = lid;
      }
    } else if (u != v) {
      const uint64_t pos_sym = out_cursor[v]++;
      parts.out_dst_vids[pos_sym] = u;
      parts.out_edge_ids[pos_sym] = eid;
      if (schema_.has_weights) {
        parts.out_weights[pos_sym] = e.weight;
      }
      if (schema_.has_labels) {
        parts.out_label_ids[pos_sym] = lid;
      }
    }

    if (!parts.omit_create_ts) {
      parts.edge_create_ts[eid] = e.create_ts;
    }
    if (!parts.omit_delete_ts) {
      parts.edge_delete_ts[eid] = e.delete_ts;
    }
    parts.pk_arena.insert(parts.pk_arena.end(), e.logical_pk.begin(),
                          e.logical_pk.end());
    parts.pk_offsets.push_back(static_cast<uint32_t>(parts.pk_arena.size()));
  }

  // 5. Sort every vertex's adjacency slice ascending by `(neighbor_vid, edge_id)`.
  SortCsrSlices(num_nodes, parts.out_offsets, &parts.out_dst_vids,
                &parts.out_edge_ids, &parts.out_weights, &parts.out_label_ids);
  if (schema_.directed) {
    SortCsrSlices(num_nodes, parts.in_offsets, &parts.in_src_vids,
                  &parts.in_edge_ids, &parts.in_weights, &parts.in_label_ids);
  }

  edges_.clear();
  return GraphSegment::FromRawParts(std::move(parts));
}

}  // namespace rocksql
