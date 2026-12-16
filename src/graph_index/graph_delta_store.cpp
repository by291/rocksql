// =============================================================================
// graph_index/graph_delta_store.cpp — Multi-Version Delta, RYOW & Compaction
// =============================================================================

#include "graph_index/graph_delta_store.hpp"

#include <cmath>
#include <limits>
#include <utility>

namespace rocksql {

namespace {

inline constexpr uint64_t kLiveDeleteTs = std::numeric_limits<uint64_t>::max();

[[nodiscard]] double NormalizeEdgeWeight(const GraphSchemaConfig& schema,
                                         double w) noexcept {
  if (!schema.has_weights || std::isnan(w)) {
    return 1.0;
  }
  return w;
}

[[nodiscard]] uint64_t EstimateDeltaVersionBytes(
    const GraphDeltaVersion& ver) noexcept {
  uint64_t bytes = sizeof(GraphDeltaVersion);
  if (ver.src.kind() == GraphNodeKeyKind::TEXT) {
    bytes += ver.src.as_text().capacity();
  }
  if (ver.dst.kind() == GraphNodeKeyKind::TEXT) {
    bytes += ver.dst.as_text().capacity();
  }
  if (ver.label.has_value()) {
    bytes += ver.label->capacity();
  }
  return bytes;
}

}  // namespace

// -----------------------------------------------------------------------------
// GraphDeltaStore
// -----------------------------------------------------------------------------

GraphDeltaStore::GraphDeltaStore(GraphSchemaConfig schema,
                                 const GraphSegment* base_segment)
    : schema_(schema), base_segment_(base_segment) {}

void GraphDeltaStore::MarkBaseEdgeTombstone(std::string_view logical_pk,
                                            uint64_t commit_ts) noexcept {
  if (base_segment_ == nullptr) {
    return;
  }

  const auto base_eid = base_segment_->FindLiveEdgeByPk(logical_pk);
  if (!base_eid.has_value()) {
    return;
  }

  const auto it = base_tombstones_.find(*base_eid);
  if (it != base_tombstones_.end()) {
    // Keep the earliest post-checkpoint delete timestamp if replayed out of
    // order, and treat duplicate `commit_ts` idempotently.
    if (commit_ts < it->second) {
      it->second = commit_ts;
      ++tombstone_version_;
    }
    return;
  }

  base_tombstones_.emplace(*base_eid, commit_ts);
  ++tombstone_version_;
}

Status GraphDeltaStore::ApplyPut(std::string_view logical_pk,
                                 uint64_t commit_ts, GraphNodeKeyView src,
                                 GraphNodeKeyView dst, double weight,
                                 std::optional<std::string_view> label) {
  if (src.kind() != schema_.key_kind || dst.kind() != schema_.key_kind) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "GraphDeltaStore::ApplyPut: node key kind mismatch");
  }

  auto& chain = chains_[std::string(logical_pk)];

  // Idempotent duplicate check on `commit_ts`.
  for (const auto& existing : chain) {
    if (existing.create_ts == commit_ts) {
      return Status::Ok();
    }
  }

  // Close the previous live version for this PK (either in delta chain or in
  // `base_segment_`).
  if (!chain.empty()) {
    auto& prev = chain.back();
    if (prev.delete_ts == kLiveDeleteTs && prev.create_ts < commit_ts) {
      prev.delete_ts = commit_ts;
    }
  } else {
    MarkBaseEdgeTombstone(logical_pk, commit_ts);
  }

  // If this PK had a pending delete at an earlier timestamp, supersede it.
  if (const auto pit = pending_delete_pks_.find(logical_pk);
      pit != pending_delete_pks_.end() && pit->second <= commit_ts) {
    pending_delete_pks_.erase(pit);
  }

  GraphDeltaVersion ver;
  ver.create_ts = commit_ts;
  ver.delete_ts = kLiveDeleteTs;
  ver.src = GraphNodeKey::FromView(src);
  ver.dst = GraphNodeKey::FromView(dst);
  ver.weight = NormalizeEdgeWeight(schema_, weight);
  if (schema_.has_labels && label.has_value()) {
    ver.label = std::string(*label);
  }

  raw_estimated_bytes_ += EstimateDeltaVersionBytes(ver);
  chain.push_back(std::move(ver));
  ++version_count_;
  ++version_;
  return Status::Ok();
}

Status GraphDeltaStore::ApplyDelete(std::string_view logical_pk,
                                    uint64_t commit_ts) {
  bool modified = false;

  if (const auto it = chains_.find(logical_pk);
      it != chains_.end() && !it->second.empty()) {
    auto& last = it->second.back();
    if (last.delete_ts == commit_ts) {
      return Status::Ok();
    }
    if (last.delete_ts == kLiveDeleteTs && last.create_ts <= commit_ts) {
      last.delete_ts = commit_ts;
      modified = true;
    }
  } else {
    const uint64_t prev_tv = tombstone_version_;
    MarkBaseEdgeTombstone(logical_pk, commit_ts);
    if (tombstone_version_ != prev_tv) {
      modified = true;
    }
  }

  // Record PK-level delete timestamp so `PruneAtOrBelow` can re-anchor deletes
  // whose `commit_ts > compact_ts` onto a freshly compacted segment.
  const auto pit = pending_delete_pks_.find(logical_pk);
  if (pit == pending_delete_pks_.end()) {
    pending_delete_pks_.emplace(std::string(logical_pk), commit_ts);
  } else if (commit_ts > pit->second) {
    pit->second = commit_ts;
  }

  if (modified) {
    ++version_;
  }
  return Status::Ok();
}

std::shared_ptr<const GraphDeltaSnapshot> GraphDeltaStore::BuildSnapshot()
    const {
  if (cached_snapshot_ != nullptr && cached_snapshot_version_ == version_) {
    return cached_snapshot_;
  }

  const GraphVid base_nodes =
      (base_segment_ != nullptr) ? base_segment_->num_nodes() : 0u;
  auto snap = std::make_shared<GraphDeltaSnapshot>(schema_, base_nodes);
  snap->version = version_;
  snap->edges.reserve(version_count_);

  auto resolve_vid = [&](GraphNodeKeyView key) -> GraphVid {
    if (base_segment_ != nullptr) {
      if (const auto base_vid = base_segment_->node_dict().Find(key);
          base_vid.has_value()) {
        return *base_vid;
      }
    }
    auto res = snap->extra_nodes.GetOrInsert(key);
    return res.ok() ? res.value() : kInvalidGraphVid;
  };

  for (const auto& [pk, chain] : chains_) {
    for (const auto& ver : chain) {
      const GraphVid u = resolve_vid(ver.src.AsView());
      const GraphVid v = resolve_vid(ver.dst.AsView());
      if (u == kInvalidGraphVid || v == kInvalidGraphVid) {
        continue;
      }

      GraphLabelId lid = kNullGraphLabelId;
      if (schema_.has_labels && ver.label.has_value()) {
        auto lres = snap->extra_labels.GetOrInsert(*ver.label);
        if (lres.ok()) {
          lid = lres.value();
        }
      }

      const auto edge_idx = static_cast<uint32_t>(snap->edges.size());
      snap->edges.push_back(GraphDeltaEdgeMeta{
          .logical_pk = pk,
          .src_vid = u,
          .dst_vid = v,
          .weight = ver.weight,
          .label_id = lid,
          .create_ts = ver.create_ts,
          .delete_ts = ver.delete_ts,
      });
      snap->pk_to_edge_indices[pk].push_back(edge_idx);

      snap->out_adj[u].push_back(GraphDeltaAdjEntry{
          .neighbor = v,
          .edge_idx = edge_idx,
          .weight = ver.weight,
          .label_id = lid,
          .create_ts = ver.create_ts,
          .delete_ts = ver.delete_ts,
      });

      if (schema_.directed) {
        snap->in_adj[v].push_back(GraphDeltaAdjEntry{
            .neighbor = u,
            .edge_idx = edge_idx,
            .weight = ver.weight,
            .label_id = lid,
            .create_ts = ver.create_ts,
            .delete_ts = ver.delete_ts,
        });
      } else if (u != v) {
        snap->out_adj[v].push_back(GraphDeltaAdjEntry{
            .neighbor = u,
            .edge_idx = edge_idx,
            .weight = ver.weight,
            .label_id = lid,
            .create_ts = ver.create_ts,
            .delete_ts = ver.delete_ts,
        });
      }
    }
  }

  uint64_t bytes = sizeof(GraphDeltaSnapshot);
  bytes += snap->extra_nodes.EstimatedMemoryBytes();
  bytes += snap->extra_labels.EstimatedMemoryBytes();
  bytes += snap->edges.capacity() * sizeof(GraphDeltaEdgeMeta);
  for (const auto& e : snap->edges) {
    bytes += e.logical_pk.capacity();
  }
  for (const auto& [vid, adj] : snap->out_adj) {
    (void)vid;
    bytes += sizeof(GraphVid) + sizeof(std::vector<GraphDeltaAdjEntry>) +
             adj.capacity() * sizeof(GraphDeltaAdjEntry) + 8u;
  }
  for (const auto& [vid, adj] : snap->in_adj) {
    (void)vid;
    bytes += sizeof(GraphVid) + sizeof(std::vector<GraphDeltaAdjEntry>) +
             adj.capacity() * sizeof(GraphDeltaAdjEntry) + 8u;
  }
  snap->estimated_bytes = bytes;

  cached_snapshot_ = snap;
  cached_snapshot_version_ = version_;
  return snap;
}

std::shared_ptr<const GraphTombstoneMap>
GraphDeltaStore::BuildTombstoneSnapshot() const {
  if (cached_tombstones_ != nullptr &&
      cached_tombstones_version_ == tombstone_version_) {
    return cached_tombstones_;
  }

  auto snap = std::make_shared<GraphTombstoneMap>(base_tombstones_);
  cached_tombstones_ = snap;
  cached_tombstones_version_ = tombstone_version_;
  return snap;
}

void GraphDeltaStore::PruneAtOrBelow(uint64_t compact_ts,
                                     const GraphSegment* new_base_segment) {
  // Snapshot any post-compact base tombstones (`delete_ts > compact_ts`)
  // BEFORE clearing `base_tombstones_` or overwriting `base_segment_`. Without
  // this step, a sequence `base(10) -> Delete(28) -> Put(30)` compacted at
  // `compact_ts = 25` would lose `28` and re-anchor tombstone `30`, exposing a
  // phantom zombie edge for snapshots in `[28, 30)`.
  std::vector<std::pair<std::string, uint64_t>> preserved_base_tombstones;
  if (base_segment_ != nullptr && !base_tombstones_.empty()) {
    preserved_base_tombstones.reserve(base_tombstones_.size());
    for (const auto& [eid, dts] : base_tombstones_) {
      if (dts > compact_ts) {
        preserved_base_tombstones.emplace_back(
            std::string(base_segment_->LogicalPkOf(eid)), dts);
      }
    }
  }

  base_segment_ = new_base_segment;
  base_tombstones_.clear();

  for (const auto& [pk, dts] : preserved_base_tombstones) {
    MarkBaseEdgeTombstone(pk, dts);
  }

  // Retain only delta versions strictly newer than `compact_ts`; any version
  // created at or before `compact_ts` whose `delete_ts > compact_ts` is already
  // live in `new_base_segment` and must have its post-compact delete re-anchored
  // as a tombstone on `new_base_segment`.
  for (auto it = chains_.begin(); it != chains_.end();) {
    const std::string& pk = it->first;
    auto& chain = it->second;

    std::vector<GraphDeltaVersion> kept;
    uint64_t post_compact_delete_ts = kLiveDeleteTs;

    for (auto& ver : chain) {
      if (ver.create_ts > compact_ts) {
        kept.push_back(std::move(ver));
      } else if (ver.delete_ts > compact_ts && ver.delete_ts < kLiveDeleteTs) {
        post_compact_delete_ts =
            std::min(post_compact_delete_ts, ver.delete_ts);
      }
    }

    if (post_compact_delete_ts < kLiveDeleteTs) {
      MarkBaseEdgeTombstone(pk, post_compact_delete_ts);
    }

    if (kept.empty()) {
      it = chains_.erase(it);
    } else {
      // If a post-compact PUT replaced an edge that was live in
      // `new_base_segment`, tombstone the newly compacted base edge at the
      // earliest post-compact PUT timestamp.
      MarkBaseEdgeTombstone(pk, kept.front().create_ts);
      chain = std::move(kept);
      ++it;
    }
  }

  // Re-anchor any pure post-compact `DELETE` (with `delete_ts > compact_ts`)
  // and discard older pending delete markers.
  for (auto it = pending_delete_pks_.begin();
       it != pending_delete_pks_.end();) {
    if (it->second > compact_ts) {
      MarkBaseEdgeTombstone(it->first, it->second);
      ++it;
    } else {
      it = pending_delete_pks_.erase(it);
    }
  }

  RecomputeEstimatedBytes();
  ++version_;
  ++tombstone_version_;
  cached_snapshot_.reset();
  cached_tombstones_.reset();
}

void GraphDeltaStore::Clear(const GraphSegment* new_base_segment) noexcept {
  base_segment_ = new_base_segment;
  chains_.clear();
  base_tombstones_.clear();
  pending_delete_pks_.clear();
  version_count_ = 0;
  raw_estimated_bytes_ = 0;
  ++version_;
  ++tombstone_version_;
  cached_snapshot_.reset();
  cached_tombstones_.reset();
}

void GraphDeltaStore::RecomputeEstimatedBytes() noexcept {
  version_count_ = 0;
  raw_estimated_bytes_ = 0;
  for (const auto& [pk, chain] : chains_) {
    raw_estimated_bytes_ += sizeof(std::string) + pk.capacity() +
                            sizeof(std::vector<GraphDeltaVersion>);
    for (const auto& ver : chain) {
      raw_estimated_bytes_ += EstimateDeltaVersionBytes(ver);
      ++version_count_;
    }
  }
}

uint64_t GraphDeltaStore::EstimatedMemoryBytes() const noexcept {
  uint64_t bytes = sizeof(GraphDeltaStore) + raw_estimated_bytes_;
  bytes +=
      base_tombstones_.size() * (sizeof(GraphEdgeId) + sizeof(uint64_t) + 8u);
  if (cached_snapshot_ != nullptr) {
    bytes += cached_snapshot_->EstimatedMemoryBytes();
  }
  return bytes;
}

// -----------------------------------------------------------------------------
// GraphRyowOverlay
// -----------------------------------------------------------------------------

GraphRyowOverlay::GraphRyowOverlay(GraphSchemaConfig schema,
                                   const GraphSegment* base_segment,
                                   const GraphDeltaSnapshot* delta_snapshot)
    : schema_(schema),
      base_segment_(base_segment),
      delta_snapshot_(delta_snapshot),
      extra_nodes_(
          schema.key_kind,
          ((base_segment != nullptr) ? base_segment->num_nodes() : 0u) +
              ((delta_snapshot != nullptr) ? delta_snapshot->extra_nodes.size()
                                           : 0u)) {}

void GraphRyowOverlay::SuppressPk(std::string_view logical_pk) {
  suppressed_pks_.emplace(logical_pk);

  if (base_segment_ != nullptr) {
    base_segment_->ForEachEdgeByPk(logical_pk, [&](GraphEdgeId eid) {
      suppressed_base_edges_.insert(eid);
    });
  }

  if (delta_snapshot_ != nullptr) {
    if (const auto it = delta_snapshot_->pk_to_edge_indices.find(logical_pk);
        it != delta_snapshot_->pk_to_edge_indices.end()) {
      for (const uint32_t idx : it->second) {
        suppressed_delta_edges_.insert(idx);
      }
    }
  }
}

Result<GraphVid> GraphRyowOverlay::ResolveOrAllocVid(GraphNodeKeyView key) {
  if (base_segment_ != nullptr) {
    if (const auto vid = base_segment_->node_dict().Find(key);
        vid.has_value()) {
      return *vid;
    }
  }
  if (delta_snapshot_ != nullptr) {
    if (const auto vid = delta_snapshot_->extra_nodes.Find(key);
        vid.has_value()) {
      return *vid;
    }
  }
  return extra_nodes_.GetOrInsert(key);
}

Status GraphRyowOverlay::AddUncommittedEdge(
    std::string_view logical_pk, GraphNodeKeyView src, GraphNodeKeyView dst,
    double weight, std::optional<std::string_view> label) {
  if (src.kind() != schema_.key_kind || dst.kind() != schema_.key_kind) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "GraphRyowOverlay::AddUncommittedEdge: node key kind mismatch");
  }

  auto u_res = ResolveOrAllocVid(src);
  if (!u_res.ok()) {
    return u_res.status();
  }
  auto v_res = ResolveOrAllocVid(dst);
  if (!v_res.ok()) {
    return v_res.status();
  }
  const GraphVid u = u_res.value();
  const GraphVid v = v_res.value();

  GraphLabelId lid = kNullGraphLabelId;
  if (schema_.has_labels && label.has_value()) {
    auto lres = extra_labels_.GetOrInsert(*label);
    if (!lres.ok()) {
      return lres.status();
    }
    lid = lres.value();
  }

  const double norm_w = NormalizeEdgeWeight(schema_, weight);
  const auto edge_idx = static_cast<uint32_t>(edges_.size());

  edges_.push_back(GraphDeltaEdgeMeta{
      .logical_pk = std::string(logical_pk),
      .src_vid = u,
      .dst_vid = v,
      .weight = norm_w,
      .label_id = lid,
      .create_ts = 0,
      .delete_ts = kLiveDeleteTs,
  });

  out_adj_[u].push_back(GraphDeltaAdjEntry{
      .neighbor = v,
      .edge_idx = edge_idx,
      .weight = norm_w,
      .label_id = lid,
      .create_ts = 0,
      .delete_ts = kLiveDeleteTs,
  });

  if (schema_.directed) {
    in_adj_[v].push_back(GraphDeltaAdjEntry{
        .neighbor = u,
        .edge_idx = edge_idx,
        .weight = norm_w,
        .label_id = lid,
        .create_ts = 0,
        .delete_ts = kLiveDeleteTs,
    });
  } else if (u != v) {
    out_adj_[v].push_back(GraphDeltaAdjEntry{
        .neighbor = u,
        .edge_idx = edge_idx,
        .weight = norm_w,
        .label_id = lid,
        .create_ts = 0,
        .delete_ts = kLiveDeleteTs,
    });
  }

  return Status::Ok();
}

uint64_t GraphRyowOverlay::EstimatedMemoryBytes() const noexcept {
  uint64_t bytes = sizeof(GraphRyowOverlay);
  bytes += extra_nodes_.EstimatedMemoryBytes();
  bytes += extra_labels_.EstimatedMemoryBytes();
  bytes += edges_.capacity() * sizeof(GraphDeltaEdgeMeta);
  for (const auto& e : edges_) {
    bytes += e.logical_pk.capacity();
  }
  for (const auto& [vid, adj] : out_adj_) {
    (void)vid;
    bytes += sizeof(GraphVid) + sizeof(std::vector<GraphDeltaAdjEntry>) +
             adj.capacity() * sizeof(GraphDeltaAdjEntry) + 8u;
  }
  for (const auto& [vid, adj] : in_adj_) {
    (void)vid;
    bytes += sizeof(GraphVid) + sizeof(std::vector<GraphDeltaAdjEntry>) +
             adj.capacity() * sizeof(GraphDeltaAdjEntry) + 8u;
  }
  bytes += suppressed_base_edges_.size() * (sizeof(GraphEdgeId) + 8u);
  bytes += suppressed_delta_edges_.size() * (sizeof(uint32_t) + 8u);
  return bytes;
}

// -----------------------------------------------------------------------------
// CompactGraphSegment
// -----------------------------------------------------------------------------

Result<GraphSegment> CompactGraphSegment(
    const GraphSegment& base, const GraphTombstoneMap* base_tombstones,
    const GraphDeltaStore* delta, uint64_t compact_ts, uint64_t safe_gc_ts,
    uint64_t min_visible_snapshot_ts) {
  // Clamp `safe_gc_ts` to `compact_ts` so a caller passing `safe_gc_ts >
  // compact_ts` (e.g. `UINT64_MAX`) can never purge live edges promoted to
  // `kLiveDeleteTs` at `compact_ts`.
  if (safe_gc_ts > compact_ts) {
    safe_gc_ts = compact_ts;
  }

  const GraphSchemaConfig& schema = base.schema();
  GraphSegmentBuilder builder(schema);

  // 1. Fold surviving edges from `base` (scanning `out_*` visits every directed
  //    edge once, and every undirected edge once when filtered by `u <= v`).
  const uint32_t num_nodes = base.num_nodes();
  const auto out_offsets = base.out_offsets();
  const auto out_dsts = base.out_dst_vids();
  const auto out_eids = base.out_edge_ids();
  const auto out_weights = base.out_weights();
  const auto out_labels = base.out_label_ids();

  for (uint32_t u = 0; u < num_nodes; ++u) {
    const uint64_t begin = out_offsets[u];
    const uint64_t end = out_offsets[u + 1];
    for (uint64_t pos = begin; pos < end; ++pos) {
      const GraphVid v = out_dsts[pos];
      if (!schema.directed && u > v) {
        continue;  // Undirected mirror copy already visited at `v < u`.
      }

      const GraphEdgeId eid = out_eids[pos];
      const uint64_t cts = base.EdgeCreateTs(eid);
      if (cts > compact_ts) {
        continue;
      }

      uint64_t dts = base.EdgeDeleteTs(eid);
      if (base_tombstones != nullptr) {
        if (const auto tit = base_tombstones->find(eid);
            tit != base_tombstones->end() && tit->second < dts) {
          dts = tit->second;
        }
      }

      // Deletes strictly after `compact_ts` belong to post-compact delta and
      // are NOT folded into the `compact_ts` snapshot.
      if (dts > compact_ts) {
        dts = kLiveDeleteTs;
      }

      // Purge edges whose lifespan ended at or before `safe_gc_ts`.
      if (dts <= safe_gc_ts) {
        continue;
      }

      std::optional<std::string> lbl;
      if (schema.has_labels) {
        if (const auto lsv = base.label_dict().LabelOf(out_labels[pos]);
            lsv.has_value()) {
          lbl = std::string(*lsv);
        }
      }

      Status st = builder.AddEdge(GraphEdgeInput{
          .logical_pk = std::string(base.LogicalPkOf(eid)),
          .src = GraphNodeKey::FromView(base.node_dict().Resolve(u)),
          .dst = GraphNodeKey::FromView(base.node_dict().Resolve(v)),
          .weight = schema.has_weights ? out_weights[pos] : 1.0,
          .label = std::move(lbl),
          .create_ts = cts,
          .delete_ts = dts,
      });
      if (!st.ok()) {
        return st;
      }
    }
  }

  // 2. Fold surviving committed delta versions with `create_ts <= compact_ts`.
  if (delta != nullptr) {
    for (const auto& [pk, chain] : delta->chains()) {
      for (const auto& ver : chain) {
        if (ver.create_ts > compact_ts) {
          continue;
        }
        uint64_t dts =
            (ver.delete_ts > compact_ts) ? kLiveDeleteTs : ver.delete_ts;
        if (dts <= safe_gc_ts) {
          continue;
        }

        Status st = builder.AddEdge(GraphEdgeInput{
            .logical_pk = pk,
            .src = ver.src,
            .dst = ver.dst,
            .weight = ver.weight,
            .label = ver.label,
            .create_ts = ver.create_ts,
            .delete_ts = dts,
        });
        if (!st.ok()) {
          return st;
        }
      }
    }
  }

  return builder.Build(
      GraphSegmentBuildOptions{.freeze_create_ts_at = min_visible_snapshot_ts});
}

}  // namespace rocksql
