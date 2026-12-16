// =============================================================================
// graph_index/graph_traversal.cpp — Graph Traversal & Shortest-Path Algorithms
// =============================================================================

#include "graph_index/graph_algorithms.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "graph_index/graph_op_guard_internal.hpp"
#include "runtime/memory_pool.hpp"

namespace rocksql {

namespace {

using graph_detail::BufferedGraphReservation;
using graph_detail::GraphOpGuard;

[[nodiscard]] Status ValidateLabelAndKey(
    const GraphReadView& view, GraphNodeKeyView key,
    std::optional<std::string_view> label) {
  if (key.kind() != view.schema().key_kind) {
    return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                         "graph node key kind does not match index schema");
  }
  if (label.has_value() && !view.schema().has_labels) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "label filter requires a graph index configured with label_col");
  }
  return Status::Ok();
}

[[nodiscard]] Status ValidateMaxHops(int32_t max_hops,
                                     const GraphExecContext& ctx) {
  if (max_hops < 0 || static_cast<uint32_t>(max_hops) > ctx.max_hops_limit) {
    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "max_hops {} out of allowed range [0, {}]", max_hops,
                          ctx.max_hops_limit);
  }
  return Status::Ok();
}

[[nodiscard]] constexpr GraphDirection ReverseDir(GraphDirection dir) noexcept {
  switch (dir) {
    case GraphDirection::OUT:
      return GraphDirection::IN;
    case GraphDirection::IN:
      return GraphDirection::OUT;
    case GraphDirection::BOTH:
      return GraphDirection::BOTH;
  }
  return GraphDirection::IN;
}

// Lexicographical comparison for optional edge labels (NULL sorts before
// non-NULL) used to make parallel-edge selection 100% deterministic.
[[nodiscard]] int CompareOptLabel(std::optional<std::string_view> a,
                                  std::optional<std::string_view> b) noexcept {
  if (!a.has_value() && !b.has_value()) {
    return 0;
  }
  if (!a.has_value()) {
    return -1;
  }
  if (!b.has_value()) {
    return 1;
  }
  const int cmp = a->compare(*b);
  return (cmp < 0) ? -1 : ((cmp > 0) ? 1 : 0);
}

// Returns true iff edge `(w_a, tag_a)` is strictly preferred over `(w_b, tag_b)`
// (minimum weight first, then lexicographically smallest label).
[[nodiscard]] bool IsBetterEdge(const GraphReadView& view, double w_a,
                                uint32_t tag_a, double w_b,
                                uint32_t tag_b) noexcept {
  if (w_a != w_b) {
    return w_a < w_b;
  }
  return CompareOptLabel(view.ResolveEdgeLabel(tag_a),
                         view.ResolveEdgeLabel(tag_b)) < 0;
}

[[nodiscard]] std::optional<std::string> MaterializeOptLabel(
    const GraphReadView& view, uint32_t raw_label_tag) {
  if (const auto sv = view.ResolveEdgeLabel(raw_label_tag); sv.has_value()) {
    return std::string(*sv);
  }
  return std::nullopt;
}

}  // namespace

// -----------------------------------------------------------------------------
// 1. GraphDegree
// -----------------------------------------------------------------------------

Result<int64_t> GraphDegree(const GraphReadView& view,
                            GraphNodeKeyView node_key, GraphDirection dir,
                            std::optional<std::string_view> label,
                            const GraphExecContext& ctx) {
  Status st = ValidateLabelAndKey(view, node_key, label);
  if (!st.ok()) {
    return st;
  }
  GraphOpGuard guard(ctx);
  st = guard.CheckImmediate();
  if (!st.ok()) {
    return st;
  }

  const auto vid = view.LookupNode(node_key);
  if (!vid.has_value()) {
    return int64_t{0};
  }
  if (ctx.counters != nullptr) {
    ++ctx.counters->visited_nodes;
  }

  const GraphLabelFilter filter = view.PrepareLabelFilter(label);
  const uint64_t deg = view.Degree(*vid, dir, filter, ctx.counters);
  if (ctx.counters != nullptr) {
    ctx.counters->expanded_edges += deg;
  }
  return static_cast<int64_t>(deg);
}

// -----------------------------------------------------------------------------
// 2. GraphNeighbors
// -----------------------------------------------------------------------------

Result<std::vector<GraphNeighborRow>> GraphNeighbors(
    const GraphReadView& view, GraphNodeKeyView node_key, GraphDirection dir,
    std::optional<std::string_view> label, const GraphExecContext& ctx) {
  Status st = ValidateLabelAndKey(view, node_key, label);
  if (!st.ok()) {
    return st;
  }
  GraphOpGuard guard(ctx);
  st = guard.CheckImmediate();
  if (!st.ok()) {
    return st;
  }

  const auto vid = view.LookupNode(node_key);
  if (!vid.has_value()) {
    return std::vector<GraphNeighborRow>{};
  }
  if (ctx.counters != nullptr) {
    ++ctx.counters->visited_nodes;
  }

  const GraphLabelFilter filter = view.PrepareLabelFilter(label);
  if (filter.matches_nothing()) {
    return std::vector<GraphNeighborRow>{};
  }

  BufferedGraphReservation res(ctx.memory_pool);
  struct RawNb {
    GraphVid nb;
    double weight;
    uint32_t tag;
  };
  std::vector<RawNb> raw;
  Status loop_status = Status::Ok();

  view.ForEachNeighbor(
      *vid, dir, filter,
      [&](const GraphNeighborEdge& e) {
        if (ctx.counters != nullptr) {
          ++ctx.counters->expanded_edges;
        }
        loop_status = guard.Step();
        if (!loop_status.ok()) {
          return false;
        }
        loop_status = res.Reserve(sizeof(RawNb) + sizeof(GraphNeighborRow),
                                  "graph_neighbors");
        if (!loop_status.ok()) {
          return false;
        }
        raw.push_back(RawNb{e.neighbor, e.weight, e.raw_label_tag});
        return true;
      },
      ctx.counters);

  if (!loop_status.ok()) {
    return loop_status;
  }
  if (Status flush_st = res.Flush("graph_neighbors"); !flush_st.ok()) {
    return flush_st;
  }

  // Sort deterministically by `(node_id, label, weight)`.
  std::sort(raw.begin(), raw.end(),
            [&](const RawNb& a, const RawNb& b) noexcept {
              if (a.nb != b.nb) {
                const int cmp = CompareGraphNodeKeys(view.ResolveNode(a.nb),
                                                     view.ResolveNode(b.nb));
                if (cmp != 0) {
                  return cmp < 0;
                }
              }
              const int lcmp = CompareOptLabel(view.ResolveEdgeLabel(a.tag),
                                               view.ResolveEdgeLabel(b.tag));
              if (lcmp != 0) {
                return lcmp < 0;
              }
              return a.weight < b.weight;
            });

  std::vector<GraphNeighborRow> out;
  out.reserve(raw.size());
  for (const auto& r : raw) {
    out.push_back(GraphNeighborRow{
        .node_id = GraphNodeKey::FromView(view.ResolveNode(r.nb)),
        .label = MaterializeOptLabel(view, r.tag),
        .weight = r.weight,
    });
  }
  return out;
}

// -----------------------------------------------------------------------------
// 3. GraphBfs (Level-Synchronous Deterministic K-Hop BFS)
// -----------------------------------------------------------------------------

Result<std::vector<GraphBfsRow>> GraphBfs(const GraphReadView& view,
                                          GraphNodeKeyView start_key,
                                          int32_t max_hops, GraphDirection dir,
                                          std::optional<std::string_view> label,
                                          const GraphExecContext& ctx) {
  Status st = ValidateLabelAndKey(view, start_key, label);
  if (!st.ok()) {
    return st;
  }
  st = ValidateMaxHops(max_hops, ctx);
  if (!st.ok()) {
    return st;
  }

  GraphOpGuard guard(ctx);
  st = guard.CheckImmediate();
  if (!st.ok()) {
    return st;
  }

  // Closed K-hop ball `B_k(start)`: even an unknown start node yields hop 0.
  const auto start_vid = view.LookupNode(start_key);
  if (!start_vid.has_value() || max_hops == 0) {
    GraphBfsRow root_row;
    root_row.node_id = GraphNodeKey::FromView(start_key);
    root_row.hop = 0;
    root_row.parent_id = std::nullopt;
    if (ctx.materialize_path) {
      root_row.path.push_back(root_row.node_id);
    }
    root_row.path_weight = 0.0;
    if (ctx.counters != nullptr) {
      ++ctx.counters->visited_nodes;
    }
    return std::vector<GraphBfsRow>{std::move(root_row)};
  }

  const GraphLabelFilter filter = view.PrepareLabelFilter(label);
  BufferedGraphReservation res(ctx.memory_pool);

  struct BfsState {
    int32_t hop = 0;
    GraphVid parent = kInvalidGraphVid;
    double edge_weight = 0.0;
    double path_weight = 0.0;
  };
  constexpr uint64_t kPerNodeBytes = sizeof(GraphVid) + sizeof(BfsState) + 16u;

  st = res.Reserve(kPerNodeBytes + sizeof(GraphVid), "graph_bfs");
  if (!st.ok()) {
    return st;
  }

  ankerl::unordered_dense::map<GraphVid, BfsState> states;
  states.emplace(*start_vid, BfsState{0, kInvalidGraphVid, 0.0, 0.0});

  std::vector<std::vector<GraphVid>> levels;
  levels.push_back({*start_vid});

  if (ctx.counters != nullptr) {
    ++ctx.counters->visited_nodes;
  }

  if (!filter.matches_nothing()) {
    // On clean dense segments every `GraphVid` in `[0, base_nodes)` was
    // assigned by `GraphNodeDict::BuildImmutableSorted` in strict ascending
    // `CompareGraphNodeKeys` order, so integer comparison `a < b` is bit-exact
    // with canonical external-key comparison and avoids per-compare
    // `ResolveNode` lookups on `UUID` / `TEXT` graphs.
    const bool clean_sorted_vids = view.IsCleanDenseSegment();

    for (int32_t h = 0; h < max_hops && !levels.back().empty(); ++h) {
      const std::vector<GraphVid>& cur_level = levels.back();
      std::vector<GraphVid> next_level;
      Status loop_status = Status::Ok();

      // `cur_level` is already sorted ascending by canonical `node_id`, so the
      // first `u` reaching an unvisited `v` at level `h + 1` is guaranteed to
      // have the smallest canonical `parent_id`.
      for (const GraphVid u : cur_level) {
        const double u_path_weight = states.at(u).path_weight;
        view.ForEachNeighbor(
            u, dir, filter,
            [&](const GraphNeighborEdge& e) {
              if (ctx.counters != nullptr) {
                ++ctx.counters->expanded_edges;
              }
              loop_status = guard.Step();
              if (!loop_status.ok()) {
                return false;
              }

              const auto it = states.find(e.neighbor);
              if (it == states.end()) {
                if (states.size() >= ctx.max_visited_nodes) {
                  loop_status = Status::Errorf(
                      SqlState::OUT_OF_MEMORY,
                      "graph_bfs exceeded graph.max_visited_nodes ({})",
                      ctx.max_visited_nodes);
                  return false;
                }
                loop_status =
                    res.Reserve(kPerNodeBytes + sizeof(GraphVid), "graph_bfs");
                if (!loop_status.ok()) {
                  return false;
                }
                states.emplace(e.neighbor, BfsState{h + 1, u, e.weight,
                                                    u_path_weight + e.weight});
                next_level.push_back(e.neighbor);
                if (ctx.counters != nullptr) {
                  ++ctx.counters->visited_nodes;
                }
              } else if (it->second.hop == h + 1 && it->second.parent == u &&
                         e.weight < it->second.edge_weight) {
                // Parallel edge from the same winning parent: keep min weight.
                it->second.edge_weight = e.weight;
                it->second.path_weight = u_path_weight + e.weight;
              }
              return true;
            },
            ctx.counters);

        if (!loop_status.ok()) {
          return loop_status;
        }
      }

      if (next_level.empty()) {
        break;
      }

      // Sort next frontier by canonical external `node_id` so both output order
      // and next-level `smallest parent_id` tie-breaking are 100% deterministic.
      if (clean_sorted_vids) {
        std::sort(next_level.begin(), next_level.end());
      } else {
        std::sort(next_level.begin(), next_level.end(),
                  [&](GraphVid a, GraphVid b) noexcept {
                    return CompareGraphNodeKeys(view.ResolveNode(a),
                                                view.ResolveNode(b)) < 0;
                  });
      }
      levels.push_back(std::move(next_level));
    }
  }

  // Materialize rows in `(hop, node_id)` order.
  std::vector<GraphBfsRow> out;
  st = res.Reserve(states.size() * sizeof(GraphBfsRow), "graph_bfs");
  if (!st.ok()) {
    return st;
  }
  st = res.Flush("graph_bfs");
  if (!st.ok()) {
    return st;
  }
  out.reserve(states.size());

  std::vector<GraphVid> path_scratch;
  for (const auto& lvl : levels) {
    for (const GraphVid v : lvl) {
      const BfsState& s = states.at(v);
      GraphBfsRow row;
      row.node_id = GraphNodeKey::FromView(view.ResolveNode(v));
      row.hop = s.hop;
      if (s.parent != kInvalidGraphVid) {
        row.parent_id = GraphNodeKey::FromView(view.ResolveNode(s.parent));
      }
      row.path_weight = s.path_weight;

      if (ctx.materialize_path) {
        path_scratch.clear();
        GraphVid cur = v;
        while (cur != kInvalidGraphVid) {
          path_scratch.push_back(cur);
          cur = states.at(cur).parent;
        }
        st = res.Reserve(path_scratch.size() * sizeof(GraphNodeKey),
                         "graph_bfs");
        if (!st.ok()) {
          return st;
        }
        row.path.reserve(path_scratch.size());
        for (auto it = path_scratch.rbegin(); it != path_scratch.rend(); ++it) {
          row.path.push_back(GraphNodeKey::FromView(view.ResolveNode(*it)));
        }
      }

      out.push_back(std::move(row));
    }
  }

  // Commit any trailing sub-threshold `row.path` reservations so
  // `materialize_path=true` cannot silently overshoot `work_mem`.
  st = res.Flush("graph_bfs");
  if (!st.ok()) {
    return st;
  }

  return out;
}

// -----------------------------------------------------------------------------
// 4 & 6. Bidirectional BFS Core (`GraphShortestPath` + `GraphReachable`)
// -----------------------------------------------------------------------------

namespace {

struct BiBfsState {
  int32_t depth = 0;
  GraphVid parent = kInvalidGraphVid;
  double edge_weight = 0.0;
  uint32_t edge_label_tag = 0;
};

[[nodiscard]] Result<std::vector<GraphPathStepRow>> RunBidirectionalBfs(
    const GraphReadView& view, GraphNodeKeyView src_key,
    GraphNodeKeyView dst_key, int32_t max_hops, GraphDirection dir,
    std::optional<std::string_view> label, const GraphExecContext& ctx,
    bool reachability_only, bool* out_reachable) {
  Status st = ValidateLabelAndKey(view, src_key, label);
  if (!st.ok()) {
    return st;
  }
  st = ValidateLabelAndKey(view, dst_key, label);
  if (!st.ok()) {
    return st;
  }
  st = ValidateMaxHops(max_hops, ctx);
  if (!st.ok()) {
    return st;
  }

  GraphOpGuard guard(ctx);
  st = guard.CheckImmediate();
  if (!st.ok()) {
    return st;
  }

  if (src_key == dst_key) {
    if (out_reachable != nullptr) {
      *out_reachable = true;
    }
    if (reachability_only) {
      return std::vector<GraphPathStepRow>{};
    }
    return std::vector<GraphPathStepRow>{GraphPathStepRow{
        .step = 0,
        .node_id = GraphNodeKey::FromView(src_key),
        .label = std::nullopt,
        .weight = 0.0,
    }};
  }

  if (max_hops == 0) {
    if (out_reachable != nullptr) {
      *out_reachable = false;
    }
    return std::vector<GraphPathStepRow>{};
  }

  const auto src_vid = view.LookupNode(src_key);
  const auto dst_vid = view.LookupNode(dst_key);
  const GraphLabelFilter filter = view.PrepareLabelFilter(label);
  if (!src_vid.has_value() || !dst_vid.has_value() ||
      filter.matches_nothing()) {
    if (out_reachable != nullptr) {
      *out_reachable = false;
    }
    return std::vector<GraphPathStepRow>{};
  }

  BufferedGraphReservation res(ctx.memory_pool);
  constexpr uint64_t kStateBytes = sizeof(GraphVid) + sizeof(BiBfsState) + 16u;
  st =
      res.Reserve(2u * (kStateBytes + sizeof(GraphVid)), "graph_shortest_path");
  if (!st.ok()) {
    return st;
  }

  ankerl::unordered_dense::map<GraphVid, BiBfsState> fwd_states;
  ankerl::unordered_dense::map<GraphVid, BiBfsState> bwd_states;
  fwd_states.emplace(*src_vid, BiBfsState{0, kInvalidGraphVid, 0.0, 0u});
  bwd_states.emplace(*dst_vid, BiBfsState{0, kInvalidGraphVid, 0.0, 0u});

  std::vector<GraphVid> fwd_frontier = {*src_vid};
  std::vector<GraphVid> bwd_frontier = {*dst_vid};
  int32_t fwd_depth = 0;
  int32_t bwd_depth = 0;

  if (ctx.counters != nullptr) {
    ctx.counters->visited_nodes += 2u;
  }

  const GraphDirection bwd_dir = ReverseDir(dir);
  bool found = false;
  GraphVid best_meet = kInvalidGraphVid;
  GraphVid best_from = kInvalidGraphVid;
  double best_edge_w = 0.0;
  uint32_t best_edge_tag = 0u;
  bool met_during_fwd = true;

  auto consider_meeting = [&](GraphVid from_u, GraphVid meet_v, double w,
                              uint32_t tag, bool expanding_fwd) noexcept {
    if (!found) {
      found = true;
      best_meet = meet_v;
      best_from = from_u;
      best_edge_w = w;
      best_edge_tag = tag;
      met_during_fwd = expanding_fwd;
      return;
    }
    // Prefer deterministic minimum connecting edge weight, then label, then
    // canonical meeting node key.
    if (IsBetterEdge(view, w, tag, best_edge_w, best_edge_tag)) {
      best_meet = meet_v;
      best_from = from_u;
      best_edge_w = w;
      best_edge_tag = tag;
      met_during_fwd = expanding_fwd;
    } else if (w == best_edge_w &&
               CompareOptLabel(view.ResolveEdgeLabel(tag),
                               view.ResolveEdgeLabel(best_edge_tag)) == 0 &&
               CompareGraphNodeKeys(view.ResolveNode(meet_v),
                                    view.ResolveNode(best_meet)) < 0) {
      best_meet = meet_v;
      best_from = from_u;
      best_edge_w = w;
      best_edge_tag = tag;
      met_during_fwd = expanding_fwd;
    }
  };

  while (!fwd_frontier.empty() && !bwd_frontier.empty() &&
         (fwd_depth + bwd_depth) < max_hops && !found) {
    const bool expand_fwd = (fwd_frontier.size() <= bwd_frontier.size());
    auto& active_frontier = expand_fwd ? fwd_frontier : bwd_frontier;
    auto& active_states = expand_fwd ? fwd_states : bwd_states;
    const auto& other_states = expand_fwd ? bwd_states : fwd_states;
    const GraphDirection step_dir = expand_fwd ? dir : bwd_dir;
    const int32_t next_depth = (expand_fwd ? fwd_depth : bwd_depth) + 1;

    std::vector<GraphVid> next_frontier;
    Status loop_status = Status::Ok();

    for (const GraphVid u : active_frontier) {
      view.ForEachNeighbor(
          u, step_dir, filter,
          [&](const GraphNeighborEdge& e) {
            if (ctx.counters != nullptr) {
              ++ctx.counters->expanded_edges;
            }
            loop_status = guard.Step();
            if (!loop_status.ok()) {
              return false;
            }

            if (other_states.contains(e.neighbor)) {
              consider_meeting(u, e.neighbor, e.weight, e.raw_label_tag,
                               expand_fwd);
              if (reachability_only) {
                return false;  // Early exit for `graph_reachable`.
              }
            }

            if (!found) {
              const auto it = active_states.find(e.neighbor);
              if (it == active_states.end()) {
                if ((fwd_states.size() + bwd_states.size()) >=
                    ctx.max_visited_nodes) {
                  loop_status = Status::Errorf(
                      SqlState::OUT_OF_MEMORY,
                      "graph_shortest_path exceeded graph.max_visited_nodes "
                      "({})",
                      ctx.max_visited_nodes);
                  return false;
                }
                loop_status = res.Reserve(kStateBytes + sizeof(GraphVid),
                                          "graph_shortest_path");
                if (!loop_status.ok()) {
                  return false;
                }
                active_states.emplace(
                    e.neighbor,
                    BiBfsState{next_depth, u, e.weight, e.raw_label_tag});
                next_frontier.push_back(e.neighbor);
                if (ctx.counters != nullptr) {
                  ++ctx.counters->visited_nodes;
                }
              } else if (it->second.depth == next_depth &&
                         it->second.parent == u &&
                         IsBetterEdge(view, e.weight, e.raw_label_tag,
                                      it->second.edge_weight,
                                      it->second.edge_label_tag)) {
                it->second.edge_weight = e.weight;
                it->second.edge_label_tag = e.raw_label_tag;
              }
            }
            return true;
          },
          ctx.counters);

      if (!loop_status.ok()) {
        return loop_status;
      }
      if (found && reachability_only) {
        break;
      }
    }

    if (expand_fwd) {
      ++fwd_depth;
      fwd_frontier = std::move(next_frontier);
    } else {
      ++bwd_depth;
      bwd_frontier = std::move(next_frontier);
    }
  }

  // Flush any trailing sub-threshold frontier reservations before early exits
  // or path materialization so neither `!found` nor `reachability_only` can
  // silently overshoot `work_mem`.
  st = res.Flush("graph_shortest_path");
  if (!st.ok()) {
    return st;
  }

  if (out_reachable != nullptr) {
    *out_reachable = found;
  }
  if (!found || reachability_only) {
    return std::vector<GraphPathStepRow>{};
  }

  // Reconstruct `src -> ... -> dst` from the forward and backward parent trees.
  struct EdgeStep {
    GraphVid vid;
    double weight;
    uint32_t tag;
  };

  std::vector<EdgeStep> left_half;
  GraphVid cur = met_during_fwd ? best_from : best_meet;
  while (cur != kInvalidGraphVid) {
    const BiBfsState& s = fwd_states.at(cur);
    st = res.Reserve(sizeof(EdgeStep), "graph_shortest_path");
    if (!st.ok()) {
      return st;
    }
    left_half.push_back(EdgeStep{cur, s.edge_weight, s.edge_label_tag});
    cur = s.parent;
  }
  std::reverse(left_half.begin(), left_half.end());

  std::vector<EdgeStep> full_path = std::move(left_half);
  if (met_during_fwd) {
    // Connecting edge: `best_from -> best_meet`, followed by backward chain
    // from `best_meet` toward `dst`.
    st = res.Reserve(sizeof(EdgeStep), "graph_shortest_path");
    if (!st.ok()) {
      return st;
    }
    full_path.push_back(EdgeStep{best_meet, best_edge_w, best_edge_tag});
    cur = best_meet;
    while (true) {
      const BiBfsState& s = bwd_states.at(cur);
      if (s.parent == kInvalidGraphVid) {
        break;
      }
      st = res.Reserve(sizeof(EdgeStep), "graph_shortest_path");
      if (!st.ok()) {
        return st;
      }
      full_path.push_back(EdgeStep{s.parent, s.edge_weight, s.edge_label_tag});
      cur = s.parent;
    }
  } else {
    // Connecting edge: `best_meet -> best_from` (discovered backward from
    // `best_from` to `best_meet`), followed by backward chain from `best_from`.
    st = res.Reserve(sizeof(EdgeStep), "graph_shortest_path");
    if (!st.ok()) {
      return st;
    }
    full_path.push_back(EdgeStep{best_from, best_edge_w, best_edge_tag});
    cur = best_from;
    while (true) {
      const BiBfsState& s = bwd_states.at(cur);
      if (s.parent == kInvalidGraphVid) {
        break;
      }
      st = res.Reserve(sizeof(EdgeStep), "graph_shortest_path");
      if (!st.ok()) {
        return st;
      }
      full_path.push_back(EdgeStep{s.parent, s.edge_weight, s.edge_label_tag});
      cur = s.parent;
    }
  }

  st = res.Reserve(full_path.size() * sizeof(GraphPathStepRow),
                   "graph_shortest_path");
  if (!st.ok()) {
    return st;
  }
  st = res.Flush("graph_shortest_path");
  if (!st.ok()) {
    return st;
  }

  std::vector<GraphPathStepRow> out;
  out.reserve(full_path.size());
  for (size_t i = 0; i < full_path.size(); ++i) {
    out.push_back(GraphPathStepRow{
        .step = static_cast<int32_t>(i),
        .node_id = GraphNodeKey::FromView(view.ResolveNode(full_path[i].vid)),
        .label = (i == 0u) ? std::nullopt
                           : MaterializeOptLabel(view, full_path[i].tag),
        .weight = (i == 0u) ? 0.0 : full_path[i].weight,
    });
  }
  return out;
}

}  // namespace

Result<std::vector<GraphPathStepRow>> GraphShortestPath(
    const GraphReadView& view, GraphNodeKeyView src_key,
    GraphNodeKeyView dst_key, int32_t max_hops, GraphDirection dir,
    std::optional<std::string_view> label, const GraphExecContext& ctx) {
  return RunBidirectionalBfs(view, src_key, dst_key, max_hops, dir, label, ctx,
                             /*reachability_only=*/false, nullptr);
}

Result<bool> GraphReachable(const GraphReadView& view, GraphNodeKeyView src_key,
                            GraphNodeKeyView dst_key, int32_t max_hops,
                            GraphDirection dir,
                            std::optional<std::string_view> label,
                            const GraphExecContext& ctx) {
  bool reachable = false;
  auto res =
      RunBidirectionalBfs(view, src_key, dst_key, max_hops, dir, label, ctx,
                          /*reachability_only=*/true, &reachable);
  if (!res.ok()) {
    return res.status();
  }
  return reachable;
}

// -----------------------------------------------------------------------------
// 5. GraphDijkstra (Binary Min-Heap Weighted Shortest Path)
// -----------------------------------------------------------------------------

Result<std::vector<GraphDijkstraStepRow>> GraphDijkstra(
    const GraphReadView& view, GraphNodeKeyView src_key,
    GraphNodeKeyView dst_key, std::optional<double> max_weight,
    GraphDirection dir, std::optional<std::string_view> label,
    const GraphExecContext& ctx) {
  Status st = ValidateLabelAndKey(view, src_key, label);
  if (!st.ok()) {
    return st;
  }
  st = ValidateLabelAndKey(view, dst_key, label);
  if (!st.ok()) {
    return st;
  }
  if (max_weight.has_value()) {
    if (std::isnan(*max_weight) || *max_weight < 0.0) {
      return Status::Error(SqlState::INVALID_PARAMETER_VALUE,
                           "graph_dijkstra: max_weight must be non-negative");
    }
    if (std::isinf(*max_weight)) {
      max_weight.reset();
    }
  }

  GraphOpGuard guard(ctx);
  st = guard.CheckImmediate();
  if (!st.ok()) {
    return st;
  }

  if (src_key == dst_key) {
    return std::vector<GraphDijkstraStepRow>{GraphDijkstraStepRow{
        .step = 0,
        .node_id = GraphNodeKey::FromView(src_key),
        .label = std::nullopt,
        .edge_weight = 0.0,
        .cum_weight = 0.0,
    }};
  }

  const auto src_vid = view.LookupNode(src_key);
  const auto dst_vid = view.LookupNode(dst_key);
  const GraphLabelFilter filter = view.PrepareLabelFilter(label);
  if (!src_vid.has_value() || !dst_vid.has_value() ||
      filter.matches_nothing()) {
    return std::vector<GraphDijkstraStepRow>{};
  }

  struct HeapItem {
    double dist = 0.0;
    GraphVid vid = kInvalidGraphVid;

    [[nodiscard]] bool operator>(const HeapItem& o) const noexcept {
      return (dist != o.dist) ? (dist > o.dist) : (vid > o.vid);
    }
  };

  struct DijkState {
    double dist = std::numeric_limits<double>::infinity();
    GraphVid parent = kInvalidGraphVid;
    double edge_weight = 0.0;
    uint32_t edge_label_tag = 0;
    bool settled = false;
  };

  BufferedGraphReservation res(ctx.memory_pool);
  constexpr uint64_t kStateBytes = sizeof(GraphVid) + sizeof(DijkState) + 16u;
  st = res.Reserve(2u * (kStateBytes + sizeof(HeapItem)), "graph_dijkstra");
  if (!st.ok()) {
    return st;
  }

  using DijkMap = ankerl::unordered_dense::map<GraphVid, DijkState>;
  using DijkHeap =
      std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<>>;

  DijkMap fwd_states;
  DijkMap bwd_states;
  DijkHeap pq_f;
  DijkHeap pq_b;

  fwd_states.emplace(*src_vid,
                     DijkState{0.0, kInvalidGraphVid, 0.0, 0u, false});
  bwd_states.emplace(*dst_vid,
                     DijkState{0.0, kInvalidGraphVid, 0.0, 0u, false});
  pq_f.push(HeapItem{0.0, *src_vid});
  pq_b.push(HeapItem{0.0, *dst_vid});

  const GraphDirection bwd_dir = ReverseDir(dir);
  constexpr double kInf = std::numeric_limits<double>::infinity();

  // Best complete `src -> ... -> meet_u -> meet_v -> ... -> dst` path found so
  // far. Storing the bridging edge `(meet_u -> meet_v, meet_w, meet_tag)` keeps
  // forward (`src -> meet_u`) and backward (`meet_v -> dst`) parent trees
  // cleanly decoupled across parallel edges and zero-weight plateaus.
  bool found = false;
  double best_mu = kInf;
  GraphVid meet_u = kInvalidGraphVid;
  GraphVid meet_v = kInvalidGraphVid;
  double meet_w = 0.0;
  uint32_t meet_tag = 0u;

  auto consider_bridge = [&](GraphVid u, GraphVid v, double w, uint32_t tag,
                             double cand_total) noexcept {
    if (max_weight.has_value() && cand_total > *max_weight) {
      return;
    }
    if (!found || cand_total < best_mu ||
        (cand_total == best_mu && u == meet_u && v == meet_v &&
         IsBetterEdge(view, w, tag, meet_w, meet_tag))) {
      found = true;
      best_mu = cand_total;
      meet_u = u;
      meet_v = v;
      meet_w = w;
      meet_tag = tag;
    }
  };

  auto prune_stale = [](DijkHeap& pq, const DijkMap& states) noexcept {
    while (!pq.empty()) {
      const HeapItem& top = pq.top();
      const auto it = states.find(top.vid);
      if (it == states.end() || it->second.settled ||
          top.dist > it->second.dist) {
        pq.pop();
        continue;
      }
      break;
    }
  };

  while (true) {
    prune_stale(pq_f, fwd_states);
    prune_stale(pq_b, bwd_states);
    if (pq_f.empty() || pq_b.empty()) {
      break;
    }

    const double top_f = pq_f.top().dist;
    const double top_b = pq_b.top().dist;

    // Optimality stopping criterion for non-negative weights: any path through
    // unsettled vertices has length `>= top_f + top_b`.
    if (max_weight.has_value() && (top_f + top_b) > *max_weight) {
      break;
    }
    if (found && (top_f + top_b) >= best_mu) {
      break;
    }

    const bool expand_fwd =
        (top_f != top_b) ? (top_f < top_b) : (pq_f.size() <= pq_b.size());
    DijkHeap& active_pq = expand_fwd ? pq_f : pq_b;
    DijkMap& active_states = expand_fwd ? fwd_states : bwd_states;
    const DijkMap& other_states = expand_fwd ? bwd_states : fwd_states;
    const GraphDirection step_dir = expand_fwd ? dir : bwd_dir;

    const HeapItem top = active_pq.top();
    active_pq.pop();

    active_states.at(top.vid).settled = true;
    if (ctx.counters != nullptr) {
      ++ctx.counters->visited_nodes;
    }

    Status loop_status = Status::Ok();
    view.ForEachNeighbor(
        top.vid, step_dir, filter,
        [&](const GraphNeighborEdge& e) {
          if (ctx.counters != nullptr) {
            ++ctx.counters->expanded_edges;
          }
          loop_status = guard.Step();
          if (!loop_status.ok()) {
            return false;
          }

          if (!std::isfinite(e.weight) || e.weight < 0.0) {
            loop_status = Status::Error(
                SqlState::INVALID_PARAMETER_VALUE,
                "graph_dijkstra encountered negative or non-finite edge "
                "weight");
            return false;
          }

          const double cand_dist = top.dist + e.weight;
          if (max_weight.has_value() && cand_dist > *max_weight) {
            return true;
          }

          // Check whether relaxing this edge bridges into the opposite
          // frontier (`u -> v` in forward direction).
          if (const auto oit = other_states.find(e.neighbor);
              oit != other_states.end()) {
            const double cand_total = cand_dist + oit->second.dist;
            if (expand_fwd) {
              consider_bridge(top.vid, e.neighbor, e.weight, e.raw_label_tag,
                              cand_total);
            } else {
              consider_bridge(e.neighbor, top.vid, e.weight, e.raw_label_tag,
                              cand_total);
            }
          }

          const auto it = active_states.find(e.neighbor);
          if (it == active_states.end()) {
            if ((fwd_states.size() + bwd_states.size()) >=
                ctx.max_visited_nodes) {
              loop_status = Status::Errorf(
                  SqlState::OUT_OF_MEMORY,
                  "graph_dijkstra exceeded graph.max_visited_nodes ({})",
                  ctx.max_visited_nodes);
              return false;
            }
            loop_status =
                res.Reserve(kStateBytes + sizeof(HeapItem), "graph_dijkstra");
            if (!loop_status.ok()) {
              return false;
            }
            active_states.emplace(e.neighbor,
                                  DijkState{cand_dist, top.vid, e.weight,
                                            e.raw_label_tag, false});
            active_pq.push(HeapItem{cand_dist, e.neighbor});
          } else if (!it->second.settled &&
                     (cand_dist < it->second.dist ||
                      (cand_dist == it->second.dist &&
                       it->second.parent == top.vid &&
                       IsBetterEdge(view, e.weight, e.raw_label_tag,
                                    it->second.edge_weight,
                                    it->second.edge_label_tag)))) {
            const bool improved_dist = (cand_dist < it->second.dist);
            it->second.dist = cand_dist;
            it->second.parent = top.vid;
            it->second.edge_weight = e.weight;
            it->second.edge_label_tag = e.raw_label_tag;
            if (improved_dist) {
              loop_status = res.Reserve(sizeof(HeapItem), "graph_dijkstra");
              if (!loop_status.ok()) {
                return false;
              }
              active_pq.push(HeapItem{cand_dist, e.neighbor});
            }
          }
          return true;
        },
        ctx.counters);

    if (!loop_status.ok()) {
      return loop_status;
    }
  }

  if (!found) {
    // Flush trailing sub-threshold state/heap reservations so unreachable
    // searches cannot silently exceed `work_mem`.
    st = res.Flush("graph_dijkstra");
    if (!st.ok()) {
      return st;
    }
    return std::vector<GraphDijkstraStepRow>{};
  }

  // Reconstruct forward prefix `src_vid -> ... -> meet_u`.
  struct RawStep {
    GraphVid vid = kInvalidGraphVid;
    double edge_weight = 0.0;
    uint32_t edge_label_tag = 0u;
  };
  std::vector<RawStep> prefix;
  GraphVid cur = meet_u;
  while (cur != kInvalidGraphVid) {
    const DijkState& s = fwd_states.at(cur);
    st = res.Reserve(sizeof(RawStep), "graph_dijkstra");
    if (!st.ok()) {
      return st;
    }
    prefix.push_back(RawStep{cur, s.edge_weight, s.edge_label_tag});
    cur = s.parent;
  }
  std::reverse(prefix.begin(), prefix.end());

  // Append bridging edge `(meet_u -> meet_v)` and backward suffix
  // `meet_v -> ... -> dst_vid`.
  st = res.Reserve(sizeof(RawStep), "graph_dijkstra");
  if (!st.ok()) {
    return st;
  }
  prefix.push_back(RawStep{meet_v, meet_w, meet_tag});

  cur = meet_v;
  while (cur != *dst_vid) {
    const DijkState& s = bwd_states.at(cur);
    const GraphVid next_v = s.parent;
    st = res.Reserve(sizeof(RawStep), "graph_dijkstra");
    if (!st.ok()) {
      return st;
    }
    prefix.push_back(RawStep{next_v, s.edge_weight, s.edge_label_tag});
    cur = next_v;
  }

  st = res.Reserve(prefix.size() * sizeof(GraphDijkstraStepRow),
                   "graph_dijkstra");
  if (!st.ok()) {
    return st;
  }
  st = res.Flush("graph_dijkstra");
  if (!st.ok()) {
    return st;
  }

  std::vector<GraphDijkstraStepRow> out;
  out.reserve(prefix.size());
  double cum_w = 0.0;
  for (size_t i = 0; i < prefix.size(); ++i) {
    const double ew = (i == 0u) ? 0.0 : prefix[i].edge_weight;
    cum_w += ew;
    out.push_back(GraphDijkstraStepRow{
        .step = static_cast<int32_t>(i),
        .node_id = GraphNodeKey::FromView(view.ResolveNode(prefix[i].vid)),
        .label = (i == 0u)
                     ? std::nullopt
                     : MaterializeOptLabel(view, prefix[i].edge_label_tag),
        .edge_weight = ew,
        .cum_weight = cum_w,
    });
  }
  return out;
}

}  // namespace rocksql
