#pragma once

// =============================================================================
// graph_index/graph_algorithms.hpp — Memory-Governed Cooperative Graph Ops
// =============================================================================
//
// Exposes all 10 native graph traversal and analytics operations built solely
// on top of the lock-free `GraphReadView` abstraction:
//   Traversal (`graph_traversal.cpp`):
//     1. `GraphDegree`        — O(1) on clean dense segments
//     2. `GraphNeighbors`     — 1-hop edges preserving parallel multiplicity
//     3. `GraphBfs`           — Level-synchronous K-hop BFS (deterministic
//                               `(hop, node_id)` + smallest `parent_id` +
//                               optional `materialize_path` column pruning)
//     4. `GraphShortestPath`  — Bidirectional BFS alternating smaller frontier
//     5. `GraphDijkstra`      — Binary min-heap weighted shortest path
//                               (rejects negative weights with `22023`)
//     6. `GraphReachable`     — Bidirectional BFS early-exit boolean check
//   Analytics (`graph_analytics.cpp`):
//     7. `GraphPageRank`      — Damped power iteration (unweighted default +
//                               optional `weighted = true` rejecting `w <= 0`)
//     8. `GraphWcc`           — Undirected Union-Find with canonical minimum
//                               external `component_id`
//     9. `GraphCommonNeighbors` — Deduplicated shared neighbors (O(deg_a+deg_b)
//                                 two-pointer fast path on clean segments)
//    10. `GraphJaccard`       — Exact distinct-set Jaccard similarity `[0, 1]`
//
// Every algorithm tracks scratch memory through `GraphExecContext::memory_pool`
// (`53200 OUT_OF_MEMORY`), enforces `max_hops_limit` / `max_visited_nodes`,
// polls `cancel_flag` (`57014`), and yields via `QueryExecutionBudget`.
//
// Dependency Invariant (Rule 3j):
//   Depends ONLY on `common/` and `graph_index/{graph_types,graph_read_view}`.
// =============================================================================

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/index_enums.hpp"
#include "common/base/status.hpp"
#include "graph_index/graph_read_view.hpp"
#include "graph_index/graph_types.hpp"

namespace rocksql {

// Output row for `graph_neighbors`.
struct GraphNeighborRow {
  GraphNodeKey node_id;
  std::optional<std::string> label;
  double weight = 1.0;
};

// Output row for `graph_bfs`. `path` is left empty when
// `GraphExecContext::materialize_path == false` (column pruning).
struct GraphBfsRow {
  GraphNodeKey node_id;
  int32_t hop = 0;
  std::optional<GraphNodeKey> parent_id;
  std::vector<GraphNodeKey> path;
  double path_weight = 0.0;
};

// Output row for `graph_shortest_path`.
struct GraphPathStepRow {
  int32_t step = 0;
  GraphNodeKey node_id;
  std::optional<std::string> label;
  double weight = 0.0;
};

// Output row for `graph_dijkstra`.
struct GraphDijkstraStepRow {
  int32_t step = 0;
  GraphNodeKey node_id;
  std::optional<std::string> label;
  double edge_weight = 0.0;
  double cum_weight = 0.0;
};

// Output row for `graph_pagerank`.
struct GraphPageRankRow {
  GraphNodeKey node_id;
  double score = 0.0;
};

// Output row for `graph_wcc`.
struct GraphWccRow {
  GraphNodeKey node_id;
  GraphNodeKey component_id;
};

// --- Traversal Operations (`graph_traversal.cpp`) ----------------------------

[[nodiscard]] Result<int64_t> GraphDegree(const GraphReadView& view,
                                          GraphNodeKeyView node_key,
                                          GraphDirection dir,
                                          std::optional<std::string_view> label,
                                          const GraphExecContext& ctx);

[[nodiscard]] Result<std::vector<GraphNeighborRow>> GraphNeighbors(
    const GraphReadView& view, GraphNodeKeyView node_key, GraphDirection dir,
    std::optional<std::string_view> label, const GraphExecContext& ctx);

[[nodiscard]] Result<std::vector<GraphBfsRow>> GraphBfs(
    const GraphReadView& view, GraphNodeKeyView start_key, int32_t max_hops,
    GraphDirection dir, std::optional<std::string_view> label,
    const GraphExecContext& ctx);

[[nodiscard]] Result<std::vector<GraphPathStepRow>> GraphShortestPath(
    const GraphReadView& view, GraphNodeKeyView src_key,
    GraphNodeKeyView dst_key, int32_t max_hops, GraphDirection dir,
    std::optional<std::string_view> label, const GraphExecContext& ctx);

[[nodiscard]] Result<std::vector<GraphDijkstraStepRow>> GraphDijkstra(
    const GraphReadView& view, GraphNodeKeyView src_key,
    GraphNodeKeyView dst_key, std::optional<double> max_weight,
    GraphDirection dir, std::optional<std::string_view> label,
    const GraphExecContext& ctx);

[[nodiscard]] Result<bool> GraphReachable(const GraphReadView& view,
                                          GraphNodeKeyView src_key,
                                          GraphNodeKeyView dst_key,
                                          int32_t max_hops, GraphDirection dir,
                                          std::optional<std::string_view> label,
                                          const GraphExecContext& ctx);

// --- Analytics Operations (`graph_analytics.cpp`) ----------------------------

[[nodiscard]] Result<std::vector<GraphPageRankRow>> GraphPageRank(
    const GraphReadView& view, double damping, int32_t max_iters,
    double tolerance, bool weighted, const GraphExecContext& ctx);

[[nodiscard]] Result<std::vector<GraphWccRow>> GraphWcc(
    const GraphReadView& view, const GraphExecContext& ctx);

[[nodiscard]] Result<std::vector<GraphNodeKey>> GraphCommonNeighbors(
    const GraphReadView& view, GraphNodeKeyView key_a, GraphNodeKeyView key_b,
    GraphDirection dir, std::optional<std::string_view> label,
    const GraphExecContext& ctx);

[[nodiscard]] Result<double> GraphJaccard(const GraphReadView& view,
                                          GraphNodeKeyView key_a,
                                          GraphNodeKeyView key_b,
                                          GraphDirection dir,
                                          std::optional<std::string_view> label,
                                          const GraphExecContext& ctx);

}  // namespace rocksql
