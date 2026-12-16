// =============================================================================
// tests/unit/graph_algorithms_test.cpp — Native Graph Algorithms Unit Tests
// =============================================================================
//
// Exercises all 10 memory-governed, cooperative graph operations over
// `GraphReadView`:
//   - Traversal: `GraphDegree`, `GraphNeighbors`, `GraphBfs`,
//     `GraphShortestPath`, `GraphDijkstra`, `GraphReachable`
//   - Analytics: `GraphPageRank` (unweighted & weighted), `GraphWcc`,
//     `GraphCommonNeighbors`, `GraphJaccard`
//   - Governance & Edge Cases: `OperatorMemoryPool` / `work_mem` OOM (`53200`),
//     `max_visited_nodes` (`53200`), `max_hops` / negative-weight / invalid
//     label filter (`22023`), and `cancel_flag` (`57014`).
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <random>
#include <string>
#include <vector>

#include "common/base/index_enums.hpp"
#include "graph_index/graph_algorithms.hpp"
#include "graph_index/graph_delta_store.hpp"
#include "graph_index/graph_read_view.hpp"
#include "graph_index/graph_segment.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/workload_budget.hpp"

namespace rocksql {
namespace {

PgUuid MakeAlgoUuid(uint8_t hi, uint8_t lo) noexcept {
  PgUuid u{};
  u.bytes[0] = hi;
  u.bytes[15] = lo;
  return u;
}

std::shared_ptr<const GraphSegment> BuildInt64Segment(
    bool directed, bool has_weights, bool has_labels,
    std::vector<GraphEdgeInput> edges) {
  GraphSchemaConfig schema{GraphNodeKeyKind::INT64, directed, has_weights,
                           has_labels};
  GraphSegmentBuilder builder(schema);
  for (auto& e : edges) {
    auto st = builder.AddEdge(std::move(e));
    EXPECT_TRUE(st.ok()) << st.message();
  }
  auto seg = builder.Build();
  EXPECT_TRUE(seg.ok()) << seg.status().message();
  return std::make_shared<GraphSegment>(std::move(seg.value()));
}

TEST(GraphAlgorithmsTest, DegreeAndNeighborsDeterminismAndLabelValidation) {
  // Directed labeled weighted graph with parallel edges (1->2).
  auto seg = BuildInt64Segment(
      /*directed=*/true, /*has_weights=*/true, /*has_labels=*/true,
      {
          {"e1", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 5.0, "Z", 1},
          {"e2", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 2.0, "A", 1},
          {"e3", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 1.0, "A", 1},
          {"e4", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 3.0,
           std::nullopt, 1},
          {"e5", GraphNodeKey::Int64(3), GraphNodeKey::Int64(1), 4.0, "A", 1},
      });
  GraphReadView view(seg, nullptr, nullptr, nullptr, /*read_ts=*/10);
  GraphExecContext ctx;

  auto deg_out = GraphDegree(view, GraphNodeKeyView::Int64(1),
                             GraphDirection::OUT, std::nullopt, ctx);
  ASSERT_TRUE(deg_out.ok());
  EXPECT_EQ(deg_out.value(), 4);

  auto deg_lbl = GraphDegree(view, GraphNodeKeyView::Int64(1),
                             GraphDirection::OUT, "A", ctx);
  ASSERT_TRUE(deg_lbl.ok());
  EXPECT_EQ(deg_lbl.value(), 2);

  auto deg_missing = GraphDegree(view, GraphNodeKeyView::Int64(999),
                                 GraphDirection::OUT, std::nullopt, ctx);
  ASSERT_TRUE(deg_missing.ok());
  EXPECT_EQ(deg_missing.value(), 0);

  // `GraphNeighbors` preserves parallel edges sorted by `(node_id, label, weight)`
  // (NULL label sorts before non-NULL, or deterministically consistent).
  auto nbs = GraphNeighbors(view, GraphNodeKeyView::Int64(1),
                            GraphDirection::OUT, std::nullopt, ctx);
  ASSERT_TRUE(nbs.ok());
  ASSERT_EQ(nbs.value().size(), 4u);
  EXPECT_EQ(nbs.value()[0].label, std::nullopt);
  EXPECT_EQ(nbs.value()[1].label, std::optional<std::string>("A"));
  EXPECT_DOUBLE_EQ(nbs.value()[1].weight, 1.0);
  EXPECT_EQ(nbs.value()[2].label, std::optional<std::string>("A"));
  EXPECT_DOUBLE_EQ(nbs.value()[2].weight, 2.0);
  EXPECT_EQ(nbs.value()[3].label, std::optional<std::string>("Z"));

  // Non-NULL label filter on an UNLABELED index must fail with 22023.
  auto unlab_seg =
      BuildInt64Segment(true, false, false,
                        {{"u1", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2),
                          1.0, std::nullopt, 1}});
  GraphReadView unlab_view(unlab_seg, nullptr, nullptr, nullptr, 10);
  auto bad_deg = GraphDegree(unlab_view, GraphNodeKeyView::Int64(1),
                             GraphDirection::OUT, "ANY", ctx);
  ASSERT_FALSE(bad_deg.ok());
  EXPECT_EQ(bad_deg.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
}

TEST(GraphAlgorithmsTest, BfsDeterministicTieBreakingAndPathPruning) {
  // Diamond: 1 -> {2, 3} -> 4, with parallel edges (1->2) weights 5.0 and 1.5.
  auto seg =
      BuildInt64Segment(true, true, false,
                        {
                            {"e1a", GraphNodeKey::Int64(1),
                             GraphNodeKey::Int64(2), 5.0, std::nullopt, 1},
                            {"e1b", GraphNodeKey::Int64(1),
                             GraphNodeKey::Int64(2), 1.5, std::nullopt, 1},
                            {"e2", GraphNodeKey::Int64(1),
                             GraphNodeKey::Int64(3), 1.0, std::nullopt, 1},
                            {"e3", GraphNodeKey::Int64(3),
                             GraphNodeKey::Int64(4), 0.5, std::nullopt, 1},
                            {"e4", GraphNodeKey::Int64(2),
                             GraphNodeKey::Int64(4), 2.0, std::nullopt, 1},
                        });
  GraphReadView view(seg, nullptr, nullptr, nullptr, 10);

  GraphExecContext ctx;
  ctx.materialize_path = true;
  auto res = GraphBfs(view, GraphNodeKeyView::Int64(1), /*max_hops=*/2,
                      GraphDirection::OUT, std::nullopt, ctx);
  ASSERT_TRUE(res.ok()) << res.status().message();
  const auto& rows = res.value();
  ASSERT_EQ(rows.size(), 4u);

  // Ordered strictly by `(hop, node_id)`: (0, 1), (1, 2), (1, 3), (2, 4).
  EXPECT_EQ(rows[0].node_id, GraphNodeKey::Int64(1));
  EXPECT_EQ(rows[0].hop, 0);
  EXPECT_EQ(rows[0].parent_id, std::nullopt);
  EXPECT_EQ(rows[0].path, (std::vector<GraphNodeKey>{GraphNodeKey::Int64(1)}));
  EXPECT_DOUBLE_EQ(rows[0].path_weight, 0.0);

  EXPECT_EQ(rows[1].node_id, GraphNodeKey::Int64(2));
  EXPECT_EQ(rows[1].hop, 1);
  EXPECT_EQ(rows[1].parent_id, GraphNodeKey::Int64(1));
  EXPECT_DOUBLE_EQ(rows[1].path_weight, 1.5);  // Min parallel edge weight!

  EXPECT_EQ(rows[2].node_id, GraphNodeKey::Int64(3));
  EXPECT_EQ(rows[2].hop, 1);

  // Node 4 is reachable via both 2 and 3 at hop 2 -> smallest parent_id (2) wins!
  EXPECT_EQ(rows[3].node_id, GraphNodeKey::Int64(4));
  EXPECT_EQ(rows[3].hop, 2);
  EXPECT_EQ(rows[3].parent_id, GraphNodeKey::Int64(2));
  EXPECT_DOUBLE_EQ(rows[3].path_weight, 3.5);
  EXPECT_EQ(rows[3].path, (std::vector<GraphNodeKey>{GraphNodeKey::Int64(1),
                                                     GraphNodeKey::Int64(2),
                                                     GraphNodeKey::Int64(4)}));

  // Column pruning (`materialize_path = false`) skips building `path` vectors.
  ctx.materialize_path = false;
  auto pruned = GraphBfs(view, GraphNodeKeyView::Int64(1), 2,
                         GraphDirection::OUT, std::nullopt, ctx);
  ASSERT_TRUE(pruned.ok());
  ASSERT_EQ(pruned.value().size(), 4u);
  for (const auto& r : pruned.value()) {
    EXPECT_TRUE(r.path.empty());
  }

  // Unknown start node emits closed 0-hop ball: 1 row `(start, 0, NULL, [start], 0)`.
  ctx.materialize_path = true;
  auto unknown = GraphBfs(view, GraphNodeKeyView::Int64(999), 2,
                          GraphDirection::OUT, std::nullopt, ctx);
  ASSERT_TRUE(unknown.ok());
  ASSERT_EQ(unknown.value().size(), 1u);
  EXPECT_EQ(unknown.value()[0].node_id, GraphNodeKey::Int64(999));
  EXPECT_EQ(unknown.value()[0].hop, 0);
  EXPECT_EQ(unknown.value()[0].path,
            (std::vector<GraphNodeKey>{GraphNodeKey::Int64(999)}));

  // Out-of-bounds `max_hops` -> 22023.
  EXPECT_EQ(GraphBfs(view, GraphNodeKeyView::Int64(1), -1, GraphDirection::OUT,
                     std::nullopt, ctx)
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(GraphBfs(view, GraphNodeKeyView::Int64(1), 33, GraphDirection::OUT,
                     std::nullopt, ctx)
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Clean-segment integer `GraphVid` sort vs. non-clean RYOW external-key sort
  // must produce bit-identical `(hop, node_id, parent_id)` order on TEXT keys
  // even when RYOW inserts a lexicographically smaller key (`"aardvark"`) with
  // a higher overlay `GraphVid`.
  {
    GraphSchemaConfig txt_schema;
    txt_schema.key_kind = GraphNodeKeyKind::TEXT;
    txt_schema.directed = true;
    txt_schema.has_weights = false;
    txt_schema.has_labels = false;

    GraphSegmentBuilder clean_b(txt_schema);
    ASSERT_TRUE(
        clean_b
            .AddEdge({"t1", GraphNodeKey::Text("root"),
                      GraphNodeKey::Text("zebra"), 1.0, std::nullopt, 1})
            .ok());
    ASSERT_TRUE(
        clean_b
            .AddEdge({"t2", GraphNodeKey::Text("root"),
                      GraphNodeKey::Text("middle"), 1.0, std::nullopt, 1})
            .ok());
    ASSERT_TRUE(
        clean_b
            .AddEdge({"t3", GraphNodeKey::Text("root"),
                      GraphNodeKey::Text("aardvark"), 1.0, std::nullopt, 1})
            .ok());
    ASSERT_TRUE(clean_b
                    .AddEdge({"t4", GraphNodeKey::Text("zebra"),
                              GraphNodeKey::Text("sink"), 1.0, std::nullopt, 1})
                    .ok());
    ASSERT_TRUE(clean_b
                    .AddEdge({"t5", GraphNodeKey::Text("aardvark"),
                              GraphNodeKey::Text("sink"), 1.0, std::nullopt, 1})
                    .ok());
    auto clean_seg =
        std::make_shared<const GraphSegment>(clean_b.Build().value());
    GraphReadView clean_v(clean_seg, nullptr, nullptr, nullptr, 10);
    ASSERT_TRUE(clean_v.IsCleanDenseSegment());

    // Build equivalent dirty view where `"aardvark"` edges live in RYOW overlay
    // (getting higher `GraphVid` than `"zebra"` and `"middle"`).
    GraphSegmentBuilder base_b(txt_schema);
    ASSERT_TRUE(
        base_b
            .AddEdge({"t1", GraphNodeKey::Text("root"),
                      GraphNodeKey::Text("zebra"), 1.0, std::nullopt, 1})
            .ok());
    ASSERT_TRUE(
        base_b
            .AddEdge({"t2", GraphNodeKey::Text("root"),
                      GraphNodeKey::Text("middle"), 1.0, std::nullopt, 1})
            .ok());
    ASSERT_TRUE(base_b
                    .AddEdge({"t4", GraphNodeKey::Text("zebra"),
                              GraphNodeKey::Text("sink"), 1.0, std::nullopt, 1})
                    .ok());
    auto base_seg =
        std::make_shared<const GraphSegment>(base_b.Build().value());
    auto ryow =
        std::make_shared<GraphRyowOverlay>(txt_schema, base_seg.get(), nullptr);
    ASSERT_TRUE(ryow->AddUncommittedEdge("t3", GraphNodeKeyView::Text("root"),
                                         GraphNodeKeyView::Text("aardvark"),
                                         1.0, std::nullopt)
                    .ok());
    ASSERT_TRUE(ryow->AddUncommittedEdge(
                        "t5", GraphNodeKeyView::Text("aardvark"),
                        GraphNodeKeyView::Text("sink"), 1.0, std::nullopt)
                    .ok());
    GraphReadView dirty_v(base_seg, nullptr, nullptr, ryow, 10);
    ASSERT_FALSE(dirty_v.IsCleanDenseSegment());

    auto r_clean = GraphBfs(clean_v, GraphNodeKeyView::Text("root"), 2,
                            GraphDirection::OUT, std::nullopt, ctx);
    auto r_dirty = GraphBfs(dirty_v, GraphNodeKeyView::Text("root"), 2,
                            GraphDirection::OUT, std::nullopt, ctx);
    ASSERT_TRUE(r_clean.ok() && r_dirty.ok());
    ASSERT_EQ(r_clean.value().size(), r_dirty.value().size());
    ASSERT_EQ(r_clean.value().size(), 5u);
    for (size_t i = 0; i < r_clean.value().size(); ++i) {
      EXPECT_EQ(r_clean.value()[i].node_id, r_dirty.value()[i].node_id);
      EXPECT_EQ(r_clean.value()[i].hop, r_dirty.value()[i].hop);
      EXPECT_EQ(r_clean.value()[i].parent_id, r_dirty.value()[i].parent_id);
      EXPECT_EQ(r_clean.value()[i].path, r_dirty.value()[i].path);
    }
    // `"sink"` must pick lexicographically smallest parent `"aardvark"`.
    EXPECT_EQ(r_clean.value()[4].node_id, GraphNodeKey::Text("sink"));
    EXPECT_EQ(r_clean.value()[4].parent_id, GraphNodeKey::Text("aardvark"));
  }
}

TEST(GraphAlgorithmsTest, ShortestPathBidirectionalAndReachable) {
  // Chain 1 -> 2 -> 3 -> 4 -> 5 with parallel edges on (2->3):
  //   weight 4.0 "Z", weight 1.0 "B", weight 1.0 "A" -> must pick (1.0, "A").
  auto seg = BuildInt64Segment(
      true, true, true,
      {
          {"e1", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 1.0, "E1", 1},
          {"e2a", GraphNodeKey::Int64(2), GraphNodeKey::Int64(3), 4.0, "Z", 1},
          {"e2b", GraphNodeKey::Int64(2), GraphNodeKey::Int64(3), 1.0, "B", 1},
          {"e2c", GraphNodeKey::Int64(2), GraphNodeKey::Int64(3), 1.0, "A", 1},
          {"e3", GraphNodeKey::Int64(3), GraphNodeKey::Int64(4), 2.0, "E3", 1},
          {"e4", GraphNodeKey::Int64(4), GraphNodeKey::Int64(5), 3.0, "E4", 1},
      });
  GraphReadView view(seg, nullptr, nullptr, nullptr, 10);
  GraphExecContext ctx;

  auto sp = GraphShortestPath(view, GraphNodeKeyView::Int64(1),
                              GraphNodeKeyView::Int64(5), 10,
                              GraphDirection::OUT, std::nullopt, ctx);
  ASSERT_TRUE(sp.ok()) << sp.status().message();
  ASSERT_EQ(sp.value().size(), 5u);
  EXPECT_EQ(sp.value()[0].step, 0);
  EXPECT_EQ(sp.value()[0].node_id, GraphNodeKey::Int64(1));
  EXPECT_EQ(sp.value()[0].label, std::nullopt);
  EXPECT_DOUBLE_EQ(sp.value()[0].weight, 0.0);

  EXPECT_EQ(sp.value()[2].step, 2);
  EXPECT_EQ(sp.value()[2].node_id, GraphNodeKey::Int64(3));
  EXPECT_DOUBLE_EQ(sp.value()[2].weight, 1.0);
  EXPECT_EQ(sp.value()[2].label, std::optional<std::string>("A"));

  EXPECT_EQ(sp.value()[4].step, 4);
  EXPECT_EQ(sp.value()[4].node_id, GraphNodeKey::Int64(5));

  // Reverse direction `IN` finds path 5 -> 4 -> 3 -> 2 -> 1.
  auto sp_in = GraphShortestPath(view, GraphNodeKeyView::Int64(5),
                                 GraphNodeKeyView::Int64(1), 10,
                                 GraphDirection::IN, std::nullopt, ctx);
  ASSERT_TRUE(sp_in.ok());
  ASSERT_EQ(sp_in.value().size(), 5u);
  EXPECT_EQ(sp_in.value()[0].node_id, GraphNodeKey::Int64(5));
  EXPECT_EQ(sp_in.value()[4].node_id, GraphNodeKey::Int64(1));

  // Hop cutoff 3 cannot reach 4-hop target.
  auto sp_short = GraphShortestPath(view, GraphNodeKeyView::Int64(1),
                                    GraphNodeKeyView::Int64(5), 3,
                                    GraphDirection::OUT, std::nullopt, ctx);
  ASSERT_TRUE(sp_short.ok());
  EXPECT_TRUE(sp_short.value().empty());

  EXPECT_TRUE(GraphReachable(view, GraphNodeKeyView::Int64(1),
                             GraphNodeKeyView::Int64(5), 4, GraphDirection::OUT,
                             std::nullopt, ctx)
                  .value());
  EXPECT_FALSE(GraphReachable(view, GraphNodeKeyView::Int64(1),
                              GraphNodeKeyView::Int64(5), 3,
                              GraphDirection::OUT, std::nullopt, ctx)
                   .value());

  // `src == dst` (even for unknown node): 1 step `(0, src, NULL, 0.0)` and
  // `GraphReachable == true`.
  auto self_sp = GraphShortestPath(view, GraphNodeKeyView::Int64(777),
                                   GraphNodeKeyView::Int64(777), 0,
                                   GraphDirection::OUT, std::nullopt, ctx);
  ASSERT_TRUE(self_sp.ok());
  ASSERT_EQ(self_sp.value().size(), 1u);
  EXPECT_EQ(self_sp.value()[0].node_id, GraphNodeKey::Int64(777));
  EXPECT_TRUE(GraphReachable(view, GraphNodeKeyView::Int64(777),
                             GraphNodeKeyView::Int64(777), 0,
                             GraphDirection::OUT, std::nullopt, ctx)
                  .value());
}

TEST(GraphAlgorithmsTest, DijkstraWeightsCutoffAndNegativeRejection) {
  auto seg = BuildInt64Segment(true, true, true,
                               {
                                   {"e1", GraphNodeKey::Int64(1),
                                    GraphNodeKey::Int64(2), 1.0, "FAST", 1},
                                   {"e2", GraphNodeKey::Int64(2),
                                    GraphNodeKey::Int64(4), 2.0, "FAST", 1},
                                   {"e3", GraphNodeKey::Int64(1),
                                    GraphNodeKey::Int64(3), 1.5, "SLOW", 1},
                                   {"e4", GraphNodeKey::Int64(3),
                                    GraphNodeKey::Int64(4), 3.5, "SLOW", 1},
                                   {"e5", GraphNodeKey::Int64(4),
                                    GraphNodeKey::Int64(5), -0.5, "NEG", 1},
                               });
  GraphReadView view(seg, nullptr, nullptr, nullptr, 10);
  GraphExecContext ctx;

  // 1 -> 2 -> 4 (cum_weight = 3.0) beats 1 -> 3 -> 4 (cum_weight = 5.0).
  auto res = GraphDijkstra(view, GraphNodeKeyView::Int64(1),
                           GraphNodeKeyView::Int64(4), std::nullopt,
                           GraphDirection::OUT, std::nullopt, ctx);
  ASSERT_TRUE(res.ok()) << res.status().message();
  ASSERT_EQ(res.value().size(), 3u);
  EXPECT_EQ(res.value()[0].node_id, GraphNodeKey::Int64(1));
  EXPECT_DOUBLE_EQ(res.value()[0].cum_weight, 0.0);
  EXPECT_EQ(res.value()[1].node_id, GraphNodeKey::Int64(2));
  EXPECT_DOUBLE_EQ(res.value()[1].edge_weight, 1.0);
  EXPECT_DOUBLE_EQ(res.value()[1].cum_weight, 1.0);
  EXPECT_EQ(res.value()[2].node_id, GraphNodeKey::Int64(4));
  EXPECT_DOUBLE_EQ(res.value()[2].edge_weight, 2.0);
  EXPECT_DOUBLE_EQ(res.value()[2].cum_weight, 3.0);

  // `max_weight = 2.5` prunes 4 (cum_weight 3.0).
  auto cut = GraphDijkstra(view, GraphNodeKeyView::Int64(1),
                           GraphNodeKeyView::Int64(4), 2.5, GraphDirection::OUT,
                           std::nullopt, ctx);
  ASSERT_TRUE(cut.ok());
  EXPECT_TRUE(cut.value().empty());

  // Negative `max_weight` -> 22023.
  auto bad_mw = GraphDijkstra(view, GraphNodeKeyView::Int64(1),
                              GraphNodeKeyView::Int64(4), -1.0,
                              GraphDirection::OUT, std::nullopt, ctx);
  ASSERT_FALSE(bad_mw.ok());
  EXPECT_EQ(bad_mw.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // Traversing into negative edge (4 -> 5, weight = -0.5) -> 22023.
  auto neg = GraphDijkstra(view, GraphNodeKeyView::Int64(1),
                           GraphNodeKeyView::Int64(5), std::nullopt,
                           GraphDirection::OUT, std::nullopt, ctx);
  ASSERT_FALSE(neg.ok());
  EXPECT_EQ(neg.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

  // Randomized differential verification of Bidirectional Dijkstra against an
  // independent unidirectional reference implementation across directed
  // (`OUT`/`IN`/`BOTH`) and undirected graphs with parallel edges, zero-weight
  // edges, self-loops, `max_weight` cutoffs, and RYOW overlays.
  auto ref_dijkstra_dist = [](const GraphReadView& v, int64_t src, int64_t dst,
                              std::optional<double> mw,
                              GraphDirection d) -> std::optional<double> {
    if (src == dst) {
      return 0.0;
    }
    const auto sv = v.LookupNode(GraphNodeKeyView::Int64(src));
    const auto dv = v.LookupNode(GraphNodeKeyView::Int64(dst));
    if (!sv.has_value() || !dv.has_value()) {
      return std::nullopt;
    }
    const GraphLabelFilter no_filter;
    std::vector<double> dist(v.MaxVidExclusive(),
                             std::numeric_limits<double>::infinity());
    using Item = std::pair<double, GraphVid>;
    std::priority_queue<Item, std::vector<Item>, std::greater<>> pq;
    dist[*sv] = 0.0;
    pq.emplace(0.0, *sv);
    while (!pq.empty()) {
      const auto [du, u] = pq.top();
      pq.pop();
      if (du > dist[u]) {
        continue;
      }
      if (u == *dv) {
        return du;
      }
      v.ForEachNeighbor(u, d, no_filter, [&](const GraphNeighborEdge& e) {
        const double cand = du + e.weight;
        if (mw.has_value() && cand > *mw) {
          return true;
        }
        if (cand < dist[e.neighbor]) {
          dist[e.neighbor] = cand;
          pq.emplace(cand, e.neighbor);
        }
        return true;
      });
    }
    return std::nullopt;
  };

  std::mt19937_64 rng(0xD14B57AA12345678ULL);
  constexpr int64_t kNodes = 40;
  std::uniform_int_distribution<int64_t> node_d(1, kNodes);
  std::uniform_int_distribution<int> w_kind(0, 9);
  std::uniform_real_distribution<double> w_real(0.1, 5.0);

  for (bool directed : {true, false}) {
    std::vector<GraphEdgeInput> base_edges;
    int pk = 1;
    // Generate 160 edges including parallel edges, zero-weight edges, and
    // self-loops.
    for (int i = 0; i < 160; ++i) {
      const int64_t u = node_d(rng);
      const int64_t v = (i % 15 == 0) ? u : node_d(rng);
      const double w =
          (w_kind(rng) == 0) ? 0.0 : (std::round(w_real(rng) * 10.0) / 10.0);
      base_edges.push_back(GraphEdgeInput{
          .logical_pk = "d" + std::to_string(pk++),
          .src = GraphNodeKey::Int64(u),
          .dst = GraphNodeKey::Int64(v),
          .weight = w,
          .label = std::nullopt,
          .create_ts = 1,
      });
    }
    auto rseg = BuildInt64Segment(directed, true, false, std::move(base_edges));

    // Also layer 10 RYOW edges to verify dirty bidirectional search parity.
    auto ryow =
        std::make_shared<GraphRyowOverlay>(rseg->schema(), rseg.get(), nullptr);
    for (int i = 0; i < 10; ++i) {
      ASSERT_TRUE(ryow->AddUncommittedEdge("ry" + std::to_string(i),
                                           GraphNodeKeyView::Int64(node_d(rng)),
                                           GraphNodeKeyView::Int64(node_d(rng)),
                                           (i == 0) ? 0.0 : 0.7, std::nullopt)
                      .ok());
    }

    GraphReadView clean_rv(rseg, nullptr, nullptr, nullptr, 10);
    GraphReadView dirty_rv(rseg, nullptr, nullptr, ryow, 10);

    for (const GraphReadView* rv : {&clean_rv, &dirty_rv}) {
      for (GraphDirection d :
           {GraphDirection::OUT, GraphDirection::IN, GraphDirection::BOTH}) {
        for (int trial = 0; trial < 20; ++trial) {
          const int64_t s = node_d(rng);
          const int64_t t = node_d(rng);
          const std::optional<double> mw =
              (trial % 3 == 0) ? std::optional<double>{3.5} : std::nullopt;

          auto got = GraphDijkstra(*rv, GraphNodeKeyView::Int64(s),
                                   GraphNodeKeyView::Int64(t), mw, d,
                                   std::nullopt, ctx);
          ASSERT_TRUE(got.ok()) << got.status().message();
          const auto ref = ref_dijkstra_dist(*rv, s, t, mw, d);

          ASSERT_EQ(!got.value().empty(), ref.has_value())
              << "directed=" << directed << " s=" << s << " t=" << t;
          if (ref.has_value()) {
            const auto& path = got.value();
            EXPECT_EQ(path.front().node_id, GraphNodeKey::Int64(s));
            EXPECT_EQ(path.back().node_id, GraphNodeKey::Int64(t));
            EXPECT_NEAR(path.back().cum_weight, *ref, 1e-9);
            double running = 0.0;
            for (size_t i = 0; i < path.size(); ++i) {
              EXPECT_EQ(path[i].step, static_cast<int32_t>(i));
              running += path[i].edge_weight;
              EXPECT_NEAR(path[i].cum_weight, running, 1e-9);
            }
          }
        }
      }
    }
  }
}

TEST(GraphAlgorithmsTest,
     PageRankUnweightedWeightedDanglingAndOrphanExclusion) {
  // 1 -> 2 (w=9.0), 1 -> 3 (w=1.0), 2 -> 1 (w=1.0), 3 is a dangling sink.
  // Also edge (4 -> 5) deleted at ts=5 so nodes 4 & 5 are dead orphans at ts=10.
  auto seg = BuildInt64Segment(
      true, true, false,
      {
          {"e1", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 9.0,
           std::nullopt, 1, std::numeric_limits<uint64_t>::max()},
          {"e2", GraphNodeKey::Int64(1), GraphNodeKey::Int64(3), 1.0,
           std::nullopt, 1, std::numeric_limits<uint64_t>::max()},
          {"e3", GraphNodeKey::Int64(2), GraphNodeKey::Int64(1), 1.0,
           std::nullopt, 1, std::numeric_limits<uint64_t>::max()},
          {"dead", GraphNodeKey::Int64(4), GraphNodeKey::Int64(5), 1.0,
           std::nullopt, 1, 5},
      });
  GraphReadView view(seg, nullptr, nullptr, nullptr, /*read_ts=*/10);
  GraphExecContext ctx;

  // Unweighted PageRank: nodes 4 & 5 excluded; scores sum to 1.0; 2 & 3 receive
  // equal share from node 1 so rank(2) == rank(3).
  auto pr_unw = GraphPageRank(view, 0.85, 100, 1e-9, /*weighted=*/false, ctx);
  ASSERT_TRUE(pr_unw.ok()) << pr_unw.status().message();
  ASSERT_EQ(pr_unw.value().size(), 3u);
  EXPECT_EQ(pr_unw.value()[0].node_id, GraphNodeKey::Int64(1));
  EXPECT_EQ(pr_unw.value()[1].node_id, GraphNodeKey::Int64(2));
  EXPECT_EQ(pr_unw.value()[2].node_id, GraphNodeKey::Int64(3));
  const double sum_unw = pr_unw.value()[0].score + pr_unw.value()[1].score +
                         pr_unw.value()[2].score;
  EXPECT_NEAR(sum_unw, 1.0, 1e-6);
  EXPECT_NEAR(pr_unw.value()[1].score, pr_unw.value()[2].score, 1e-6);

  // Weighted PageRank: node 1 sends 90% to node 2 and 10% to node 3 ->
  // rank(2) >> rank(3), still summing to 1.0.
  auto pr_w = GraphPageRank(view, 0.85, 100, 1e-9, /*weighted=*/true, ctx);
  ASSERT_TRUE(pr_w.ok()) << pr_w.status().message();
  ASSERT_EQ(pr_w.value().size(), 3u);
  const double sum_w =
      pr_w.value()[0].score + pr_w.value()[1].score + pr_w.value()[2].score;
  EXPECT_NEAR(sum_w, 1.0, 1e-6);
  EXPECT_GT(pr_w.value()[1].score, pr_w.value()[2].score * 2.0);

  // Weighted PageRank rejects `w <= 0.0` with 22023.
  auto zero_seg =
      BuildInt64Segment(true, true, false,
                        {{"z", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2),
                          0.0, std::nullopt, 1}});
  GraphReadView zero_view(zero_seg, nullptr, nullptr, nullptr, 10);
  EXPECT_EQ(GraphPageRank(zero_view, 0.85, 20, 1e-6, /*weighted=*/true, ctx)
                .status()
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Invalid damping / max_iters / tolerance -> 22023.
  EXPECT_EQ(GraphPageRank(view, 1.0, 20, 1e-6, false, ctx).status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(GraphPageRank(view, 0.85, 0, 1e-6, false, ctx).status().sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(
      GraphPageRank(view, 0.85, 20, -1e-6, false, ctx).status().sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);

  // Clean-segment zero-copy PageRank vs. non-clean RYOW PageRank differential
  // parity across directed/undirected, weighted/unweighted, `!has_weights`,
  // parallel edges, self-loops, and dangling sinks.
  for (bool directed : {true, false}) {
    for (bool has_weights : {true, false}) {
      auto clean_seg =
          BuildInt64Segment(directed, has_weights, false,
                            {
                                {"p1", GraphNodeKey::Int64(1),
                                 GraphNodeKey::Int64(2), 3.0, std::nullopt, 1},
                                {"p2", GraphNodeKey::Int64(1),
                                 GraphNodeKey::Int64(3), 1.5, std::nullopt, 1},
                                {"p3", GraphNodeKey::Int64(1),
                                 GraphNodeKey::Int64(3), 2.5, std::nullopt, 1},
                                {"p4", GraphNodeKey::Int64(2),
                                 GraphNodeKey::Int64(2), 0.5, std::nullopt, 1},
                                {"p5", GraphNodeKey::Int64(2),
                                 GraphNodeKey::Int64(4), 2.0, std::nullopt, 1},
                                {"p6", GraphNodeKey::Int64(3),
                                 GraphNodeKey::Int64(1), 4.0, std::nullopt, 1},
                            });
      GraphReadView clean_v(clean_seg, nullptr, nullptr, nullptr, 10);
      ASSERT_TRUE(clean_v.IsCleanDenseSegment());

      // Same logical graph split across base + RYOW overlay so `!clean`.
      auto partial_seg =
          BuildInt64Segment(directed, has_weights, false,
                            {
                                {"p1", GraphNodeKey::Int64(1),
                                 GraphNodeKey::Int64(2), 3.0, std::nullopt, 1},
                                {"p2", GraphNodeKey::Int64(1),
                                 GraphNodeKey::Int64(3), 1.5, std::nullopt, 1},
                                {"p4", GraphNodeKey::Int64(2),
                                 GraphNodeKey::Int64(2), 0.5, std::nullopt, 1},
                                {"p6", GraphNodeKey::Int64(3),
                                 GraphNodeKey::Int64(1), 4.0, std::nullopt, 1},
                            });
      auto ryow = std::make_shared<GraphRyowOverlay>(
          partial_seg->schema(), partial_seg.get(), nullptr);
      ASSERT_TRUE(ryow->AddUncommittedEdge("p3", GraphNodeKeyView::Int64(1),
                                           GraphNodeKeyView::Int64(3),
                                           has_weights ? 2.5 : 1.0,
                                           std::nullopt)
                      .ok());
      ASSERT_TRUE(ryow->AddUncommittedEdge("p5", GraphNodeKeyView::Int64(2),
                                           GraphNodeKeyView::Int64(4),
                                           has_weights ? 2.0 : 1.0,
                                           std::nullopt)
                      .ok());
      GraphReadView dirty_v(partial_seg, nullptr, nullptr, ryow, 10);
      ASSERT_FALSE(dirty_v.IsCleanDenseSegment());

      for (bool weighted : {false, true}) {
        auto r_clean = GraphPageRank(clean_v, 0.85, 50, 1e-10, weighted, ctx);
        auto r_dirty = GraphPageRank(dirty_v, 0.85, 50, 1e-10, weighted, ctx);
        ASSERT_TRUE(r_clean.ok()) << r_clean.status().message();
        ASSERT_TRUE(r_dirty.ok()) << r_dirty.status().message();
        ASSERT_EQ(r_clean.value().size(), r_dirty.value().size());
        for (size_t i = 0; i < r_clean.value().size(); ++i) {
          EXPECT_EQ(r_clean.value()[i].node_id, r_dirty.value()[i].node_id);
          EXPECT_NEAR(r_clean.value()[i].score, r_dirty.value()[i].score, 1e-11)
              << "directed=" << directed << " has_weights=" << has_weights
              << " weighted=" << weighted << " idx=" << i;
        }
      }
    }
  }

  // Multi-core CSC pull `GraphPageRank` parity against serial clean and dirty
  // RYOW across directed/undirected, weighted/unweighted, `!has_weights`,
  // power-law hubs, positive subnormal weights (`1e-315`), tight-budget OOM,
  // and cancellation.
  {
    CooperativeSchedulerConfig scfg;
    scfg.compute_cores = 4;
    scfg.olap_max_cores = 4;
    scfg.interactive_max_cores = 4;
    scfg.lazy_start = false;
    CooperativeScheduler sched(scfg);

    // 400-node power-law skewed graph (hub vertex 0 has 300 edges + local
    // cycles + dangling sinks) stressing edge-balanced range partitioning.
    std::mt19937_64 rng(0x5041525052ULL);
    std::uniform_int_distribution<int64_t> vdist(0, 399);
    std::uniform_real_distribution<double> wdist(0.25, 8.0);
    std::vector<GraphEdgeInput> skewed;
    skewed.reserve(1600);
    int64_t pk = 1;
    for (int64_t i = 1; i <= 300; ++i) {
      skewed.push_back(GraphEdgeInput{
          .logical_pk = "h" + std::to_string(pk++),
          .src = GraphNodeKey::Int64(0),
          .dst = GraphNodeKey::Int64(i),
          .weight = wdist(rng),
          .create_ts = 1,
      });
    }
    for (int64_t i = 0; i < 380; ++i) {
      for (int k = 0; k < 3; ++k) {
        skewed.push_back(GraphEdgeInput{
            .logical_pk = "e" + std::to_string(pk++),
            .src = GraphNodeKey::Int64(i),
            .dst = GraphNodeKey::Int64(vdist(rng)),
            .weight = wdist(rng),
            .create_ts = 1,
        });
      }
    }

    for (bool directed : {true, false}) {
      for (bool has_weights : {true, false}) {
        auto seg = BuildInt64Segment(directed, has_weights, false, skewed);
        GraphReadView v(seg, nullptr, nullptr, nullptr, 10);
        ASSERT_TRUE(v.IsCleanDenseSegment());

        for (bool weighted : {false, true}) {
          GraphTraversalCounters par_counters{};
          GraphExecContext par_ctx;
          par_ctx.scheduler = &sched;
          par_ctx.max_parallel_workers = 4;
          par_ctx.parallel_min_edges = 1;
          par_ctx.counters = &par_counters;

          auto r_ser = GraphPageRank(v, 0.85, 30, 1e-10, weighted, ctx);
          auto r_par = GraphPageRank(v, 0.85, 30, 1e-10, weighted, par_ctx);
          ASSERT_TRUE(r_ser.ok()) << r_ser.status().message();
          ASSERT_TRUE(r_par.ok()) << r_par.status().message();
          EXPECT_EQ(par_counters.parallel_workers, 4u);
          ASSERT_EQ(r_ser.value().size(), r_par.value().size());
          for (size_t i = 0; i < r_ser.value().size(); ++i) {
            EXPECT_EQ(r_ser.value()[i].node_id, r_par.value()[i].node_id);
            EXPECT_NEAR(r_ser.value()[i].score, r_par.value()[i].score, 1e-11)
                << "directed=" << directed << " has_weights=" << has_weights
                << " weighted=" << weighted << " i=" << i;
          }
        }
      }
    }

    // Positive subnormal edge weights (`1e-315`) must produce finite
    // normalized PageRank probabilities (never `+inf` / `NaN`) in serial
    // clean, parallel clean, and dirty RYOW paths.
    {
      auto sub_seg = BuildInt64Segment(
          true, true, false,
          {
              {"s1", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 1e-315,
               std::nullopt, 1},
              {"s2", GraphNodeKey::Int64(2), GraphNodeKey::Int64(3), 2e-315,
               std::nullopt, 1},
              {"s3", GraphNodeKey::Int64(3), GraphNodeKey::Int64(1), 1e-315,
               std::nullopt, 1},
          });
      GraphReadView sub_clean(sub_seg, nullptr, nullptr, nullptr, 10);

      GraphExecContext sub_par_ctx;
      sub_par_ctx.scheduler = &sched;
      sub_par_ctx.max_parallel_workers = 4;
      sub_par_ctx.parallel_min_edges = 1;

      auto r_sub_ser = GraphPageRank(sub_clean, 0.85, 20, 1e-10, true, ctx);
      auto r_sub_par =
          GraphPageRank(sub_clean, 0.85, 20, 1e-10, true, sub_par_ctx);
      ASSERT_TRUE(r_sub_ser.ok()) << r_sub_ser.status().message();
      ASSERT_TRUE(r_sub_par.ok()) << r_sub_par.status().message();
      double sum_ser = 0.0;
      double sum_par = 0.0;
      for (size_t i = 0; i < r_sub_ser.value().size(); ++i) {
        EXPECT_TRUE(std::isfinite(r_sub_ser.value()[i].score));
        EXPECT_TRUE(std::isfinite(r_sub_par.value()[i].score));
        EXPECT_NEAR(r_sub_ser.value()[i].score, r_sub_par.value()[i].score,
                    1e-11);
        sum_ser += r_sub_ser.value()[i].score;
        sum_par += r_sub_par.value()[i].score;
      }
      EXPECT_NEAR(sum_ser, 1.0, 1e-9);
      EXPECT_NEAR(sum_par, 1.0, 1e-9);

      // Dirty RYOW path with subnormal `1e-315` edge weights must match cleanly.
      auto ryow_sub = std::make_shared<GraphRyowOverlay>(
          sub_seg->schema(), sub_seg.get(), nullptr);
      ASSERT_TRUE(ryow_sub
                      ->AddUncommittedEdge(
                          "s4_ryow", GraphNodeKeyView::Int64(1),
                          GraphNodeKeyView::Int64(3), 1e-315, std::nullopt)
                      .ok());
      GraphReadView sub_dirty(sub_seg, nullptr, nullptr, ryow_sub, 10);
      ASSERT_FALSE(sub_dirty.IsCleanDenseSegment());
      auto r_sub_dirty = GraphPageRank(sub_dirty, 0.85, 20, 1e-10, true, ctx);
      ASSERT_TRUE(r_sub_dirty.ok()) << r_sub_dirty.status().message();
      double sum_dirty = 0.0;
      for (const auto& row : r_sub_dirty.value()) {
        EXPECT_TRUE(std::isfinite(row.score));
        sum_dirty += row.score;
      }
      EXPECT_NEAR(sum_dirty, 1.0, 1e-9);
    }

    // Multiple finite large weights (`1e308 + 1e308`) whose sum overflows
    // `double` to `+inf` must preserve exact finite rank mass conservation
    // across clean serial, clean parallel, and dirty RYOW paths.
    {
      auto big_seg = BuildInt64Segment(
          true, true, false,
          {
              {"b1", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 1e308,
               std::nullopt, 1},
              {"b2", GraphNodeKey::Int64(1), GraphNodeKey::Int64(3), 1e308,
               std::nullopt, 1},
              {"b3", GraphNodeKey::Int64(2), GraphNodeKey::Int64(1), 1e308,
               std::nullopt, 1},
              {"b4", GraphNodeKey::Int64(3), GraphNodeKey::Int64(1), 1e308,
               std::nullopt, 1},
          });
      GraphReadView big_clean(big_seg, nullptr, nullptr, nullptr, 10);
      GraphExecContext big_par_ctx;
      big_par_ctx.scheduler = &sched;
      big_par_ctx.max_parallel_workers = 4;
      big_par_ctx.parallel_min_edges = 1;

      auto r_big_ser = GraphPageRank(big_clean, 0.85, 30, 1e-10, true, ctx);
      auto r_big_par =
          GraphPageRank(big_clean, 0.85, 30, 1e-10, true, big_par_ctx);
      ASSERT_TRUE(r_big_ser.ok()) << r_big_ser.status().message();
      ASSERT_TRUE(r_big_par.ok()) << r_big_par.status().message();

      double sum_ser = 0.0;
      double sum_par = 0.0;
      for (size_t i = 0; i < r_big_ser.value().size(); ++i) {
        EXPECT_TRUE(std::isfinite(r_big_ser.value()[i].score));
        EXPECT_TRUE(std::isfinite(r_big_par.value()[i].score));
        EXPECT_NEAR(r_big_ser.value()[i].score, r_big_par.value()[i].score,
                    1e-11);
        sum_ser += r_big_ser.value()[i].score;
        sum_par += r_big_par.value()[i].score;
      }
      EXPECT_NEAR(sum_ser, 1.0, 1e-9);
      EXPECT_NEAR(sum_par, 1.0, 1e-9);
      // Nodes 2 and 3 receive symmetric 50%/50% weight out of node 1.
      EXPECT_NEAR(r_big_ser.value()[1].score, r_big_ser.value()[2].score,
                  1e-11);

      auto ryow_big = std::make_shared<GraphRyowOverlay>(
          big_seg->schema(), big_seg.get(), nullptr);
      ASSERT_TRUE(ryow_big
                      ->AddUncommittedEdge(
                          "b5_ryow", GraphNodeKeyView::Int64(2),
                          GraphNodeKeyView::Int64(3), 1e308, std::nullopt)
                      .ok());
      GraphReadView big_dirty(big_seg, nullptr, nullptr, ryow_big, 10);
      auto r_big_dirty = GraphPageRank(big_dirty, 0.85, 30, 1e-10, true, ctx);
      ASSERT_TRUE(r_big_dirty.ok()) << r_big_dirty.status().message();
      double sum_dirty = 0.0;
      for (const auto& row : r_big_dirty.value()) {
        EXPECT_TRUE(std::isfinite(row.score));
        sum_dirty += row.score;
      }
      EXPECT_NEAR(sum_dirty, 1.0, 1e-9);
    }

    // Parallel weighted PageRank must reject non-positive (`0.0`, `-1.0`) and
    // `+inf` edge weights with `22023 INVALID_PARAMETER_VALUE`.
    for (const double bad_w :
         {0.0, -1.0, std::numeric_limits<double>::infinity()}) {
      auto bad_edges = skewed;
      bad_edges.push_back(GraphEdgeInput{
          .logical_pk = "bad_par_w",
          .src = GraphNodeKey::Int64(1),
          .dst = GraphNodeKey::Int64(2),
          .weight = bad_w,
          .create_ts = 1,
      });
      auto bad_seg = BuildInt64Segment(true, true, false, bad_edges);
      GraphReadView bad_v(bad_seg, nullptr, nullptr, nullptr, 10);

      GraphExecContext bad_par_ctx;
      bad_par_ctx.scheduler = &sched;
      bad_par_ctx.max_parallel_workers = 4;
      bad_par_ctx.parallel_min_edges = 1;
      auto res = GraphPageRank(bad_v, 0.85, 20, 1e-6, true, bad_par_ctx);
      ASSERT_FALSE(res.ok()) << "bad_w=" << bad_w;
      EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
    }

    // Parallel tight-budget OOM (`53200`) and cancellation (`57014`) release
    // 100% of `RootMemoryPool` bytes.
    {
      auto seg = BuildInt64Segment(true, true, false, skewed);
      GraphReadView v(seg, nullptr, nullptr, nullptr, 10);

      RootMemoryPool root(4ULL * 1024 * 1024);
      OperatorMemoryPool tight_pool(&root, /*work_mem_bytes=*/1024u,
                                    /*is_spillable=*/false);
      GraphExecContext oom_ctx;
      oom_ctx.memory_pool = &tight_pool;
      oom_ctx.scheduler = &sched;
      oom_ctx.max_parallel_workers = 4;
      oom_ctx.parallel_min_edges = 1;

      auto oom_res = GraphPageRank(v, 0.85, 20, 1e-6, true, oom_ctx);
      ASSERT_FALSE(oom_res.ok());
      EXPECT_EQ(oom_res.status().sql_state(), SqlState::OUT_OF_MEMORY);
      EXPECT_EQ(root.QueryCurrentBytes(), 0u);

      std::atomic<bool> cancel{true};
      GraphExecContext cancel_ctx;
      cancel_ctx.cancel_flag = &cancel;
      cancel_ctx.scheduler = &sched;
      cancel_ctx.max_parallel_workers = 4;
      cancel_ctx.parallel_min_edges = 1;
      auto can_res = GraphPageRank(v, 0.85, 20, 1e-6, true, cancel_ctx);
      ASSERT_FALSE(can_res.ok());
      EXPECT_EQ(can_res.status().sql_state(), SqlState::QUERY_CANCELED);
    }

    sched.Stop();
  }
}

TEST(GraphAlgorithmsTest, WccCommonNeighborsAndJaccard) {
  // UUID graph with 2 components: {u1, u2, u3} and {u4, u5}, directed edges
  // treated undirected by WCC; canonical component_id = min UUID in component.
  const PgUuid u1 = MakeAlgoUuid(0x01, 0x01);
  const PgUuid u2 = MakeAlgoUuid(0x02, 0x01);
  const PgUuid u3 = MakeAlgoUuid(0x03, 0x01);
  const PgUuid u4 = MakeAlgoUuid(0x10, 0x01);
  const PgUuid u5 = MakeAlgoUuid(0x20, 0x01);

  GraphSchemaConfig uuid_schema{GraphNodeKeyKind::UUID, true, false, false};
  GraphSegmentBuilder ub(uuid_schema);
  ASSERT_TRUE(ub.AddEdge({"a", GraphNodeKey::Uuid(u3), GraphNodeKey::Uuid(u1),
                          1.0, std::nullopt, 1})
                  .ok());
  ASSERT_TRUE(ub.AddEdge({"b", GraphNodeKey::Uuid(u2), GraphNodeKey::Uuid(u3),
                          1.0, std::nullopt, 1})
                  .ok());
  ASSERT_TRUE(ub.AddEdge({"c", GraphNodeKey::Uuid(u5), GraphNodeKey::Uuid(u4),
                          1.0, std::nullopt, 1})
                  .ok());
  auto useg_res = ub.Build();
  ASSERT_TRUE(useg_res.ok());
  auto useg = std::make_shared<GraphSegment>(std::move(useg_res.value()));
  GraphReadView uview(useg, nullptr, nullptr, nullptr, 10);

  GraphExecContext ctx;
  auto wcc = GraphWcc(uview, ctx);
  ASSERT_TRUE(wcc.ok()) << wcc.status().message();
  ASSERT_EQ(wcc.value().size(), 5u);
  EXPECT_EQ(wcc.value()[0].node_id, GraphNodeKey::Uuid(u1));
  EXPECT_EQ(wcc.value()[0].component_id, GraphNodeKey::Uuid(u1));
  EXPECT_EQ(wcc.value()[1].component_id, GraphNodeKey::Uuid(u1));
  EXPECT_EQ(wcc.value()[2].component_id, GraphNodeKey::Uuid(u1));
  EXPECT_EQ(wcc.value()[3].node_id, GraphNodeKey::Uuid(u4));
  EXPECT_EQ(wcc.value()[3].component_id, GraphNodeKey::Uuid(u4));
  EXPECT_EQ(wcc.value()[4].component_id, GraphNodeKey::Uuid(u4));

  // Common neighbors & Jaccard with parallel edges (must deduplicate sets!).
  // Node 1 out: {10, 10, 20, 30} -> distinct {10, 20, 30}
  // Node 2 out: {20, 30, 30, 40} -> distinct {20, 30, 40}
  // Intersection = {20, 30} (size 2), Union = {10, 20, 30, 40} (size 4) -> 0.5.
  auto cseg =
      BuildInt64Segment(true, false, false,
                        {
                            {"p1", GraphNodeKey::Int64(1),
                             GraphNodeKey::Int64(10), 1.0, std::nullopt, 1},
                            {"p2", GraphNodeKey::Int64(1),
                             GraphNodeKey::Int64(10), 1.0, std::nullopt, 1},
                            {"p3", GraphNodeKey::Int64(1),
                             GraphNodeKey::Int64(20), 1.0, std::nullopt, 1},
                            {"p4", GraphNodeKey::Int64(1),
                             GraphNodeKey::Int64(30), 1.0, std::nullopt, 1},
                            {"p5", GraphNodeKey::Int64(2),
                             GraphNodeKey::Int64(20), 1.0, std::nullopt, 1},
                            {"p6", GraphNodeKey::Int64(2),
                             GraphNodeKey::Int64(30), 1.0, std::nullopt, 1},
                            {"p7", GraphNodeKey::Int64(2),
                             GraphNodeKey::Int64(30), 1.0, std::nullopt, 1},
                            {"p8", GraphNodeKey::Int64(2),
                             GraphNodeKey::Int64(40), 1.0, std::nullopt, 1},
                        });
  GraphReadView clean_view(cseg, nullptr, nullptr, nullptr, 10);
  EXPECT_TRUE(clean_view.IsCleanDenseSegment());

  auto cn_clean = GraphCommonNeighbors(clean_view, GraphNodeKeyView::Int64(1),
                                       GraphNodeKeyView::Int64(2),
                                       GraphDirection::OUT, std::nullopt, ctx);
  ASSERT_TRUE(cn_clean.ok());
  EXPECT_EQ(cn_clean.value(),
            (std::vector<GraphNodeKey>{GraphNodeKey::Int64(20),
                                       GraphNodeKey::Int64(30)}));

  auto jac_clean = GraphJaccard(clean_view, GraphNodeKeyView::Int64(1),
                                GraphNodeKeyView::Int64(2), GraphDirection::OUT,
                                std::nullopt, ctx);
  ASSERT_TRUE(jac_clean.ok());
  EXPECT_DOUBLE_EQ(jac_clean.value(), 0.5);

  // Also test general (non-clean) RYOW path: add uncommitted 1->40 so
  // intersection becomes {20, 30, 40} (3) and union {10, 20, 30, 40} (4) -> 0.75.
  auto ryow =
      std::make_shared<GraphRyowOverlay>(cseg->schema(), cseg.get(), nullptr);
  ASSERT_TRUE(ryow->AddUncommittedEdge("r1", GraphNodeKeyView::Int64(1),
                                       GraphNodeKeyView::Int64(40), 1.0,
                                       std::nullopt)
                  .ok());
  GraphReadView dirty_view(cseg, nullptr, nullptr, ryow, 10);
  EXPECT_FALSE(dirty_view.IsCleanDenseSegment());
  auto jac_dirty = GraphJaccard(dirty_view, GraphNodeKeyView::Int64(1),
                                GraphNodeKeyView::Int64(2), GraphDirection::OUT,
                                std::nullopt, ctx);
  ASSERT_TRUE(jac_dirty.ok());
  EXPECT_DOUBLE_EQ(jac_dirty.value(), 0.75);

  // Unknown node -> 0.0 Jaccard, empty common neighbors.
  EXPECT_DOUBLE_EQ(GraphJaccard(clean_view, GraphNodeKeyView::Int64(1),
                                GraphNodeKeyView::Int64(999),
                                GraphDirection::OUT, std::nullopt, ctx)
                       .value(),
                   0.0);

  // Clean min-root serial vs. 4-thread lock-free parallel vs. dirty RYOW
  // `GraphWcc` parity across directed/undirected, multi-component 5,000-node
  // randomized stress graph, UUID keys, tight-budget OOM, and cancellation.
  {
    CooperativeSchedulerConfig scfg;
    scfg.compute_cores = 4;
    scfg.olap_max_cores = 4;
    scfg.interactive_max_cores = 4;
    scfg.lazy_start = false;
    CooperativeScheduler sched(scfg);

    // 5,000 vertices partitioned into 25 disconnected clusters (200 vertices
    // each) with random cross-cluster internal edges, self-loops, and hubs.
    std::mt19937_64 rng(0x504152574343ULL);
    std::vector<GraphEdgeInput> stress_edges;
    stress_edges.reserve(20000);
    int64_t pk = 1;
    for (int64_t c = 0; c < 25; ++c) {
      const int64_t base = c * 200;
      std::uniform_int_distribution<int64_t> local_dist(base, base + 199);
      // Backbone chain guarantees each cluster is 1 connected component (with
      // canonical min key = `base`), plus random shortcuts & self-loops.
      for (int64_t v = base; v < base + 199; ++v) {
        stress_edges.push_back(GraphEdgeInput{
            .logical_pk = "ch" + std::to_string(pk++),
            .src = GraphNodeKey::Int64(v + 1),
            .dst = GraphNodeKey::Int64(v),
            .weight = 1.0,
            .create_ts = 1,
        });
      }
      for (int k = 0; k < 500; ++k) {
        stress_edges.push_back(GraphEdgeInput{
            .logical_pk = "rn" + std::to_string(pk++),
            .src = GraphNodeKey::Int64(local_dist(rng)),
            .dst = GraphNodeKey::Int64(local_dist(rng)),
            .weight = 1.0,
            .create_ts = 1,
        });
      }
    }

    for (bool directed : {true, false}) {
      auto sseg = BuildInt64Segment(directed, false, false, stress_edges);
      GraphReadView clean_v(sseg, nullptr, nullptr, nullptr, 10);
      ASSERT_TRUE(clean_v.IsCleanDenseSegment());

      // Same graph with an empty non-clean RYOW overlay to pin general path
      // parity against both clean serial and clean parallel paths.
      auto dummy_ryow = std::make_shared<GraphRyowOverlay>(sseg->schema(),
                                                           sseg.get(), nullptr);
      ASSERT_TRUE(dummy_ryow
                      ->AddUncommittedEdge(
                          "self_noop", GraphNodeKeyView::Int64(0),
                          GraphNodeKeyView::Int64(0), 1.0, std::nullopt)
                      .ok());
      GraphReadView dirty_v(sseg, nullptr, nullptr, dummy_ryow, 10);
      ASSERT_FALSE(dirty_v.IsCleanDenseSegment());

      GraphTraversalCounters par_counters{};
      GraphExecContext par_ctx;
      par_ctx.scheduler = &sched;
      par_ctx.max_parallel_workers = 4;
      par_ctx.parallel_min_edges = 1;
      par_ctx.counters = &par_counters;

      auto w_clean_ser = GraphWcc(clean_v, ctx);
      auto w_clean_par = GraphWcc(clean_v, par_ctx);
      auto w_dirty = GraphWcc(dirty_v, ctx);
      ASSERT_TRUE(w_clean_ser.ok()) << w_clean_ser.status().message();
      ASSERT_TRUE(w_clean_par.ok()) << w_clean_par.status().message();
      ASSERT_TRUE(w_dirty.ok()) << w_dirty.status().message();
      EXPECT_EQ(par_counters.parallel_workers, 4u);

      ASSERT_EQ(w_clean_ser.value().size(), 5000u);
      ASSERT_EQ(w_clean_par.value().size(), 5000u);
      ASSERT_EQ(w_dirty.value().size(), 5000u);
      for (size_t i = 0; i < 5000u; ++i) {
        const int64_t expected_comp = (static_cast<int64_t>(i) / 200) * 200;
        EXPECT_EQ(w_clean_ser.value()[i].node_id,
                  w_clean_par.value()[i].node_id);
        EXPECT_EQ(w_clean_ser.value()[i].component_id,
                  w_clean_par.value()[i].component_id);
        EXPECT_EQ(w_clean_par.value()[i].component_id,
                  w_dirty.value()[i].component_id);
        EXPECT_EQ(w_clean_par.value()[i].component_id.as_int64(),
                  expected_comp);
      }
    }

    // Parallel UUID graph parity (`uview` from above).
    {
      GraphExecContext par_ctx;
      par_ctx.scheduler = &sched;
      par_ctx.max_parallel_workers = 4;
      par_ctx.parallel_min_edges = 1;
      auto w_uuid_par = GraphWcc(uview, par_ctx);
      ASSERT_TRUE(w_uuid_par.ok()) << w_uuid_par.status().message();
      ASSERT_EQ(w_uuid_par.value().size(), wcc.value().size());
      for (size_t i = 0; i < wcc.value().size(); ++i) {
        EXPECT_EQ(w_uuid_par.value()[i].node_id, wcc.value()[i].node_id);
        EXPECT_EQ(w_uuid_par.value()[i].component_id,
                  wcc.value()[i].component_id);
      }
    }

    // Parallel tight-budget OOM (`53200`) and cancellation (`57014`).
    {
      auto sseg = BuildInt64Segment(true, false, false, stress_edges);
      GraphReadView v(sseg, nullptr, nullptr, nullptr, 10);

      RootMemoryPool root(4ULL * 1024 * 1024);
      OperatorMemoryPool tight_pool(&root, /*work_mem_bytes=*/1024u,
                                    /*is_spillable=*/false);
      GraphExecContext oom_ctx;
      oom_ctx.memory_pool = &tight_pool;
      oom_ctx.scheduler = &sched;
      oom_ctx.max_parallel_workers = 4;
      oom_ctx.parallel_min_edges = 1;

      auto oom_res = GraphWcc(v, oom_ctx);
      ASSERT_FALSE(oom_res.ok());
      EXPECT_EQ(oom_res.status().sql_state(), SqlState::OUT_OF_MEMORY);
      EXPECT_EQ(root.QueryCurrentBytes(), 0u);

      std::atomic<bool> cancel{true};
      GraphExecContext cancel_ctx;
      cancel_ctx.cancel_flag = &cancel;
      cancel_ctx.scheduler = &sched;
      cancel_ctx.max_parallel_workers = 4;
      cancel_ctx.parallel_min_edges = 1;
      auto can_res = GraphWcc(v, cancel_ctx);
      ASSERT_FALSE(can_res.ok());
      EXPECT_EQ(can_res.status().sql_state(), SqlState::QUERY_CANCELED);
    }

    sched.Stop();
  }
}

TEST(GraphAlgorithmsTest, MemoryCapMaxVisitedAndCancellationEnforcement) {
  // Build a 2,000-node chain 0 -> 1 -> ... -> 1999.
  std::vector<GraphEdgeInput> edges;
  edges.reserve(1999);
  for (int64_t i = 0; i < 1999; ++i) {
    edges.push_back(GraphEdgeInput{
        .logical_pk = "c" + std::to_string(i),
        .src = GraphNodeKey::Int64(i),
        .dst = GraphNodeKey::Int64(i + 1),
        .weight = 1.0,
        .create_ts = 1,
    });
  }
  auto seg = BuildInt64Segment(true, false, false, std::move(edges));
  GraphReadView view(seg, nullptr, nullptr, nullptr, 10);

  // (a) Tight OperatorMemoryPool `work_mem = 4 KiB` triggers 53200 OUT_OF_MEMORY
  //     and releases 100% of reserved bytes cleanly on error exit.
  {
    RootMemoryPool root(/*max_query_memory_bytes=*/4ULL * 1024 * 1024);
    OperatorMemoryPool op_pool(&root, /*work_mem_bytes=*/4096u,
                               /*is_spillable=*/false);
    GraphExecContext ctx;
    ctx.memory_pool = &op_pool;
    ctx.max_hops_limit = 2000;

    auto bfs_oom = GraphBfs(view, GraphNodeKeyView::Int64(0), 2000,
                            GraphDirection::OUT, std::nullopt, ctx);
    ASSERT_FALSE(bfs_oom.ok());
    EXPECT_EQ(bfs_oom.status().sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);

    auto pr_oom = GraphPageRank(view, 0.85, 20, 1e-6, false, ctx);
    ASSERT_FALSE(pr_oom.ok());
    EXPECT_EQ(pr_oom.status().sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);

    auto wcc_oom = GraphWcc(view, ctx);
    ASSERT_FALSE(wcc_oom.ok());
    EXPECT_EQ(wcc_oom.status().sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);

    auto sp_oom = GraphShortestPath(view, GraphNodeKeyView::Int64(0),
                                    GraphNodeKeyView::Int64(1999), 2000,
                                    GraphDirection::OUT, std::nullopt, ctx);
    ASSERT_FALSE(sp_oom.ok());
    EXPECT_EQ(sp_oom.status().sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);

    // Dijkstra output path reconstruction (`rev_path` + `out`) must also be
    // governed by `OperatorMemoryPool`: give enough budget for the search
    // states + heap (~150 KiB on 2,000 nodes) so search finishes, yet strictly
    // below states + heap + 2,000-step `out` vector!
    OperatorMemoryPool dijk_pool(&root, /*work_mem_bytes=*/180ULL * 1024,
                                 /*is_spillable=*/false);
    GraphExecContext dijk_ctx;
    dijk_ctx.memory_pool = &dijk_pool;
    auto dijk_oom = GraphDijkstra(view, GraphNodeKeyView::Int64(0),
                                  GraphNodeKeyView::Int64(1999), std::nullopt,
                                  GraphDirection::OUT, std::nullopt, dijk_ctx);
    ASSERT_FALSE(dijk_oom.ok());
    EXPECT_EQ(dijk_oom.status().sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);
  }

  // (b) `max_visited_nodes = 50` stops BFS with 53200 OUT_OF_MEMORY.
  {
    GraphExecContext ctx;
    ctx.max_hops_limit = 2000;
    ctx.max_visited_nodes = 50;
    auto res = GraphBfs(view, GraphNodeKeyView::Int64(0), 500,
                        GraphDirection::OUT, std::nullopt, ctx);
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::OUT_OF_MEMORY);
  }

  // (c) `cancel_flag = true` aborts with 57014 QUERY_CANCELED.
  {
    std::atomic<bool> cancel{true};
    GraphExecContext ctx;
    ctx.cancel_flag = &cancel;
    ctx.max_hops_limit = 2000;
    auto res = GraphBfs(view, GraphNodeKeyView::Int64(0), 500,
                        GraphDirection::OUT, std::nullopt, ctx);
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::QUERY_CANCELED);
  }

  // (d) Clean-segment two-pointer fast paths (`GraphCommonNeighbors`,
  //     `GraphJaccard`) and `GraphWcc` DSU resolution loops must poll
  //     `GraphOpGuard::Step()` so `QueryExecutionBudget` and cancellation
  //     checkpoints fire mid-loop on high-degree clean hubs.
  {
    std::vector<GraphEdgeInput> hub_edges;
    hub_edges.reserve(10000);
    int64_t pk = 1;
    for (int64_t v = 10; v < 5010; ++v) {
      hub_edges.push_back(GraphEdgeInput{
          .logical_pk = "h" + std::to_string(pk++),
          .src = GraphNodeKey::Int64(1),
          .dst = GraphNodeKey::Int64(v),
          .weight = 1.0,
          .create_ts = 1,
      });
      hub_edges.push_back(GraphEdgeInput{
          .logical_pk = "h" + std::to_string(pk++),
          .src = GraphNodeKey::Int64(2),
          .dst = GraphNodeKey::Int64(v + 2500),
          .weight = 1.0,
          .create_ts = 1,
      });
    }
    auto hub_seg = BuildInt64Segment(true, false, false, std::move(hub_edges));
    GraphReadView hub_view(hub_seg, nullptr, nullptr, nullptr, 10);
    ASSERT_TRUE(hub_view.IsCleanDenseSegment());

    QueryExecutionBudget cn_budget(nullptr, {}, nullptr);
    GraphExecContext cn_ctx;
    cn_ctx.budget = &cn_budget;
    auto cn_res = GraphCommonNeighbors(
        hub_view, GraphNodeKeyView::Int64(1), GraphNodeKeyView::Int64(2),
        GraphDirection::OUT, std::nullopt, cn_ctx);
    ASSERT_TRUE(cn_res.ok());
    EXPECT_EQ(cn_res.value().size(), 2500u);
    EXPECT_GE(cn_budget.scanned_rows(), 4096u);

    QueryExecutionBudget jac_budget(nullptr, {}, nullptr);
    GraphExecContext jac_ctx;
    jac_ctx.budget = &jac_budget;
    auto jac_res = GraphJaccard(hub_view, GraphNodeKeyView::Int64(1),
                                GraphNodeKeyView::Int64(2), GraphDirection::OUT,
                                std::nullopt, jac_ctx);
    ASSERT_TRUE(jac_res.ok());
    EXPECT_NEAR(jac_res.value(), 2500.0 / 7500.0, 1e-9);
    EXPECT_GE(jac_budget.scanned_rows(), 4096u);
  }

  // (e) Sub-threshold trailing reservations must be flushed before returning
  //     (covering `GraphBfs` `materialize_path=true`, `GraphReachable`,
  //     `GraphDijkstra` unreachable exit, `GraphPageRank` dirty-view path, and
  //     `GraphJaccard` dirty-view path).
  {
    // 4-node chain `0 -> 1 -> 2 -> 3` plus disconnected edge `100 -> 101`.
    auto tiny_seg =
        BuildInt64Segment(true, false, false,
                          {
                              {"e0", GraphNodeKey::Int64(0),
                               GraphNodeKey::Int64(1), 1.0, std::nullopt, 1},
                              {"e1", GraphNodeKey::Int64(1),
                               GraphNodeKey::Int64(2), 1.0, std::nullopt, 1},
                              {"e2", GraphNodeKey::Int64(2),
                               GraphNodeKey::Int64(3), 1.0, std::nullopt, 1},
                              {"e3", GraphNodeKey::Int64(100),
                               GraphNodeKey::Int64(101), 1.0, std::nullopt, 1},
                          });
    GraphReadView tiny_view(tiny_seg, nullptr, nullptr, nullptr, 10);

    // On 4 nodes, `materialize_path=false` reserves ~608 B while
    // `materialize_path=true` adds `10 * sizeof(GraphNodeKey)` (~320 B),
    // strictly below the 512 B minimum adaptive flush threshold.
    RootMemoryPool root(/*max_query_memory_bytes=*/4ULL * 1024 * 1024);
    OperatorMemoryPool bfs_pool(&root, /*work_mem_bytes=*/768u,
                                /*is_spillable=*/false);
    GraphExecContext bfs_ctx;
    bfs_ctx.memory_pool = &bfs_pool;
    bfs_ctx.materialize_path = false;

    auto ok_no_path = GraphBfs(tiny_view, GraphNodeKeyView::Int64(0), 5,
                               GraphDirection::OUT, std::nullopt, bfs_ctx);
    ASSERT_TRUE(ok_no_path.ok()) << ok_no_path.status().message();
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);

    bfs_ctx.materialize_path = true;
    auto oom_with_path = GraphBfs(tiny_view, GraphNodeKeyView::Int64(0), 5,
                                  GraphDirection::OUT, std::nullopt, bfs_ctx);
    ASSERT_FALSE(oom_with_path.ok());
    EXPECT_EQ(oom_with_path.status().sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);

    // Two disconnected 15-node chains (`0 -> ... -> 14` and `114 -> ... -> 100`):
    // - `GraphReachable` expands 15 forward + 1 backward = 16 states (~768 B):
    //   at `work_mem = 640 B` (`flush_threshold_ = 512 B`), the mid-loop flush
    //   at ~528 B succeeds and the trailing ~240 B (`< 512 B`) must flush and
    //   trigger OOM before returning `!found`.
    // - Bidirectional `GraphDijkstra` expands all 30 states (~2,040 B): at
    //   `work_mem = 1,800 B` (`flush_threshold_ = 512 B`), three mid-loop
    //   flushes (~1,632 B) succeed and the trailing ~408 B (`< 512 B`) must
    //   flush and trigger OOM before returning `!found`.
    std::vector<GraphEdgeInput> disc_edges;
    for (int64_t i = 0; i < 14; ++i) {
      disc_edges.push_back(GraphEdgeInput{
          .logical_pk = "df" + std::to_string(i),
          .src = GraphNodeKey::Int64(i),
          .dst = GraphNodeKey::Int64(i + 1),
          .weight = 1.0,
          .create_ts = 1,
      });
      disc_edges.push_back(GraphEdgeInput{
          .logical_pk = "db" + std::to_string(i),
          .src = GraphNodeKey::Int64(101 + i),
          .dst = GraphNodeKey::Int64(100 + i),
          .weight = 1.0,
          .create_ts = 1,
      });
    }
    auto disc_seg =
        BuildInt64Segment(true, false, false, std::move(disc_edges));
    GraphReadView disc_view(disc_seg, nullptr, nullptr, nullptr, 10);

    OperatorMemoryPool reach_pool(&root, /*work_mem_bytes=*/640u,
                                  /*is_spillable=*/false);
    GraphExecContext reach_ctx;
    reach_ctx.memory_pool = &reach_pool;
    reach_ctx.max_hops_limit = 50;

    auto reach_oom = GraphReachable(
        disc_view, GraphNodeKeyView::Int64(0), GraphNodeKeyView::Int64(100), 50,
        GraphDirection::OUT, std::nullopt, reach_ctx);
    ASSERT_FALSE(reach_oom.ok());
    EXPECT_EQ(reach_oom.status().sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);

    OperatorMemoryPool dijk_unreach_pool(&root, /*work_mem_bytes=*/1800u,
                                         /*is_spillable=*/false);
    GraphExecContext dijk_unreach_ctx;
    dijk_unreach_ctx.memory_pool = &dijk_unreach_pool;
    auto dijk_unreach_oom = GraphDijkstra(
        disc_view, GraphNodeKeyView::Int64(0), GraphNodeKeyView::Int64(100),
        std::nullopt, GraphDirection::OUT, std::nullopt, dijk_unreach_ctx);
    ASSERT_FALSE(dijk_unreach_oom.ok());
    EXPECT_EQ(dijk_unreach_oom.status().sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);

    // Non-clean RYOW view for `GraphJaccard` fallback path: 200 neighbors each
    // => 200 * 4 * 2 = 1,600 B. Three 512 B flushes commit 1,536 B, leaving the
    // final 64 B (`< 512 B`) pending. With `work_mem = 1,560 B`, OOM fires only
    // when the trailing flush runs before returning.
    std::vector<GraphEdgeInput> jac_edges;
    for (int64_t v = 10; v < 210; ++v) {
      jac_edges.push_back(GraphEdgeInput{
          .logical_pk = "ja" + std::to_string(v),
          .src = GraphNodeKey::Int64(1),
          .dst = GraphNodeKey::Int64(v),
          .weight = 1.0,
          .create_ts = 1,
      });
      jac_edges.push_back(GraphEdgeInput{
          .logical_pk = "jb" + std::to_string(v),
          .src = GraphNodeKey::Int64(2),
          .dst = GraphNodeKey::Int64(v),
          .weight = 1.0,
          .create_ts = 1,
      });
    }
    auto jac_seg = BuildInt64Segment(true, false, false, std::move(jac_edges));
    auto ryow = std::make_shared<GraphRyowOverlay>(jac_seg->schema(),
                                                   jac_seg.get(), nullptr);
    ASSERT_TRUE(ryow->AddUncommittedEdge(
                        "ryow_dummy", GraphNodeKeyView::Int64(999),
                        GraphNodeKeyView::Int64(999), 1.0, std::nullopt)
                    .ok());
    GraphReadView dirty_view(jac_seg, nullptr, nullptr, ryow, 10);
    ASSERT_FALSE(dirty_view.IsCleanDenseSegment());

    OperatorMemoryPool jac_tight_pool(&root, /*work_mem_bytes=*/1560u,
                                      /*is_spillable=*/false);
    GraphExecContext jac_oom_ctx;
    jac_oom_ctx.memory_pool = &jac_tight_pool;
    auto jac_oom = GraphJaccard(dirty_view, GraphNodeKeyView::Int64(1),
                                GraphNodeKeyView::Int64(2), GraphDirection::OUT,
                                std::nullopt, jac_oom_ctx);
    ASSERT_FALSE(jac_oom.ok());
    EXPECT_EQ(jac_oom.status().sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);

    // Dirty `GraphPageRank` with `n == 0` (`read_ts = 0` < `create_ts = 1`,
    // `max_vid = 202` => `vid_to_active` reserves `808 B`): at `work_mem =
    // 700 B`, reserving `vid_to_active` must trigger OOM before allocating
    // `vid_to_active` or returning `{}`.
    GraphReadView all_invisible_view(jac_seg, nullptr, nullptr, nullptr, 0);
    ASSERT_FALSE(all_invisible_view.IsCleanDenseSegment());

    OperatorMemoryPool pr_empty_pool(&root, /*work_mem_bytes=*/700u,
                                     /*is_spillable=*/false);
    GraphExecContext pr_empty_ctx;
    pr_empty_ctx.memory_pool = &pr_empty_pool;
    auto pr_empty_oom =
        GraphPageRank(all_invisible_view, 0.85, 10, 1e-6, false, pr_empty_ctx);
    ASSERT_FALSE(pr_empty_oom.ok());
    EXPECT_EQ(pr_empty_oom.status().sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(root.QueryCurrentBytes(), 0u);

    // Root-capped (`work_mem_bytes = 0`, `RootMemoryPool = 4 KiB`):
    // `BufferedGraphReservation` must fall back to `Root()->MaxQueryMemoryBytes()`
    // so tight query-wide caps trigger `53200 OUT_OF_MEMORY` promptly with
    // zero leaked bytes.
    RootMemoryPool tight_root(/*max_query_memory_bytes=*/4096u);
    OperatorMemoryPool root_only_pool(&tight_root, /*work_mem_bytes=*/0u,
                                      /*is_spillable=*/false);
    GraphExecContext root_only_ctx;
    root_only_ctx.memory_pool = &root_only_pool;
    root_only_ctx.max_hops_limit = 2000;
    auto root_bfs_oom =
        GraphBfs(view, GraphNodeKeyView::Int64(0), 2000, GraphDirection::OUT,
                 std::nullopt, root_only_ctx);
    ASSERT_FALSE(root_bfs_oom.ok());
    EXPECT_EQ(root_bfs_oom.status().sql_state(), SqlState::OUT_OF_MEMORY);
    EXPECT_EQ(tight_root.QueryCurrentBytes(), 0u);
  }
}

}  // namespace
}  // namespace rocksql
