// =============================================================================
// tests/unit/str_tree_test.cpp — Flat-Array STR-Tree Kernel Unit Tests
// =============================================================================
//
// Exercises `src/common/types/str_tree.{hpp,cpp}`:
//   - 40-byte POD layout invariants for `StrTreeNode` and `StrTreeItem`.
//   - `StrTree::Build` across 0, 1, 16, 17, 1,000, and 10,000 items (points,
//     overlapping rectangles, identical-center duplicates), determinism across
//     input permutations, and rejection of invalid `node_capacity` / BBoxes.
//   - Iterative DFS `QueryBBox` exact parity vs brute force across 100 random
//     query rectangles, point/boundary/disjoint queries, deep >64-level stack
//     overflow handling, and early-stopping `bool` callbacks.
//   - Best-First `StrTreeKnnCursor` strictly non-decreasing distance order vs
//     brute-force sort for point and polygon BBox queries, `PeekMinDistSq`
//     admissibility, deterministic ties, and empty/invalid-query cursors.
//   - Review Focus #1: `StrTree::FromRawBuffers` structural and bounds
//     validation against crafted/corrupted buffers (OOB, integer wrap,
//     self/forward cycles, zero-count nodes, non-finite/inverted/shrunk MBRs).
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/geometry_types.hpp"
#include "common/types/str_tree.hpp"

namespace rocksql {
namespace {

static_assert(sizeof(StrTreeNode) == 40);
static_assert(sizeof(StrTreeItem) == 40);
static_assert(std::is_trivially_copyable_v<StrTreeNode>);
static_assert(std::is_trivially_copyable_v<StrTreeItem>);

[[nodiscard]] BBox2D UnionBoxes(const BBox2D& a, const BBox2D& b) noexcept {
  return BBox2D{
      std::min(a.min_x, b.min_x),
      std::min(a.min_y, b.min_y),
      std::max(a.max_x, b.max_x),
      std::max(a.max_y, b.max_y),
  };
}

// Generates deterministic mixed spatial items (points, overlapping boxes,
// degenerate segments, and identical-center duplicates).
std::vector<StrTreeItem> MakeMixedItems(size_t count, uint64_t seed = 42) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> coord_dist(-1000.0, 1000.0);
  std::uniform_real_distribution<double> span_dist(0.0, 35.0);

  std::vector<StrTreeItem> items;
  items.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    BBox2D bbox{};
    if (i % 10 == 0) {
      // Exact point item.
      const double x = coord_dist(rng);
      const double y = coord_dist(rng);
      bbox = BBox2D{x, y, x, y};
    } else if (i % 10 == 1) {
      // Identical-center concentric rectangles to exercise tie-breakers.
      const double half = static_cast<double>(i % 7) * 0.5;
      bbox = BBox2D{12.5 - half, -7.5 - half, 12.5 + half, -7.5 + half};
    } else if (i % 10 == 2) {
      // Degenerate zero-height horizontal segment.
      const double x = coord_dist(rng);
      const double y = coord_dist(rng);
      bbox = BBox2D{x, y, x + span_dist(rng), y};
    } else {
      const double x = coord_dist(rng);
      const double y = coord_dist(rng);
      bbox = BBox2D{x, y, x + span_dist(rng), y + span_dist(rng)};
    }
    items.push_back(StrTreeItem{bbox, static_cast<uint64_t>(i) * 3u + 7u});
  }
  return items;
}

void VerifyTreeInvariants(const StrTree& tree,
                          const std::vector<StrTreeItem>& expected_items) {
  if (expected_items.empty()) {
    EXPECT_TRUE(tree.empty());
    EXPECT_EQ(tree.item_count(), 0u);
    EXPECT_EQ(tree.node_count(), 0u);
    EXPECT_EQ(tree.root_index(), kStrTreeEmptyRoot);
    EXPECT_TRUE(std::isinf(tree.extent_bbox().min_x) &&
                tree.extent_bbox().min_x > 0.0);
    EXPECT_TRUE(std::isinf(tree.extent_bbox().min_y) &&
                tree.extent_bbox().min_y > 0.0);
    EXPECT_TRUE(std::isinf(tree.extent_bbox().max_x) &&
                tree.extent_bbox().max_x < 0.0);
    EXPECT_TRUE(std::isinf(tree.extent_bbox().max_y) &&
                tree.extent_bbox().max_y < 0.0);
    return;
  }

  ASSERT_FALSE(tree.empty());
  ASSERT_EQ(tree.item_count(), expected_items.size());
  ASSERT_GE(tree.node_count(), 1u);
  ASSERT_EQ(tree.root_index(), tree.node_count() - 1u);
  EXPECT_GE(tree.EstimatedMemoryBytes(),
            tree.node_count() * sizeof(StrTreeNode) +
                tree.item_count() * sizeof(StrTreeItem));

  const auto& nodes = tree.nodes();
  const auto& items = tree.items();

  // Verify exact structural invariants for every node in the flat array.
  for (size_t i = 0; i < nodes.size(); ++i) {
    const StrTreeNode& n = nodes[i];
    const uint32_t cnt = n.child_count();
    ASSERT_GT(cnt, 0u) << "node " << i;
    ASSERT_LE(cnt, tree.node_capacity()) << "node " << i;

    if (n.is_leaf()) {
      ASSERT_LE(static_cast<uint64_t>(n.child_offset) + cnt, items.size());
      for (uint32_t k = 0; k < cnt; ++k) {
        EXPECT_TRUE(BBoxContains(n.bbox, items[n.child_offset + k].bbox));
      }
    } else {
      ASSERT_LE(static_cast<uint64_t>(n.child_offset) + cnt, i)
          << "internal node " << i << " must reference strictly lower indices";
      for (uint32_t k = 0; k < cnt; ++k) {
        EXPECT_TRUE(BBoxContains(n.bbox, nodes[n.child_offset + k].bbox));
      }
    }
  }

  BBox2D expected_extent = expected_items[0].bbox;
  for (size_t i = 1; i < expected_items.size(); ++i) {
    expected_extent = UnionBoxes(expected_extent, expected_items[i].bbox);
  }
  EXPECT_EQ(tree.extent_bbox(), nodes[tree.root_index()].bbox);
  EXPECT_EQ(tree.extent_bbox(), expected_extent);

  // Verify bijection of payload_id values.
  std::vector<uint64_t> actual_ids;
  std::vector<uint64_t> expected_ids;
  actual_ids.reserve(items.size());
  expected_ids.reserve(expected_items.size());
  for (const auto& it : items) {
    actual_ids.push_back(it.payload_id);
  }
  for (const auto& it : expected_items) {
    expected_ids.push_back(it.payload_id);
  }
  std::sort(actual_ids.begin(), actual_ids.end());
  std::sort(expected_ids.begin(), expected_ids.end());
  EXPECT_EQ(actual_ids, expected_ids);
}

TEST(StrTreeTest, ConstantsAndNodeBitPacking) {
  EXPECT_EQ(kDefaultStrTreeNodeCapacity, 16u);
  EXPECT_EQ(kMinStrTreeNodeCapacity, 4u);
  EXPECT_EQ(kMaxStrTreeNodeCapacity, 64u);
  EXPECT_EQ(kStrTreeEmptyRoot, UINT32_MAX);
  EXPECT_EQ(kStrTreeLeafFlag, 1u << 31);
  EXPECT_EQ(kStrTreeCountMask, ~(1u << 31));

  StrTreeNode leaf_node{};
  leaf_node.child_offset = 42;
  leaf_node.child_count_and_leaf = kStrTreeLeafFlag | 16u;
  EXPECT_TRUE(leaf_node.is_leaf());
  EXPECT_EQ(leaf_node.child_count(), 16u);

  StrTreeNode internal_node{};
  internal_node.child_offset = 7;
  internal_node.child_count_and_leaf = 12u;
  EXPECT_FALSE(internal_node.is_leaf());
  EXPECT_EQ(internal_node.child_count(), 12u);

  StrTree default_tree;
  VerifyTreeInvariants(default_tree, {});
  EXPECT_EQ(default_tree.node_capacity(), kDefaultStrTreeNodeCapacity);
  EXPECT_EQ(default_tree.EstimatedMemoryBytes(), 0u);
}

TEST(StrTreeTest, BuildSizesDeterminismAndValidation) {
  for (size_t count : {size_t{0}, size_t{1}, size_t{16}, size_t{17},
                       size_t{1000}, size_t{10000}}) {
    const auto input = MakeMixedItems(count, 100 + count);
    auto built = StrTree::Build(input, kDefaultStrTreeNodeCapacity);
    ASSERT_TRUE(built.ok()) << "count=" << count << ": "
                            << built.status().message();
    VerifyTreeInvariants(built.value(), input);
  }

  // Boundary node capacities [4, 64] must succeed.
  {
    const auto input = MakeMixedItems(250, 777);
    auto min_cap = StrTree::Build(input, kMinStrTreeNodeCapacity);
    ASSERT_TRUE(min_cap.ok()) << min_cap.status().message();
    VerifyTreeInvariants(min_cap.value(), input);

    auto max_cap = StrTree::Build(input, kMaxStrTreeNodeCapacity);
    ASSERT_TRUE(max_cap.ok()) << max_cap.status().message();
    VerifyTreeInvariants(max_cap.value(), input);
  }

  // Determinism across repeated builds and input permutations (including ties).
  {
    std::vector<StrTreeItem> items = MakeMixedItems(350, 999);
    // Append explicit identical-center items with distinct payload_ids.
    for (uint64_t id = 10000; id < 10040; ++id) {
      items.push_back(StrTreeItem{BBox2D{5.0, 5.0, 5.0, 5.0}, id});
    }

    auto ref = StrTree::Build(items, 8);
    ASSERT_TRUE(ref.ok());

    auto shuffled_a = items;
    std::mt19937_64 rng_a(12345);
    std::shuffle(shuffled_a.begin(), shuffled_a.end(), rng_a);
    auto built_a = StrTree::Build(std::move(shuffled_a), 8);
    ASSERT_TRUE(built_a.ok());

    auto shuffled_b = items;
    std::reverse(shuffled_b.begin(), shuffled_b.end());
    auto built_b = StrTree::Build(std::move(shuffled_b), 8);
    ASSERT_TRUE(built_b.ok());

    EXPECT_EQ(built_a.value().nodes(), ref.value().nodes());
    EXPECT_EQ(built_a.value().items(), ref.value().items());
    EXPECT_EQ(built_b.value().nodes(), ref.value().nodes());
    EXPECT_EQ(built_b.value().items(), ref.value().items());
  }

  // Invalid node_capacity rejected with SQLSTATE 22023 (even on empty items).
  for (uint16_t bad_cap : {uint16_t{0}, uint16_t{3}, uint16_t{65}, uint16_t{256}}) {
    auto res_empty = StrTree::Build({}, bad_cap);
    ASSERT_FALSE(res_empty.ok()) << "bad_cap=" << bad_cap;
    EXPECT_EQ(res_empty.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);

    auto res_one = StrTree::Build(
        {StrTreeItem{BBox2D{0.0, 0.0, 1.0, 1.0}, 1}}, bad_cap);
    ASSERT_FALSE(res_one.ok()) << "bad_cap=" << bad_cap;
    EXPECT_EQ(res_one.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  // NaN / Inf / inverted BBox2D rejected with SQLSTATE 22023.
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double pos_inf = std::numeric_limits<double>::infinity();
  const double neg_inf = -std::numeric_limits<double>::infinity();
  const std::vector<BBox2D> bad_bboxes = {
      BBox2D{qnan, 0.0, 1.0, 1.0},
      BBox2D{0.0, qnan, 1.0, 1.0},
      BBox2D{0.0, 0.0, qnan, 1.0},
      BBox2D{0.0, 0.0, 1.0, qnan},
      BBox2D{pos_inf, 0.0, pos_inf, 1.0},
      BBox2D{neg_inf, 0.0, 1.0, 1.0},
      BBox2D{0.0, 0.0, 1.0, pos_inf},
      BBox2D{5.0, 0.0, 4.0, 1.0},          // inverted X
      BBox2D{0.0, 5.0, 1.0, 4.0},          // inverted Y
      BBox2D{pos_inf, pos_inf, neg_inf, neg_inf},  // empty bbox
  };
  for (size_t idx = 0; idx < bad_bboxes.size(); ++idx) {
    auto res = StrTree::Build({StrTreeItem{bad_bboxes[idx], idx}});
    ASSERT_FALSE(res.ok()) << "bad_bbox index=" << idx;
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }
}

TEST(StrTreeTest, QueryBBoxParityEarlyStopAndDeepStackOverflow) {
  auto verify_query_parity = [](const StrTree& tree,
                                const std::vector<StrTreeItem>& items,
                                const BBox2D& q,
                                uint64_t* out_visited = nullptr) {
    std::vector<uint64_t> actual;
    uint64_t visited = 0;
    tree.QueryBBox(
        q, [&](uint64_t id) { actual.push_back(id); }, &visited);
    if (out_visited != nullptr) {
      *out_visited = visited;
    }
    EXPECT_LE(visited, tree.node_count());

    std::vector<uint64_t> expected;
    for (const auto& item : items) {
      if (BBoxOverlaps(item.bbox, q)) {
        expected.push_back(item.payload_id);
      }
    }
    std::sort(actual.begin(), actual.end());
    std::sort(expected.begin(), expected.end());
    EXPECT_EQ(actual, expected);
  };

  // Empty tree query returns immediately with 0 visited nodes.
  {
    auto empty_tree = StrTree::Build({}).value();
    uint64_t visited = 123;
    std::vector<uint64_t> hits;
    empty_tree.QueryBBox(
        BBox2D{-10.0, -10.0, 10.0, 10.0},
        [&](uint64_t id) { hits.push_back(id); }, &visited);
    EXPECT_TRUE(hits.empty());
    EXPECT_EQ(visited, 0u);
  }

  // Test across capacities and sizes including 10,000 items.
  for (auto [count, cap] : std::vector<std::pair<size_t, uint16_t>>{
           {1, 4}, {16, 16}, {17, 4}, {1000, 8}, {10000, 16}}) {
    const auto items = MakeMixedItems(count, 500 + count);
    auto tree_res = StrTree::Build(items, cap);
    ASSERT_TRUE(tree_res.ok());
    const StrTree& tree = tree_res.value();

    // 100 random query rectangles.
    std::mt19937_64 rng(2026 + count);
    std::uniform_real_distribution<double> coord(-1100.0, 1100.0);
    std::uniform_real_distribution<double> width(0.0, 400.0);
    for (int q_idx = 0; q_idx < 100; ++q_idx) {
      const double x0 = coord(rng);
      const double y0 = coord(rng);
      const BBox2D q{x0, y0, x0 + width(rng), y0 + width(rng)};
      verify_query_parity(tree, items, q);
    }

    // Point queries (hit existing item point and concentric cluster).
    verify_query_parity(tree, items, items[0].bbox);
    verify_query_parity(tree, items, BBox2D{12.5, -7.5, 12.5, -7.5});

    // Disjoint query outside extent visits 0 nodes.
    uint64_t disjoint_visited = 999;
    verify_query_parity(tree, items, BBox2D{5000.0, 5000.0, 5010.0, 5010.0},
                        &disjoint_visited);
    EXPECT_EQ(disjoint_visited, 0u);

    // Invalid / inverted / NaN query boxes produce 0 hits and 0 visits.
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    for (const BBox2D& bad_q : {BBox2D{qnan, 0.0, 1.0, 1.0},
                                BBox2D{10.0, 0.0, 5.0, 1.0},
                                BBox2D{0.0, 10.0, 1.0, 5.0}}) {
      uint64_t bad_visited = 999;
      std::vector<uint64_t> bad_hits;
      tree.QueryBBox(
          bad_q, [&](uint64_t id) { bad_hits.push_back(id); }, &bad_visited);
      EXPECT_TRUE(bad_hits.empty());
      EXPECT_EQ(bad_visited, 0u);
    }
  }

  // Selective query on 10,000 items visits far fewer nodes than total, and
  // early-stop `bool` callback stops immediately.
  {
    const auto items = MakeMixedItems(10000, 8888);
    auto tree = StrTree::Build(items, 16).value();

    uint64_t selective_visited = 0;
    verify_query_parity(tree, items, BBox2D{10.0, 10.0, 15.0, 15.0},
                        &selective_visited);
    EXPECT_LT(selective_visited, tree.node_count() / 2u);

    // Early-stop after 5 hits on the whole extent.
    std::vector<uint64_t> limited;
    uint64_t early_visited = 0;
    tree.QueryBBox(
        tree.extent_bbox(),
        [&](uint64_t id) -> bool {
          limited.push_back(id);
          return limited.size() < 5u;
        },
        &early_visited);
    EXPECT_EQ(limited.size(), 5u);
    EXPECT_LT(early_visited, tree.node_count());

    // Early-stop returning true for every item yields all items.
    std::vector<uint64_t> all_via_bool;
    tree.QueryBBox(tree.extent_bbox(), [&](uint64_t id) -> bool {
      all_via_bool.push_back(id);
      return true;
    });
    EXPECT_EQ(all_via_bool.size(), items.size());
  }

  // Deep >64-level synthetic tree via FromRawBuffers to exercise DFS stack
  // overflow vector (`> 64` simultaneous entries).
  {
    constexpr uint32_t kNumItems = 72;
    std::vector<StrTreeItem> items;
    std::vector<StrTreeNode> nodes;
    items.reserve(kNumItems);

    for (uint32_t i = 0; i < kNumItems; ++i) {
      const double v = static_cast<double>(i);
      items.push_back(StrTreeItem{BBox2D{v, v, v + 1.0, v + 1.0}, i + 100u});
    }

    // Leaf 0 & Leaf 1 -> Internal 2 (covering 0..1), then alternating
    // Leaf(i) + Internal(prev_internal, prev_leaf) up to depth 71.
    nodes.push_back(
        StrTreeNode{items[0].bbox, 0u, kStrTreeLeafFlag | 1u});
    nodes.push_back(
        StrTreeNode{items[1].bbox, 1u, kStrTreeLeafFlag | 1u});
    BBox2D cur_bbox = UnionBoxes(items[0].bbox, items[1].bbox);
    nodes.push_back(StrTreeNode{cur_bbox, 0u, 2u});

    for (uint32_t i = 2; i < kNumItems; ++i) {
      const uint32_t prev_internal = static_cast<uint32_t>(nodes.size() - 1u);
      nodes.push_back(
          StrTreeNode{items[i].bbox, i, kStrTreeLeafFlag | 1u});
      cur_bbox = UnionBoxes(cur_bbox, items[i].bbox);
      nodes.push_back(StrTreeNode{cur_bbox, prev_internal, 2u});
    }

    auto deep_res = StrTree::FromRawBuffers(4, std::move(nodes), items);
    ASSERT_TRUE(deep_res.ok()) << deep_res.status().message();
    verify_query_parity(deep_res.value(), items, BBox2D{0.0, 0.0, 100.0, 100.0});
    verify_query_parity(deep_res.value(), items, BBox2D{0.2, 0.2, 0.8, 0.8});
  }
}

TEST(StrTreeTest, KnnCursorExactOrderPeekAndEdgeCases) {
  // Empty and null tree cursors.
  {
    auto empty_tree = StrTree::Build({}).value();
    StrTreeKnnCursor empty_cursor(&empty_tree, BBox2D{0.0, 0.0, 1.0, 1.0});
    EXPECT_TRUE(empty_cursor.Empty());
    double peek = -1.0;
    EXPECT_FALSE(empty_cursor.PeekMinDistSq(&peek));
    uint64_t id = 0;
    double d2 = 0.0;
    uint64_t visited = 0;
    EXPECT_FALSE(empty_cursor.Next(&id, &d2, &visited));
    EXPECT_EQ(visited, 0u);

    StrTreeKnnCursor null_cursor(nullptr, BBox2D{0.0, 0.0, 1.0, 1.0});
    EXPECT_TRUE(null_cursor.Empty());
    EXPECT_FALSE(null_cursor.PeekMinDistSq(&peek));
    EXPECT_FALSE(null_cursor.Next(&id, &d2));
  }

  // Invalid / NaN / inverted query BBox leaves cursor empty.
  {
    const auto items = MakeMixedItems(16, 42);
    auto tree = StrTree::Build(items, 4).value();
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    for (const BBox2D& bad_q :
         {BBox2D{qnan, 0.0, 1.0, 1.0}, BBox2D{2.0, 0.0, 1.0, 1.0}}) {
      StrTreeKnnCursor bad_cursor(&tree, bad_q);
      EXPECT_TRUE(bad_cursor.Empty());
      uint64_t id = 0;
      double d2 = 0.0;
      EXPECT_FALSE(bad_cursor.Next(&id, &d2));
    }
  }

  auto check_full_knn = [](const StrTree& tree,
                           const std::vector<StrTreeItem>& items,
                           const BBox2D& query_bbox) {
    struct BruteEntry {
      double d2;
      uint64_t payload_id;
    };
    std::vector<BruteEntry> expected;
    expected.reserve(items.size());
    for (const auto& item : items) {
      expected.push_back(
          BruteEntry{BBoxMinDistSq(query_bbox, item.bbox), item.payload_id});
    }
    std::sort(expected.begin(), expected.end(),
              [](const BruteEntry& a, const BruteEntry& b) {
                if (a.d2 != b.d2) {
                  return a.d2 < b.d2;
                }
                return a.payload_id < b.payload_id;
              });

    StrTreeKnnCursor cursor(&tree, query_bbox);
    std::vector<BruteEntry> actual;
    actual.reserve(items.size());
    double prev_d2 = -1.0;
    uint64_t visited = 0;

    while (!cursor.Empty()) {
      double peek_d2 = -1.0;
      ASSERT_TRUE(cursor.PeekMinDistSq(&peek_d2));

      uint64_t id = 0;
      double d2 = -1.0;
      ASSERT_TRUE(cursor.Next(&id, &d2, &visited));

      // Admissibility: PeekMinDistSq never exceeds the next yielded distance.
      EXPECT_LE(peek_d2, d2);
      // Strictly non-decreasing yielded squared distance.
      EXPECT_GE(d2, prev_d2);
      prev_d2 = d2;

      actual.push_back(BruteEntry{d2, id});
    }

    EXPECT_TRUE(cursor.Empty());
    double dummy = 0.0;
    EXPECT_FALSE(cursor.PeekMinDistSq(&dummy));
    uint64_t dummy_id = 0;
    EXPECT_FALSE(cursor.Next(&dummy_id, &dummy, &visited));
    EXPECT_EQ(visited, tree.node_count());

    ASSERT_EQ(actual.size(), expected.size());
    // Sort ties by payload_id to compare exact multiset at each distance.
    std::sort(actual.begin(), actual.end(),
              [](const BruteEntry& a, const BruteEntry& b) {
                if (a.d2 != b.d2) {
                  return a.d2 < b.d2;
                }
                return a.payload_id < b.payload_id;
              });
    for (size_t i = 0; i < expected.size(); ++i) {
      EXPECT_DOUBLE_EQ(actual[i].d2, expected[i].d2) << "index=" << i;
      EXPECT_EQ(actual[i].payload_id, expected[i].payload_id) << "index=" << i;
    }
  };

  for (auto [count, cap] : std::vector<std::pair<size_t, uint16_t>>{
           {1, 16}, {16, 16}, {17, 4}, {1000, 8}}) {
    const auto items = MakeMixedItems(count, 300 + count);
    auto tree = StrTree::Build(items, cap).value();

    // Point queries (inside, on cluster, far outside).
    check_full_knn(tree, items, BBox2D{12.5, -7.5, 12.5, -7.5});
    check_full_knn(tree, items, BBox2D{250.0, -340.0, 250.0, -340.0});
    check_full_knn(tree, items, BBox2D{-2500.0, 2500.0, -2500.0, 2500.0});

    // Polygon BBox queries (non-degenerate query rectangles).
    check_full_knn(tree, items, BBox2D{-50.0, -50.0, 50.0, 50.0});
    check_full_knn(tree, items, BBox2D{900.0, 900.0, 1200.0, 1200.0});
  }

  // Deterministic tie order and early top-K pruning on 1,000 items.
  {
    auto items = MakeMixedItems(1000, 444);
    for (uint64_t k = 0; k < 25; ++k) {
      items.push_back(StrTreeItem{BBox2D{0.0, 0.0, 2.0, 2.0}, 50000u + k});
    }
    auto tree = StrTree::Build(items, 8).value();

    const BBox2D q_pt{1.0, 1.0, 1.0, 1.0};
    StrTreeKnnCursor c1(&tree, q_pt);
    StrTreeKnnCursor c2(&tree, q_pt);
    uint64_t visited_top10 = 0;
    for (int step = 0; step < 10; ++step) {
      uint64_t id1 = 0;
      uint64_t id2 = 0;
      double d1 = 0.0;
      double d2 = 0.0;
      ASSERT_TRUE(c1.Next(&id1, &d1, &visited_top10));
      ASSERT_TRUE(c2.Next(&id2, &d2));
      EXPECT_EQ(id1, id2);
      EXPECT_DOUBLE_EQ(d1, d2);
    }
    EXPECT_LT(visited_top10, tree.node_count());
  }
}

TEST(StrTreeTest, FromRawBuffersRoundTripAndCorruptionRejection) {
  // Positive round-trips for empty, single-leaf, and multi-level trees.
  for (size_t count : {size_t{0}, size_t{1}, size_t{16}, size_t{500}}) {
    const auto input = MakeMixedItems(count, 700 + count);
    auto built = StrTree::Build(input, 8).value();
    auto restored = StrTree::FromRawBuffers(
        built.node_capacity(), built.nodes(), built.items());
    ASSERT_TRUE(restored.ok()) << "count=" << count << ": "
                               << restored.status().message();
    EXPECT_EQ(restored.value().nodes(), built.nodes());
    EXPECT_EQ(restored.value().items(), built.items());
    EXPECT_EQ(restored.value().extent_bbox(), built.extent_bbox());
    EXPECT_EQ(restored.value().root_index(), built.root_index());
  }

  // Baseline valid multi-level tree for mutation-based corruption tests.
  const auto valid_tree = StrTree::Build(MakeMixedItems(40, 123), 8).value();
  const auto valid_nodes = valid_tree.nodes();
  const auto valid_items = valid_tree.items();
  ASSERT_GE(valid_nodes.size(), 3u);
  const size_t root_idx = valid_nodes.size() - 1u;
  ASSERT_FALSE(valid_nodes[root_idx].is_leaf());

  auto expect_bad_raw = [](uint16_t cap, std::vector<StrTreeNode> nodes,
                           std::vector<StrTreeItem> items,
                           const char* label) {
    auto res = StrTree::FromRawBuffers(cap, std::move(nodes), std::move(items));
    ASSERT_FALSE(res.ok()) << "Expected failure for: " << label;
    EXPECT_EQ(res.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE)
        << "label=" << label;
  };

  // 1. Invalid node_capacity.
  expect_bad_raw(3, valid_nodes, valid_items, "node_capacity=3");
  expect_bad_raw(65, valid_nodes, valid_items, "node_capacity=65");

  // 2. Empty/non-empty mismatch.
  expect_bad_raw(8, {}, valid_items, "empty nodes with non-empty items");
  expect_bad_raw(8, valid_nodes, {}, "non-empty nodes with empty items");

  // 3. Leaf OOB child_offset + child_count (including uint32 wrap-around).
  {
    auto nodes = valid_nodes;
    ASSERT_TRUE(nodes[0].is_leaf());
    nodes[0].child_offset = static_cast<uint32_t>(valid_items.size() - 1u);
    nodes[0].child_count_and_leaf = kStrTreeLeafFlag | 2u;
    expect_bad_raw(8, std::move(nodes), valid_items, "leaf OOB");
  }
  {
    auto nodes = valid_nodes;
    nodes[0].child_offset = UINT32_MAX - 1u;
    nodes[0].child_count_and_leaf = kStrTreeLeafFlag | 4u;
    expect_bad_raw(8, std::move(nodes), valid_items, "leaf uint32 wrap OOB");
  }

  // 4. Internal node OOB / self-reference / forward-reference / cycle.
  {
    auto nodes = valid_nodes;
    nodes[root_idx].child_offset = static_cast<uint32_t>(root_idx);
    nodes[root_idx].child_count_and_leaf = 1u;
    expect_bad_raw(8, std::move(nodes), valid_items, "self-reference root");
  }
  {
    auto nodes = valid_nodes;
    nodes[root_idx].child_offset = static_cast<uint32_t>(root_idx - 1u);
    nodes[root_idx].child_count_and_leaf = 2u;
    expect_bad_raw(8, std::move(nodes), valid_items,
                   "internal node child_offset+count > parent_index");
  }
  {
    // Two internal nodes forming a mutual cycle (i=1 -> 2, i=2 -> 1).
    std::vector<StrTreeItem> items = {
        StrTreeItem{BBox2D{0.0, 0.0, 1.0, 1.0}, 1},
    };
    std::vector<StrTreeNode> nodes = {
        StrTreeNode{BBox2D{0.0, 0.0, 1.0, 1.0}, 0u, kStrTreeLeafFlag | 1u},
        StrTreeNode{BBox2D{0.0, 0.0, 1.0, 1.0}, 2u, 1u},
        StrTreeNode{BBox2D{0.0, 0.0, 1.0, 1.0}, 1u, 1u},
    };
    expect_bad_raw(4, std::move(nodes), std::move(items), "mutual cycle");
  }
  {
    // Internal node at index 0 is impossible in strictly bottom-up flat layout.
    std::vector<StrTreeItem> items = {
        StrTreeItem{BBox2D{0.0, 0.0, 1.0, 1.0}, 1},
    };
    std::vector<StrTreeNode> nodes = {
        StrTreeNode{BBox2D{0.0, 0.0, 1.0, 1.0}, 0u, 1u},
    };
    expect_bad_raw(4, std::move(nodes), std::move(items),
                   "internal node at index 0");
  }

  // 5. Zero-count node (both leaf and internal).
  {
    auto nodes = valid_nodes;
    nodes[0].child_count_and_leaf = kStrTreeLeafFlag | 0u;
    expect_bad_raw(8, std::move(nodes), valid_items, "zero-count leaf");
  }
  {
    auto nodes = valid_nodes;
    nodes[root_idx].child_count_and_leaf = 0u;
    expect_bad_raw(8, std::move(nodes), valid_items, "zero-count internal");
  }

  // 6. Non-finite and inverted MBRs in items and nodes.
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double pos_inf = std::numeric_limits<double>::infinity();
  {
    auto items = valid_items;
    items[0].bbox.min_x = qnan;
    expect_bad_raw(8, valid_nodes, std::move(items), "NaN item bbox");
  }
  {
    auto items = valid_items;
    items[0].bbox = BBox2D{5.0, 0.0, 1.0, 1.0};
    expect_bad_raw(8, valid_nodes, std::move(items), "inverted item bbox");
  }
  {
    auto nodes = valid_nodes;
    nodes[0].bbox.max_y = pos_inf;
    expect_bad_raw(8, std::move(nodes), valid_items, "Inf node bbox");
  }
  {
    auto nodes = valid_nodes;
    nodes[root_idx].bbox = BBox2D{10.0, 10.0, 5.0, 20.0};
    expect_bad_raw(8, std::move(nodes), valid_items, "inverted root bbox");
  }

  // 7. Parent/root MBR does not enclose child/tree cleanly.
  {
    auto nodes = valid_nodes;
    // Shrink leaf 0 bbox to a tiny box that cannot enclose its items.
    const double mid_x = (nodes[0].bbox.min_x + nodes[0].bbox.max_x) * 0.5;
    const double mid_y = (nodes[0].bbox.min_y + nodes[0].bbox.max_y) * 0.5;
    nodes[0].bbox = BBox2D{mid_x, mid_y, mid_x, mid_y};
    expect_bad_raw(8, std::move(nodes), valid_items,
                   "shrunk leaf bbox fails child containment");
  }
  {
    auto nodes = valid_nodes;
    // Shrink root bbox so an item escapes root coverage.
    nodes[root_idx].bbox = valid_nodes[0].bbox;
    expect_bad_raw(8, std::move(nodes), valid_items,
                   "shrunk root bbox fails tree coverage");
  }

  // 8. child_count > node_capacity (leaf and internal).
  {
    const BBox2D unit_box{0.0, 0.0, 1.0, 1.0};
    std::vector<StrTreeItem> items(5, StrTreeItem{unit_box, 1});
    std::vector<StrTreeNode> nodes = {
        StrTreeNode{unit_box, 0u, kStrTreeLeafFlag | 5u},
    };
    expect_bad_raw(4, std::move(nodes), std::move(items),
                   "leaf child_count > node_capacity");
  }
  {
    const BBox2D unit_box{0.0, 0.0, 1.0, 1.0};
    std::vector<StrTreeItem> items(5, StrTreeItem{unit_box, 1});
    std::vector<StrTreeNode> nodes;
    for (uint32_t i = 0; i < 5u; ++i) {
      nodes.push_back(StrTreeNode{unit_box, i, kStrTreeLeafFlag | 1u});
    }
    nodes.push_back(StrTreeNode{unit_box, 0u, 5u});
    expect_bad_raw(4, std::move(nodes), std::move(items),
                   "internal child_count > node_capacity");
  }

  // 9. Diamond DAG / overlapping child slices (in-degree > 1).
  {
    const BBox2D unit_box{0.0, 0.0, 1.0, 1.0};
    std::vector<StrTreeItem> items = {
        StrTreeItem{unit_box, 1},
        StrTreeItem{unit_box, 2},
    };
    std::vector<StrTreeNode> nodes = {
        StrTreeNode{unit_box, 0u, kStrTreeLeafFlag | 1u},
        StrTreeNode{unit_box, 1u, kStrTreeLeafFlag | 1u},
        StrTreeNode{unit_box, 0u, 2u},
        StrTreeNode{unit_box, 1u, 1u},  // shares nodes[1] with nodes[2]
        StrTreeNode{unit_box, 2u, 2u},
    };
    expect_bad_raw(4, std::move(nodes), std::move(items),
                   "diamond DAG shared internal child node");
  }
  {
    const BBox2D unit_box{0.0, 0.0, 1.0, 1.0};
    std::vector<StrTreeItem> items = {
        StrTreeItem{unit_box, 1},
        StrTreeItem{unit_box, 2},
    };
    std::vector<StrTreeNode> nodes = {
        StrTreeNode{unit_box, 0u, kStrTreeLeafFlag | 2u},
        StrTreeNode{unit_box, 1u, kStrTreeLeafFlag | 1u},  // shares items[1]
        StrTreeNode{unit_box, 0u, 2u},
    };
    expect_bad_raw(4, std::move(nodes), std::move(items),
                   "overlapping leaf slice sharing item");
  }

  // 10. Unreachable orphan item and orphan node enclosed by root_bbox.
  {
    const BBox2D unit_box{0.0, 0.0, 1.0, 1.0};
    const BBox2D inner_box{0.2, 0.2, 0.8, 0.8};
    std::vector<StrTreeItem> items = {
        StrTreeItem{unit_box, 1},
        StrTreeItem{inner_box, 2},  // enclosed by root_bbox, never referenced
    };
    std::vector<StrTreeNode> nodes = {
        StrTreeNode{unit_box, 0u, kStrTreeLeafFlag | 1u},
    };
    expect_bad_raw(4, std::move(nodes), std::move(items),
                   "unreachable orphan item enclosed by root_bbox");
  }
  {
    const BBox2D unit_box{0.0, 0.0, 1.0, 1.0};
    const BBox2D inner_box{0.2, 0.2, 0.8, 0.8};
    std::vector<StrTreeItem> items = {
        StrTreeItem{unit_box, 1},
        StrTreeItem{inner_box, 2},
    };
    std::vector<StrTreeNode> nodes = {
        StrTreeNode{unit_box, 0u, kStrTreeLeafFlag | 1u},
        StrTreeNode{inner_box, 1u, kStrTreeLeafFlag | 1u},  // orphan node
        StrTreeNode{unit_box, 0u, 1u},                      // covers only [0]
    };
    expect_bad_raw(4, std::move(nodes), std::move(items),
                   "unreachable orphan node enclosed by root_bbox");
  }
}

}  // namespace
}  // namespace rocksql
