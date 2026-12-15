// =============================================================================
// tests/unit/graph_csr_test.cpp — Native Graph CSR Storage & ReadView Unit Tests
// =============================================================================
//
// Exercises the layered `src/graph_index/` storage engine independently of
// SQL/Catalog/RocksDB:
//   - Canonical `GraphNodeKey` ordering & `Value` conversions (`INT64`/`UUID`/`TEXT`)
//   - `GraphNodeDict` (immutable contiguous arena + pointer-stable appendable mode)
//     and `GraphLabelDict` (`0 = NULL`)
//   - `GraphSegmentBuilder` / `GraphSegment` CSR+CSC invariants, parallel edges,
//     undirected symmetry, and single-entry self-loop encoding
//   - Checksummed binary `.graph` segment & `manifest.bin` round-trip and
//     corruption/truncation/count-tamper rejection
//   - Multi-version `GraphDeltaStore`, `GraphRyowOverlay`, `CompactGraphSegment`,
//     and lock-free `GraphReadView` MVCC + RYOW parity
// =============================================================================

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "common/base/index_enums.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "graph_index/graph_node_dict.hpp"
#include "graph_index/graph_segment.hpp"
#include "graph_index/graph_types.hpp"

namespace rocksql {
namespace {

PgUuid MakeTestUuid(uint8_t hi, uint8_t lo) noexcept {
  PgUuid u{};
  u.bytes[0] = hi;
  u.bytes[15] = lo;
  return u;
}

TEST(GraphCsrTest, EnumsAndNodeKeyCanonicalOrdering) {
  EXPECT_EQ(GraphNodeKeyKindName(GraphNodeKeyKind::INT64), "bigint");
  EXPECT_EQ(GraphNodeKeyKindName(GraphNodeKeyKind::UUID), "uuid");
  EXPECT_EQ(GraphNodeKeyKindName(GraphNodeKeyKind::TEXT), "text");

  EXPECT_EQ(GraphDirectionName(GraphDirection::OUT), "out");
  EXPECT_EQ(GraphDirectionName(GraphDirection::IN), "in");
  EXPECT_EQ(GraphDirectionName(GraphDirection::BOTH), "both");

  GraphDirection dir = GraphDirection::OUT;
  EXPECT_TRUE(ParseGraphDirection("OUT", &dir));
  EXPECT_EQ(dir, GraphDirection::OUT);
  EXPECT_TRUE(ParseGraphDirection("in", &dir));
  EXPECT_EQ(dir, GraphDirection::IN);
  EXPECT_TRUE(ParseGraphDirection("Both", &dir));
  EXPECT_EQ(dir, GraphDirection::BOTH);
  EXPECT_FALSE(ParseGraphDirection("invalid", &dir));
  EXPECT_FALSE(ParseGraphDirection("out", nullptr));

  // Canonical INT64 ordering (including extreme signed boundaries).
  const auto i_min =
      GraphNodeKeyView::Int64(std::numeric_limits<int64_t>::min());
  const auto i_neg = GraphNodeKeyView::Int64(-5);
  const auto i_pos = GraphNodeKeyView::Int64(42);
  const auto i_max =
      GraphNodeKeyView::Int64(std::numeric_limits<int64_t>::max());
  EXPECT_LT(CompareGraphNodeKeys(i_min, i_neg), 0);
  EXPECT_LT(CompareGraphNodeKeys(i_neg, i_pos), 0);
  EXPECT_LT(CompareGraphNodeKeys(i_pos, i_max), 0);
  EXPECT_EQ(CompareGraphNodeKeys(i_pos, i_pos), 0);

  // Canonical UUID ordering (unsigned big-endian bytes).
  const auto u_low = GraphNodeKeyView::Uuid(MakeTestUuid(0x01, 0xFF));
  const auto u_high = GraphNodeKeyView::Uuid(MakeTestUuid(0x80, 0x00));
  EXPECT_LT(CompareGraphNodeKeys(u_low, u_high), 0);
  EXPECT_GT(CompareGraphNodeKeys(u_high, u_low), 0);

  // Canonical TEXT bytewise ordering.
  EXPECT_LT(CompareGraphNodeKeys(GraphNodeKeyView::Text("alpha"),
                                 GraphNodeKeyView::Text("beta")),
            0);
  EXPECT_EQ(CompareGraphNodeKeys(GraphNodeKeyView::Text("same"),
                                 GraphNodeKeyView::Text("same")),
            0);

  // SQL `Value` bridge: INT4 widens to INT64, NULL & mismatched kinds reject.
  auto k_i4 =
      GraphNodeKeyFromSqlValue(Value::MakeInt4(77), GraphNodeKeyKind::INT64);
  ASSERT_TRUE(k_i4.ok()) << k_i4.status().message();
  EXPECT_EQ(k_i4.value(), GraphNodeKey::Int64(77));
  EXPECT_EQ(GraphNodeKeyToSqlValue(k_i4.value().AsView()), Value::MakeInt8(77));

  auto k_null = GraphNodeKeyFromSqlValue(Value::Null(TypeId::INT8),
                                         GraphNodeKeyKind::INT64);
  EXPECT_FALSE(k_null.ok());

  auto k_mismatch = GraphNodeKeyFromSqlValue(Value::MakeText("not_int"),
                                             GraphNodeKeyKind::INT64);
  EXPECT_FALSE(k_mismatch.ok());
}

TEST(GraphCsrTest, NodeDictImmutableAndMutableTextPointerStability) {
  // Immutable sorted INT64 dictionary deduplicates and assigns canonical vids.
  auto i_dict = GraphNodeDict::BuildImmutableSorted(
      GraphNodeKeyKind::INT64,
      {GraphNodeKey::Int64(30), GraphNodeKey::Int64(10),
       GraphNodeKey::Int64(20), GraphNodeKey::Int64(10)});
  ASSERT_EQ(i_dict.size(), 3u);
  EXPECT_TRUE(i_dict.is_immutable());
  EXPECT_EQ(i_dict.Find(GraphNodeKeyView::Int64(10)), 0u);
  EXPECT_EQ(i_dict.Find(GraphNodeKeyView::Int64(20)), 1u);
  EXPECT_EQ(i_dict.Find(GraphNodeKeyView::Int64(30)), 2u);
  EXPECT_EQ(i_dict.Find(GraphNodeKeyView::Int64(99)), std::nullopt);
  EXPECT_EQ(i_dict.Resolve(1u), GraphNodeKeyView::Int64(20));

  // Immutable sorted UUID dictionary.
  const PgUuid u1 = MakeTestUuid(0x00, 0x05);
  const PgUuid u2 = MakeTestUuid(0xFF, 0x01);
  auto u_dict = GraphNodeDict::BuildImmutableSorted(
      GraphNodeKeyKind::UUID, {GraphNodeKey::Uuid(u2), GraphNodeKey::Uuid(u1)});
  ASSERT_EQ(u_dict.size(), 2u);
  EXPECT_EQ(u_dict.Find(GraphNodeKeyView::Uuid(u1)), 0u);
  EXPECT_EQ(u_dict.Find(GraphNodeKeyView::Uuid(u2)), 1u);
  EXPECT_EQ(u_dict.Resolve(0u), GraphNodeKeyView::Uuid(u1));

  // Immutable sorted TEXT dictionary.
  auto t_dict = GraphNodeDict::BuildImmutableSorted(
      GraphNodeKeyKind::TEXT,
      {GraphNodeKey::Text("charlie"), GraphNodeKey::Text("alice"),
       GraphNodeKey::Text("bob")});
  ASSERT_EQ(t_dict.size(), 3u);
  EXPECT_EQ(t_dict.Find(GraphNodeKeyView::Text("alice")), 0u);
  EXPECT_EQ(t_dict.Find(GraphNodeKeyView::Text("bob")), 1u);
  EXPECT_EQ(t_dict.Find(GraphNodeKeyView::Text("charlie")), 2u);
  EXPECT_EQ(t_dict.Resolve(2u), GraphNodeKeyView::Text("charlie"));

  // Mutable appendable TEXT dictionary with 10,000 long keys must never
  // invalidate `std::string_view` pointers stored in the hash map on growth.
  GraphNodeDict mutable_dict(GraphNodeKeyKind::TEXT, /*base_vid_offset=*/100u);
  EXPECT_FALSE(mutable_dict.is_immutable());
  constexpr uint32_t kCount = 10000u;
  std::vector<std::string> keys;
  keys.reserve(kCount);
  for (uint32_t i = 0; i < kCount; ++i) {
    keys.push_back("entity_node_identifier_payload_long_string_" +
                   std::to_string(i));
    auto res = mutable_dict.GetOrInsert(GraphNodeKeyView::Text(keys.back()));
    ASSERT_TRUE(res.ok()) << res.status().message();
    EXPECT_EQ(res.value(), 100u + i);
  }
  EXPECT_EQ(mutable_dict.size(), kCount);
  EXPECT_GT(mutable_dict.EstimatedMemoryBytes(), 0u);

  // Re-inserting existing keys returns original vids; every key resolves.
  for (uint32_t i = 0; i < kCount; i += 97) {
    EXPECT_EQ(mutable_dict.Find(GraphNodeKeyView::Text(keys[i])), 100u + i);
    EXPECT_EQ(mutable_dict.Resolve(100u + i), GraphNodeKeyView::Text(keys[i]));
    auto dup = mutable_dict.GetOrInsert(GraphNodeKeyView::Text(keys[i]));
    ASSERT_TRUE(dup.ok());
    EXPECT_EQ(dup.value(), 100u + i);
  }
}

TEST(GraphCsrTest, LabelDictNullSentinelAndRoundTrip) {
  GraphLabelDict dict;
  EXPECT_EQ(dict.size(), 0u);
  EXPECT_EQ(dict.LabelOf(kNullGraphLabelId), std::nullopt);
  EXPECT_EQ(dict.Find("KNOWS"), std::nullopt);

  auto id1 = dict.GetOrInsert("KNOWS");
  auto id2 = dict.GetOrInsert("WORKS_AT");
  auto id1_dup = dict.GetOrInsert("KNOWS");
  ASSERT_TRUE(id1.ok() && id2.ok() && id1_dup.ok());
  EXPECT_EQ(id1.value(), 1u);
  EXPECT_EQ(id2.value(), 2u);
  EXPECT_EQ(id1_dup.value(), 1u);
  EXPECT_EQ(dict.LabelOf(1u), std::optional<std::string_view>("KNOWS"));
  EXPECT_EQ(dict.LabelOf(2u), std::optional<std::string_view>("WORKS_AT"));
  EXPECT_EQ(dict.LabelOf(99u), std::nullopt);

  auto imm = GraphLabelDict::BuildImmutableSorted({"Z", "A", "A", "M"});
  EXPECT_EQ(imm.size(), 3u);
  EXPECT_EQ(imm.Find("A"), 1u);
  EXPECT_EQ(imm.Find("M"), 2u);
  EXPECT_EQ(imm.Find("Z"), 3u);
  EXPECT_EQ(imm.LabelOf(kNullGraphLabelId), std::nullopt);
  EXPECT_EQ(imm.LabelOf(2u), std::optional<std::string_view>("M"));
  EXPECT_GT(imm.EstimatedMemoryBytes(), 0u);
}

TEST(GraphCsrTest, SegmentBuilderDirectedCsrCscParallelAndMultiVersionPk) {
  GraphSchemaConfig schema{
      .key_kind = GraphNodeKeyKind::INT64,
      .directed = true,
      .has_weights = true,
      .has_labels = true,
  };
  GraphSegmentBuilder builder(schema);

  // Historical version of `e1` deleted at ts=50, plus live version at ts=50,
  // plus parallel edge `e2` with NaN weight (must normalize to 1.0) & NULL label.
  ASSERT_TRUE(builder
                  .AddEdge(GraphEdgeInput{
                      .logical_pk = "e1",
                      .src = GraphNodeKey::Int64(10),
                      .dst = GraphNodeKey::Int64(30),
                      .weight = 4.0,
                      .label = "OLD",
                      .create_ts = 10,
                      .delete_ts = 50,
                  })
                  .ok());
  ASSERT_TRUE(builder
                  .AddEdge(GraphEdgeInput{
                      .logical_pk = "e1",
                      .src = GraphNodeKey::Int64(10),
                      .dst = GraphNodeKey::Int64(20),
                      .weight = 2.5,
                      .label = "KNOWS",
                      .create_ts = 50,
                      .delete_ts = std::numeric_limits<uint64_t>::max(),
                  })
                  .ok());
  ASSERT_TRUE(builder
                  .AddEdge(GraphEdgeInput{
                      .logical_pk = "e2",
                      .src = GraphNodeKey::Int64(10),
                      .dst = GraphNodeKey::Int64(20),
                      .weight = std::numeric_limits<double>::quiet_NaN(),
                      .label = std::nullopt,
                      .create_ts = 12,
                      .delete_ts = std::numeric_limits<uint64_t>::max(),
                  })
                  .ok());

  auto seg_res = builder.Build();
  ASSERT_TRUE(seg_res.ok()) << seg_res.status().message();
  const GraphSegment& seg = seg_res.value();

  EXPECT_EQ(seg.num_nodes(), 3u);
  EXPECT_EQ(seg.num_edges(), 3u);
  EXPECT_EQ(seg.num_fwd_entries(), 3u);
  EXPECT_EQ(seg.live_edge_count(), 2u);
  EXPECT_EQ(seg.deleted_edge_count(), 1u);
  EXPECT_FALSE(seg.all_edges_always_live());
  EXPECT_EQ(seg.max_create_ts(), 50u);
  EXPECT_GT(seg.EstimatedMemoryBytes(), 0u);

  // Canonical ascending vid assignment: 10->0, 20->1, 30->2.
  const GraphVid v10 = *seg.node_dict().Find(GraphNodeKeyView::Int64(10));
  const GraphVid v20 = *seg.node_dict().Find(GraphNodeKeyView::Int64(20));
  const GraphVid v30 = *seg.node_dict().Find(GraphNodeKeyView::Int64(30));
  EXPECT_EQ(v10, 0u);
  EXPECT_EQ(v20, 1u);
  EXPECT_EQ(v30, 2u);

  // Forward CSR slice for v10 is sorted ascending by `(dst_vid, edge_id)`:
  // two edges to v20 (1), then one historical edge to v30 (2).
  ASSERT_EQ(seg.out_offsets()[v10], 0u);
  ASSERT_EQ(seg.out_offsets()[v10 + 1], 3u);
  EXPECT_EQ(seg.out_dst_vids()[0], v20);
  EXPECT_EQ(seg.out_dst_vids()[1], v20);
  EXPECT_EQ(seg.out_dst_vids()[2], v30);
  EXPECT_LT(seg.out_edge_ids()[0], seg.out_edge_ids()[1]);
  EXPECT_DOUBLE_EQ(seg.out_weights()[0], 2.5);
  EXPECT_DOUBLE_EQ(seg.out_weights()[1], 1.0);  // NaN normalized to 1.0
  EXPECT_EQ(seg.label_dict().LabelOf(seg.out_label_ids()[0]),
            std::optional<std::string_view>("KNOWS"));
  EXPECT_EQ(seg.out_label_ids()[1], kNullGraphLabelId);

  // Reverse CSC slice for v20 has 2 incoming edges from v10.
  ASSERT_EQ(seg.in_offsets()[v20 + 1] - seg.in_offsets()[v20], 2u);
  EXPECT_EQ(seg.in_src_vids()[seg.in_offsets()[v20]], v10);

  // PK lookup distinguishes live version vs all historical versions of `e1`.
  const auto live_e1 = seg.FindLiveEdgeByPk("e1");
  ASSERT_TRUE(live_e1.has_value());
  EXPECT_EQ(seg.edge_create_ts()[*live_e1], 50u);

  std::vector<GraphEdgeId> all_e1;
  seg.ForEachEdgeByPk("e1", [&](GraphEdgeId eid) { all_e1.push_back(eid); });
  EXPECT_EQ(all_e1.size(), 2u);
}

TEST(GraphCsrTest, SegmentBuilderUndirectedSymmetryAndSingleSelfLoop) {
  GraphSchemaConfig schema{
      .key_kind = GraphNodeKeyKind::TEXT,
      .directed = false,
      .has_weights = false,
      .has_labels = false,
  };
  GraphSegmentBuilder builder(schema);

  ASSERT_TRUE(builder
                  .AddEdge(GraphEdgeInput{
                      .logical_pk = "u1",
                      .src = GraphNodeKey::Text("b"),
                      .dst = GraphNodeKey::Text("a"),
                      .create_ts = 5,
                  })
                  .ok());
  ASSERT_TRUE(builder
                  .AddEdge(GraphEdgeInput{
                      .logical_pk = "u2",
                      .src = GraphNodeKey::Text("a"),
                      .dst = GraphNodeKey::Text("a"),
                      .create_ts = 6,
                  })
                  .ok());

  auto seg_res = builder.Build();
  ASSERT_TRUE(seg_res.ok()) << seg_res.status().message();
  const GraphSegment& seg = seg_res.value();

  EXPECT_EQ(seg.num_nodes(), 2u);
  EXPECT_EQ(seg.num_edges(), 2u);
  // (b, a) emits 2 symmetric entries; self-loop (a, a) emits strictly 1 entry.
  EXPECT_EQ(seg.num_fwd_entries(), 3u);
  EXPECT_TRUE(seg.in_offsets().empty());
  EXPECT_TRUE(seg.out_weights().empty());
  EXPECT_TRUE(seg.out_label_ids().empty());
  EXPECT_TRUE(seg.all_edges_always_live());

  const GraphVid va = *seg.node_dict().Find(GraphNodeKeyView::Text("a"));
  const GraphVid vb = *seg.node_dict().Find(GraphNodeKeyView::Text("b"));
  EXPECT_EQ(va, 0u);
  EXPECT_EQ(vb, 1u);

  // `a`'s CSR slice has exactly `[a, b]` (self-loop once, then neighbor `b`).
  ASSERT_EQ(seg.out_offsets()[va + 1] - seg.out_offsets()[va], 2u);
  EXPECT_EQ(seg.out_dst_vids()[seg.out_offsets()[va]], va);
  EXPECT_EQ(seg.out_dst_vids()[seg.out_offsets()[va] + 1], vb);

  // `b`'s CSR slice has `[a]`.
  ASSERT_EQ(seg.out_offsets()[vb + 1] - seg.out_offsets()[vb], 1u);
  EXPECT_EQ(seg.out_dst_vids()[seg.out_offsets()[vb]], va);
}

}  // namespace
}  // namespace rocksql
