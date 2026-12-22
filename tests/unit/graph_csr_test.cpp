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
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <thread>
#include <vector>

#include <xxhash.h>

#include "catalog/catalog.hpp"
#include "common/base/atomic_file.hpp"
#include "common/base/index_enums.hpp"
#include "common/obs/session_activity.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/graph_query_adapter.hpp"
#include "function/graph_query_provider.hpp"
#include "graph_index/graph_algorithms.hpp"
#include "graph_index/graph_delta_store.hpp"
#include "graph_index/graph_format.hpp"
#include "graph_index/graph_index.hpp"
#include "graph_index/graph_index_manager.hpp"
#include "graph_index/graph_node_dict.hpp"
#include "graph_index/graph_read_view.hpp"
#include "graph_index/graph_segment.hpp"
#include "graph_index/graph_types.hpp"
#include "runtime/memory_pool.hpp"
#include "storage/key_codec.hpp"
#include "storage/rocks_engine.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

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
  auto i_dict_res = GraphNodeDict::BuildImmutableSorted(
      GraphNodeKeyKind::INT64,
      {GraphNodeKey::Int64(30), GraphNodeKey::Int64(10),
       GraphNodeKey::Int64(20), GraphNodeKey::Int64(10)});
  ASSERT_TRUE(i_dict_res.ok());
  const GraphNodeDict& i_dict = i_dict_res.value();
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
  auto u_dict_res = GraphNodeDict::BuildImmutableSorted(
      GraphNodeKeyKind::UUID, {GraphNodeKey::Uuid(u2), GraphNodeKey::Uuid(u1)});
  ASSERT_TRUE(u_dict_res.ok());
  const GraphNodeDict& u_dict = u_dict_res.value();
  ASSERT_EQ(u_dict.size(), 2u);
  EXPECT_EQ(u_dict.Find(GraphNodeKeyView::Uuid(u1)), 0u);
  EXPECT_EQ(u_dict.Find(GraphNodeKeyView::Uuid(u2)), 1u);
  EXPECT_EQ(u_dict.Resolve(0u), GraphNodeKeyView::Uuid(u1));

  // Immutable sorted TEXT dictionary.
  auto t_dict_res = GraphNodeDict::BuildImmutableSorted(
      GraphNodeKeyKind::TEXT,
      {GraphNodeKey::Text("charlie"), GraphNodeKey::Text("alice"),
       GraphNodeKey::Text("bob")});
  ASSERT_TRUE(t_dict_res.ok());
  const GraphNodeDict& t_dict = t_dict_res.value();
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

  auto imm_res = GraphLabelDict::BuildImmutableSorted({"Z", "A", "A", "M"});
  ASSERT_TRUE(imm_res.ok());
  const GraphLabelDict& imm = imm_res.value();
  EXPECT_EQ(imm.size(), 3u);
  EXPECT_EQ(imm.Find("A"), 1u);
  EXPECT_EQ(imm.Find("M"), 2u);
  EXPECT_EQ(imm.Find("Z"), 3u);
  EXPECT_EQ(imm.LabelOf(kNullGraphLabelId), std::nullopt);
  EXPECT_EQ(imm.LabelOf(2u), std::optional<std::string_view>("M"));
  EXPECT_GT(imm.EstimatedMemoryBytes(), 0u);
}

TEST(GraphCsrTest, ZeroHashImmutableDictBinarySearchAndValidation) {
  // 1. Exercise branchless INT64 binary search across empty, 1, power-of-2,
  //    and non-power-of-2 sizes including signed boundary extremes.
  for (const uint32_t sz : {0u, 1u, 2u, 3u, 7u, 8u, 15u, 16u, 17u, 1024u}) {
    std::vector<int64_t> keys;
    keys.reserve(sz);
    for (uint32_t i = 0; i < sz; ++i) {
      if (i == 0u && sz >= 3u) {
        keys.push_back(std::numeric_limits<int64_t>::min());
      } else if (i + 1u == sz && sz >= 3u) {
        keys.push_back(std::numeric_limits<int64_t>::max());
      } else {
        keys.push_back(static_cast<int64_t>(i) * 10 - 500);
      }
    }

    auto res = GraphNodeDict::FromImmutableInt64(keys);
    ASSERT_TRUE(res.ok()) << res.status().message();
    const GraphNodeDict& dict = res.value();
    EXPECT_EQ(dict.size(), sz);

    for (uint32_t i = 0; i < sz; ++i) {
      EXPECT_EQ(dict.Find(GraphNodeKeyView::Int64(keys[i])), i);
      EXPECT_EQ(dict.Resolve(i), GraphNodeKeyView::Int64(keys[i]));
    }
    EXPECT_EQ(dict.Find(GraphNodeKeyView::Int64(-499)), std::nullopt);
    EXPECT_EQ(dict.Find(GraphNodeKeyView::Int64(99999999LL)), std::nullopt);

    // Zero forward hash map: footprint is strictly header + `sz * 8` bytes.
    EXPECT_LE(dict.EstimatedMemoryBytes(),
              sizeof(GraphNodeDict) + static_cast<uint64_t>(sz) * 8u + 64u);
  }

  // 2. UUID branchless binary search across misses before/between/after keys.
  const std::vector<PgUuid> uuids = {
      MakeTestUuid(0x00, 0x01), MakeTestUuid(0x10, 0x05),
      MakeTestUuid(0x7F, 0xFF), MakeTestUuid(0x80, 0x00),
      MakeTestUuid(0xFE, 0x10),
  };
  auto u_res = GraphNodeDict::FromImmutableUuid(uuids);
  ASSERT_TRUE(u_res.ok()) << u_res.status().message();
  const GraphNodeDict& u_dict = u_res.value();
  for (uint32_t i = 0; i < uuids.size(); ++i) {
    EXPECT_EQ(u_dict.Find(GraphNodeKeyView::Uuid(uuids[i])), i);
  }
  EXPECT_EQ(u_dict.Find(GraphNodeKeyView::Uuid(MakeTestUuid(0x00, 0x00))),
            std::nullopt);
  EXPECT_EQ(u_dict.Find(GraphNodeKeyView::Uuid(MakeTestUuid(0x40, 0x00))),
            std::nullopt);
  EXPECT_EQ(u_dict.Find(GraphNodeKeyView::Uuid(MakeTestUuid(0xFF, 0xFF))),
            std::nullopt);
  EXPECT_LE(u_dict.EstimatedMemoryBytes(),
            sizeof(GraphNodeDict) + uuids.size() * sizeof(PgUuid) + 64u);

  // 3. TEXT and Label immutable binary search (including empty string key).
  auto t_res = GraphNodeDict::BuildImmutableSorted(
      GraphNodeKeyKind::TEXT,
      {GraphNodeKey::Text("zeta"), GraphNodeKey::Text(""),
       GraphNodeKey::Text("alpha"), GraphNodeKey::Text("beta")});
  ASSERT_TRUE(t_res.ok());
  const GraphNodeDict& t_dict = t_res.value();
  EXPECT_EQ(t_dict.Find(GraphNodeKeyView::Text("")), 0u);
  EXPECT_EQ(t_dict.Find(GraphNodeKeyView::Text("alpha")), 1u);
  EXPECT_EQ(t_dict.Find(GraphNodeKeyView::Text("beta")), 2u);
  EXPECT_EQ(t_dict.Find(GraphNodeKeyView::Text("zeta")), 3u);
  EXPECT_EQ(t_dict.Find(GraphNodeKeyView::Text("gamma")), std::nullopt);

  // 4. Unsorted and duplicate keys are rejected cleanly in O(N).
  EXPECT_FALSE(GraphNodeDict::FromImmutableInt64({10, 5}).ok());
  EXPECT_FALSE(GraphNodeDict::FromImmutableInt64({10, 10}).ok());
  EXPECT_FALSE(GraphNodeDict::FromImmutableUuid(
                   {MakeTestUuid(0x20, 0x00), MakeTestUuid(0x10, 0x00)})
                   .ok());
  EXPECT_FALSE(GraphNodeDict::FromImmutableUuid(
                   {MakeTestUuid(0x10, 0x00), MakeTestUuid(0x10, 0x00)})
                   .ok());
  // TEXT: "b" then "a" (unsorted) and "a" then "a" (duplicate).
  EXPECT_FALSE(GraphNodeDict::FromImmutableText({0u, 1u, 2u}, {'b', 'a'}).ok());
  EXPECT_FALSE(GraphNodeDict::FromImmutableText({0u, 1u, 2u}, {'a', 'a'}).ok());
  EXPECT_FALSE(
      GraphLabelDict::FromImmutableText({0u, 1u, 2u}, {'b', 'a'}).ok());
  EXPECT_FALSE(
      GraphLabelDict::FromImmutableText({0u, 1u, 2u}, {'a', 'a'}).ok());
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
  EXPECT_EQ(seg.EdgeCreateTs(*live_e1), 50u);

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

TEST(GraphCsrTest, FormatRoundTripAllKeyKindsAndManifest) {
  namespace fs = std::filesystem;
  const fs::path tmp_dir =
      fs::temp_directory_path() / "rocksql_graph_format_roundtrip_test";
  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  fs::create_directories(tmp_dir, ec);

  // 1. INT64 directed weighted + labeled segment.
  {
    GraphSchemaConfig schema{GraphNodeKeyKind::INT64, true, true, true};
    GraphSegmentBuilder b(schema);
    ASSERT_TRUE(
        b.AddEdge({"p1", GraphNodeKey::Int64(10), GraphNodeKey::Int64(20), 3.25,
                   "FOLLOWS", 11, std::numeric_limits<uint64_t>::max()})
            .ok());
    ASSERT_TRUE(b.AddEdge({"p2", GraphNodeKey::Int64(20),
                           GraphNodeKey::Int64(10), -1.5, std::nullopt, 12, 99})
                    .ok());
    auto seg = b.Build();
    ASSERT_TRUE(seg.ok());

    const fs::path p = graph_format::SegmentFilePath(tmp_dir, 1);
    ASSERT_TRUE(graph_format::SaveSegmentToFile(p, seg.value(), 777, 100).ok());

    auto loaded = graph_format::LoadSegmentFromFile(p);
    ASSERT_TRUE(loaded.ok()) << loaded.status().message();
    EXPECT_EQ(loaded.value().artifact_id, 777u);
    EXPECT_EQ(loaded.value().applied_ts, 100u);
    const GraphSegment& s = loaded.value().segment;
    EXPECT_EQ(s.schema(), schema);
    EXPECT_EQ(s.num_nodes(), 2u);
    EXPECT_EQ(s.num_edges(), 2u);
    EXPECT_EQ(s.live_edge_count(), 1u);
    EXPECT_EQ(s.deleted_edge_count(), 1u);
    EXPECT_DOUBLE_EQ(s.out_weights()[0], 3.25);
    EXPECT_DOUBLE_EQ(s.out_weights()[1], -1.5);
    EXPECT_EQ(s.label_dict().LabelOf(s.out_label_ids()[0]),
              std::optional<std::string_view>("FOLLOWS"));
    EXPECT_EQ(s.out_label_ids()[1], kNullGraphLabelId);
    EXPECT_EQ(s.LogicalPkOf(0), "p1");
    EXPECT_EQ(s.EdgeDeleteTs(1), 99u);
  }

  // 2. UUID undirected unweighted + unlabeled segment.
  {
    GraphSchemaConfig schema{GraphNodeKeyKind::UUID, false, false, false};
    GraphSegmentBuilder b(schema);
    const PgUuid u1 = MakeTestUuid(0x10, 0x01);
    const PgUuid u2 = MakeTestUuid(0x20, 0x02);
    ASSERT_TRUE(
        b.AddEdge({"u1", GraphNodeKey::Uuid(u1), GraphNodeKey::Uuid(u2), 1.0,
                   std::nullopt, 5, std::numeric_limits<uint64_t>::max()})
            .ok());
    auto seg = b.Build();
    ASSERT_TRUE(seg.ok());

    const fs::path p = graph_format::SegmentFilePath(tmp_dir, 2);
    ASSERT_TRUE(graph_format::SaveSegmentToFile(p, seg.value(), 778, 50).ok());

    auto loaded = graph_format::LoadSegmentFromFile(p);
    ASSERT_TRUE(loaded.ok()) << loaded.status().message();
    const GraphSegment& s = loaded.value().segment;
    EXPECT_EQ(s.schema(), schema);
    EXPECT_EQ(s.num_nodes(), 2u);
    EXPECT_EQ(s.num_fwd_entries(), 2u);
    EXPECT_TRUE(s.in_offsets().empty());
    EXPECT_EQ(s.node_dict().Resolve(0), GraphNodeKeyView::Uuid(u1));
    EXPECT_EQ(s.node_dict().Resolve(1), GraphNodeKeyView::Uuid(u2));
  }

  // 3. TEXT directed + empty 0-node segment.
  {
    GraphSchemaConfig schema{GraphNodeKeyKind::TEXT, true, false, true};
    GraphSegmentBuilder b_empty(schema);
    auto empty_seg = b_empty.Build();
    ASSERT_TRUE(empty_seg.ok());

    const fs::path p_empty = graph_format::SegmentFilePath(tmp_dir, 3);
    ASSERT_TRUE(
        graph_format::SaveSegmentToFile(p_empty, empty_seg.value(), 779, 0)
            .ok());
    auto loaded_empty = graph_format::LoadSegmentFromFile(p_empty);
    ASSERT_TRUE(loaded_empty.ok()) << loaded_empty.status().message();
    EXPECT_EQ(loaded_empty.value().segment.num_nodes(), 0u);
    EXPECT_EQ(loaded_empty.value().segment.num_edges(), 0u);

    GraphSegmentBuilder b_txt(schema);
    ASSERT_TRUE(b_txt
                    .AddEdge({"t1", GraphNodeKey::Text("alice"),
                              GraphNodeKey::Text("bob"), 1.0, "MENTIONS", 7,
                              std::numeric_limits<uint64_t>::max()})
                    .ok());
    auto txt_seg = b_txt.Build();
    ASSERT_TRUE(txt_seg.ok());
    const fs::path p_txt = graph_format::SegmentFilePath(tmp_dir, 4);
    ASSERT_TRUE(
        graph_format::SaveSegmentToFile(p_txt, txt_seg.value(), 780, 7).ok());
    auto loaded_txt = graph_format::LoadSegmentFromFile(p_txt);
    ASSERT_TRUE(loaded_txt.ok()) << loaded_txt.status().message();
    EXPECT_EQ(loaded_txt.value().segment.node_dict().Resolve(0),
              GraphNodeKeyView::Text("alice"));
    EXPECT_EQ(loaded_txt.value().segment.node_dict().Resolve(1),
              GraphNodeKeyView::Text("bob"));
  }

  // 4. Manifest round-trip.
  GraphIndexManifest mf;
  mf.artifact_id = 42;
  mf.active_gen = 9;
  mf.applied_ts = 1000;
  mf.durable_applied_ts = 990;
  mf.min_visible_snapshot_ts = 500;
  mf.node_count = 123;
  mf.live_edge_count = 456;
  mf.deleted_edge_count = 7;
  mf.schema = GraphSchemaConfig{GraphNodeKeyKind::TEXT, true, true, true};
  ASSERT_TRUE(graph_format::SaveManifest(tmp_dir, mf).ok());
  auto loaded_mf = graph_format::LoadManifest(tmp_dir);
  ASSERT_TRUE(loaded_mf.ok()) << loaded_mf.status().message();
  EXPECT_EQ(loaded_mf.value(), mf);

  fs::remove_all(tmp_dir, ec);
}

TEST(GraphCsrTest, FormatRejectsCorruptionTruncationAndTamperedCounts) {
  namespace fs = std::filesystem;
  const fs::path tmp_dir =
      fs::temp_directory_path() / "rocksql_graph_format_corrupt_test";
  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  fs::create_directories(tmp_dir, ec);

  GraphSchemaConfig schema{GraphNodeKeyKind::INT64, true, true, false};
  GraphSegmentBuilder b(schema);
  ASSERT_TRUE(
      b.AddEdge({"e1", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 1.5,
                 std::nullopt, 1, std::numeric_limits<uint64_t>::max()})
          .ok());
  auto seg = b.Build();
  ASSERT_TRUE(seg.ok());

  const fs::path seg_path = graph_format::SegmentFilePath(tmp_dir, 1);
  ASSERT_TRUE(
      graph_format::SaveSegmentToFile(seg_path, seg.value(), 10, 20).ok());

  std::string raw;
  ASSERT_TRUE(atomic_file::ReadEntireFile(seg_path, &raw).ok());
  ASSERT_GT(raw.size(), graph_format::kSegmentHeaderBytes +
                            graph_format::kSegmentFooterBytes);

  // (a) Single bit-flip in payload.
  {
    std::string bad = raw;
    bad[graph_format::kSegmentHeaderBytes] ^= 0x01;
    const fs::path p = tmp_dir / "flip_payload.graph";
    ASSERT_TRUE(atomic_file::WriteFileAtomically(p, bad).ok());
    auto r = graph_format::LoadSegmentFromFile(p);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // (b) Single bit-flip in XXH3-64 trailer.
  {
    std::string bad = raw;
    bad.back() ^= 0x80;
    const fs::path p = tmp_dir / "flip_crc.graph";
    ASSERT_TRUE(atomic_file::WriteFileAtomically(p, bad).ok());
    auto r = graph_format::LoadSegmentFromFile(p);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // (c) Truncated file.
  {
    const fs::path p = tmp_dir / "truncated.graph";
    ASSERT_TRUE(atomic_file::WriteFileAtomically(p, raw.substr(0, 40)).ok());
    auto r = graph_format::LoadSegmentFromFile(p);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // (d) Tampered `num_nodes = 0xFFFFFFFF` with recomputed valid XXH3-64 trailer
  //     must fail bounds validation BEFORE allocating giant vectors.
  {
    std::string bad = raw;
    const uint32_t huge_nodes = 0xFFFFFFFFu;
    // `num_nodes` lives at payload offset 24 (after the 24-byte frame header).
    std::memcpy(bad.data() + sidecar_frame::kFrameHeaderBytes + 24u,
                &huge_nodes, sizeof(huge_nodes));
    const uint64_t new_hash =
        XXH3_64bits(bad.data(), bad.size() - graph_format::kSegmentFooterBytes);
    std::memcpy(bad.data() + bad.size() - graph_format::kSegmentFooterBytes,
                &new_hash, sizeof(new_hash));
    const fs::path p = tmp_dir / "tampered_count.graph";
    ASSERT_TRUE(atomic_file::WriteFileAtomically(p, bad).ok());
    auto r = graph_format::LoadSegmentFromFile(p);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // (e) Corrupted manifest.bin.
  {
    GraphIndexManifest mf;
    mf.artifact_id = 1;
    ASSERT_TRUE(graph_format::SaveManifest(tmp_dir, mf).ok());
    std::string mf_raw;
    ASSERT_TRUE(atomic_file::ReadEntireFile(
                    graph_format::ManifestFilePath(tmp_dir), &mf_raw)
                    .ok());
    mf_raw[12] ^= 0xFF;
    ASSERT_TRUE(atomic_file::WriteFileAtomically(
                    graph_format::ManifestFilePath(tmp_dir), mf_raw)
                    .ok());
    auto r = graph_format::LoadManifest(tmp_dir);
    ASSERT_FALSE(r.ok());
    EXPECT_EQ(r.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  fs::remove_all(tmp_dir, ec);
}

TEST(GraphCsrTest, DeltaStoreMultiVersionPutUpdateDeleteAndIdempotency) {
  GraphSchemaConfig schema{GraphNodeKeyKind::INT64, true, true, true};
  GraphSegmentBuilder builder(schema);
  ASSERT_TRUE(
      builder
          .AddEdge({"e1", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 1.0,
                    "A", 10, std::numeric_limits<uint64_t>::max()})
          .ok());
  auto seg_res = builder.Build();
  ASSERT_TRUE(seg_res.ok());
  const GraphSegment& base = seg_res.value();

  GraphDeltaStore delta(schema, &base);
  // UPDATE `e1` from (1->2) to (1->3) at ts=20.
  ASSERT_TRUE(delta
                  .ApplyPut("e1", 20, GraphNodeKeyView::Int64(1),
                            GraphNodeKeyView::Int64(3), 2.5, "B")
                  .ok());
  // Idempotent retry at ts=20 must be a no-op.
  ASSERT_TRUE(delta
                  .ApplyPut("e1", 20, GraphNodeKeyView::Int64(1),
                            GraphNodeKeyView::Int64(3), 2.5, "B")
                  .ok());
  // INSERT `e2` (3->4) introducing brand-new node 4 at ts=30, then DELETE at 40.
  ASSERT_TRUE(delta
                  .ApplyPut("e2", 30, GraphNodeKeyView::Int64(3),
                            GraphNodeKeyView::Int64(4), 4.0, std::nullopt)
                  .ok());
  ASSERT_TRUE(delta.ApplyDelete("e2", 40).ok());
  // Idempotent delete retry.
  ASSERT_TRUE(delta.ApplyDelete("e2", 40).ok());

  auto snap1 = delta.BuildSnapshot();
  auto snap2 = delta.BuildSnapshot();
  ASSERT_NE(snap1, nullptr);
  EXPECT_EQ(snap1.get(), snap2.get());  // Cached lock-free snapshot reuse!
  EXPECT_EQ(snap1->edges.size(), 2u);
  EXPECT_EQ(snap1->extra_nodes.size(), 2u);  // Nodes 3 and 4.
  EXPECT_GT(delta.EstimatedMemoryBytes(), 0u);

  auto tombs = delta.BuildTombstoneSnapshot();
  ASSERT_NE(tombs, nullptr);
  const auto base_e1 = base.FindLiveEdgeByPk("e1");
  ASSERT_TRUE(base_e1.has_value());
  ASSERT_TRUE(tombs->contains(*base_e1));
  EXPECT_EQ(tombs->at(*base_e1), 20u);

  // Verify delta edge MVCC intervals: e1=[20, INF), e2=[30, 40).
  bool saw_e1 = false;
  bool saw_e2 = false;
  for (const auto& e : snap1->edges) {
    if (e.logical_pk == "e1") {
      saw_e1 = true;
      EXPECT_EQ(e.create_ts, 20u);
      EXPECT_EQ(e.delete_ts, std::numeric_limits<uint64_t>::max());
    } else if (e.logical_pk == "e2") {
      saw_e2 = true;
      EXPECT_EQ(e.create_ts, 30u);
      EXPECT_EQ(e.delete_ts, 40u);
    }
  }
  EXPECT_TRUE(saw_e1);
  EXPECT_TRUE(saw_e2);
}

TEST(GraphCsrTest, CompactionPreservesActiveSnapshotHistoryAndPurgesOrphans) {
  GraphSchemaConfig schema{GraphNodeKeyKind::INT64, true, true, true};
  GraphSegmentBuilder builder(schema);
  ASSERT_TRUE(
      builder
          .AddEdge({"e1", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 1.0,
                    "OLD", 10, std::numeric_limits<uint64_t>::max()})
          .ok());
  auto seg_res = builder.Build();
  ASSERT_TRUE(seg_res.ok());
  const GraphSegment& base = seg_res.value();

  GraphDeltaStore delta(schema, &base);
  ASSERT_TRUE(delta
                  .ApplyPut("e1", 20, GraphNodeKeyView::Int64(1),
                            GraphNodeKeyView::Int64(3), 2.0, "NEW")
                  .ok());
  ASSERT_TRUE(delta
                  .ApplyPut("e2", 30, GraphNodeKeyView::Int64(3),
                            GraphNodeKeyView::Int64(4), 3.0, "TMP")
                  .ok());
  ASSERT_TRUE(delta.ApplyDelete("e2", 40).ok());

  auto tombs = delta.BuildTombstoneSnapshot();

  // (a) Active REPEATABLE READ snapshot at safe_gc_ts=15 retains old e1 [10,20)
  //     and deleted e2 [30,40), plus live e1 [20, INF).
  auto c_hist = CompactGraphSegment(base, tombs.get(), &delta,
                                    /*compact_ts=*/40, /*safe_gc_ts=*/15);
  ASSERT_TRUE(c_hist.ok()) << c_hist.status().message();
  EXPECT_EQ(c_hist.value().num_edges(), 3u);
  EXPECT_EQ(c_hist.value().live_edge_count(), 1u);
  EXPECT_EQ(c_hist.value().deleted_edge_count(), 2u);
  EXPECT_EQ(c_hist.value().num_nodes(), 4u);

  // (b) With safe_gc_ts=40, old e1 and deleted e2 are purged along with
  //     orphaned nodes 2 and 4 and unused labels "OLD" and "TMP".
  auto c_gc = CompactGraphSegment(base, tombs.get(), &delta,
                                  /*compact_ts=*/40, /*safe_gc_ts=*/40);
  ASSERT_TRUE(c_gc.ok()) << c_gc.status().message();
  EXPECT_EQ(c_gc.value().num_edges(), 1u);
  EXPECT_EQ(c_gc.value().live_edge_count(), 1u);
  EXPECT_EQ(c_gc.value().deleted_edge_count(), 0u);
  EXPECT_EQ(c_gc.value().num_nodes(), 2u);   // Only nodes 1 and 3 survive!
  EXPECT_EQ(c_gc.value().num_labels(), 1u);  // Only label "NEW" survives!
  EXPECT_EQ(c_gc.value().node_dict().Find(GraphNodeKeyView::Int64(2)),
            std::nullopt);
  EXPECT_EQ(c_gc.value().node_dict().Find(GraphNodeKeyView::Int64(4)),
            std::nullopt);

  // PruneAtOrBelow with a post-compact mutation (ts=50) preserves ts=50 cleanly.
  ASSERT_TRUE(delta
                  .ApplyPut("e3", 50, GraphNodeKeyView::Int64(3),
                            GraphNodeKeyView::Int64(9), 1.0, "POST")
                  .ok());
  delta.PruneAtOrBelow(40, &c_gc.value());
  auto post_snap = delta.BuildSnapshot();
  ASSERT_EQ(post_snap->edges.size(), 1u);
  EXPECT_EQ(post_snap->edges[0].logical_pk, "e3");
  EXPECT_EQ(post_snap->edges[0].create_ts, 50u);
}

TEST(GraphCsrTest, ReadViewMvccAndRyowVisibilityParity) {
  GraphSchemaConfig schema{GraphNodeKeyKind::TEXT, true, true, true};
  GraphSegmentBuilder builder(schema);
  ASSERT_TRUE(
      builder
          .AddEdge({"e1", GraphNodeKey::Text("a"), GraphNodeKey::Text("b"), 1.0,
                    "KNOWS", 10, std::numeric_limits<uint64_t>::max()})
          .ok());
  ASSERT_TRUE(
      builder
          .AddEdge({"e2", GraphNodeKey::Text("a"), GraphNodeKey::Text("c"), 2.0,
                    "LIKES", 10, std::numeric_limits<uint64_t>::max()})
          .ok());
  auto seg_res = builder.Build();
  ASSERT_TRUE(seg_res.ok());
  auto base = std::make_shared<GraphSegment>(std::move(seg_res.value()));

  GraphDeltaStore delta(schema, base.get());
  // At ts=20: UPDATE e1 (a->b) to (a->d, weight=3.0, label="WORKS").
  ASSERT_TRUE(delta
                  .ApplyPut("e1", 20, GraphNodeKeyView::Text("a"),
                            GraphNodeKeyView::Text("d"), 3.0, "WORKS")
                  .ok());
  // At ts=30: INSERT e3 (a->e, weight=4.0, label="KNOWS").
  ASSERT_TRUE(delta
                  .ApplyPut("e3", 30, GraphNodeKeyView::Text("a"),
                            GraphNodeKeyView::Text("e"), 4.0, "KNOWS")
                  .ok());

  auto delta_snap = delta.BuildSnapshot();
  auto tombs = delta.BuildTombstoneSnapshot();

  auto collect_out_names = [](const GraphReadView& view,
                              std::string_view src_name,
                              std::optional<std::string_view> lbl =
                                  std::nullopt) -> std::vector<std::string> {
    const auto u = view.LookupNode(GraphNodeKeyView::Text(src_name));
    if (!u.has_value()) {
      return {};
    }
    const auto filter = view.PrepareLabelFilter(lbl);
    std::vector<std::string> out;
    view.ForEachNeighbor(
        *u, GraphDirection::OUT, filter, [&](const GraphNeighborEdge& e) {
          out.emplace_back(view.ResolveNode(e.neighbor).as_text());
          return true;
        });
    std::sort(out.begin(), out.end());
    return out;
  };

  // Snapshot at ts=15 sees original base edges {b, c}.
  {
    GraphReadView v15(base, tombs, delta_snap, nullptr, /*read_ts=*/15);
    EXPECT_FALSE(v15.IsCleanDenseSegment());
    EXPECT_EQ(collect_out_names(v15, "a"),
              (std::vector<std::string>{"b", "c"}));
    EXPECT_EQ(collect_out_names(v15, "a", "KNOWS"),
              (std::vector<std::string>{"b"}));
    EXPECT_TRUE(v15.PrepareLabelFilter("NO_SUCH_LABEL").matches_nothing());
  }

  // Snapshot at ts=25 sees updated e1 (d) + base e2 (c).
  {
    GraphReadView v25(base, tombs, delta_snap, nullptr, /*read_ts=*/25);
    EXPECT_EQ(collect_out_names(v25, "a"),
              (std::vector<std::string>{"c", "d"}));
    EXPECT_EQ(collect_out_names(v25, "a", "WORKS"),
              (std::vector<std::string>{"d"}));
  }

  // Snapshot at ts=35 without RYOW sees {c, d, e}.
  {
    GraphReadView v35(base, tombs, delta_snap, nullptr, /*read_ts=*/35);
    EXPECT_EQ(collect_out_names(v35, "a"),
              (std::vector<std::string>{"c", "d", "e"}));
  }

  // Snapshot at ts=35 WITH RYOW: uncommitted DELETE of base `e2` (c),
  // uncommitted UPDATE of delta `e3` (a->e -> a->z), and uncommitted INSERT
  // introducing brand-new node `ryow_node`.
  {
    auto ryow = std::make_shared<GraphRyowOverlay>(schema, base.get(),
                                                   delta_snap.get());
    ryow->SuppressPk("e2");
    ryow->SuppressPk("e3");
    ASSERT_TRUE(ryow->AddUncommittedEdge("e3", GraphNodeKeyView::Text("a"),
                                         GraphNodeKeyView::Text("z"), 9.0,
                                         "RYOW_LBL")
                    .ok());
    ASSERT_TRUE(ryow->AddUncommittedEdge("e4", GraphNodeKeyView::Text("a"),
                                         GraphNodeKeyView::Text("ryow_node"),
                                         1.5, "KNOWS")
                    .ok());

    GraphReadView v_ryow(base, tombs, delta_snap, ryow, /*read_ts=*/35);
    EXPECT_EQ(collect_out_names(v_ryow, "a"),
              (std::vector<std::string>{"d", "ryow_node", "z"}));
    EXPECT_EQ(collect_out_names(v_ryow, "a", "RYOW_LBL"),
              (std::vector<std::string>{"z"}));
    EXPECT_EQ(collect_out_names(v_ryow, "a", "KNOWS"),
              (std::vector<std::string>{"ryow_node"}));
  }
}

TEST(GraphCsrTest, ReadViewDirectedBothSelfLoopDeduplicationAndCleanFastPath) {
  GraphSchemaConfig schema{GraphNodeKeyKind::INT64, true, false, false};
  GraphSegmentBuilder builder(schema);
  ASSERT_TRUE(
      builder
          .AddEdge({"s", GraphNodeKey::Int64(1), GraphNodeKey::Int64(1), 1.0,
                    std::nullopt, 5, std::numeric_limits<uint64_t>::max()})
          .ok());
  ASSERT_TRUE(
      builder
          .AddEdge({"o", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 1.0,
                    std::nullopt, 5, std::numeric_limits<uint64_t>::max()})
          .ok());
  ASSERT_TRUE(
      builder
          .AddEdge({"i", GraphNodeKey::Int64(2), GraphNodeKey::Int64(1), 1.0,
                    std::nullopt, 5, std::numeric_limits<uint64_t>::max()})
          .ok());
  auto seg_res = builder.Build();
  ASSERT_TRUE(seg_res.ok());
  auto base = std::make_shared<GraphSegment>(std::move(seg_res.value()));

  // Read at ts=10 >= max_create_ts=5 activates the clean dense CSR fast path.
  GraphReadView view(base, nullptr, nullptr, nullptr, /*read_ts=*/10);
  EXPECT_TRUE(view.IsCleanDenseSegment());

  const GraphVid v1 = *view.LookupNode(GraphNodeKeyView::Int64(1));
  const GraphVid v2 = *view.LookupNode(GraphNodeKeyView::Int64(2));

  const auto clean_out = view.TryGetCleanCsrSlice(v1, GraphDirection::OUT);
  ASSERT_EQ(clean_out.size(), 2u);
  EXPECT_EQ(clean_out[0], v1);
  EXPECT_EQ(clean_out[1], v2);

  const GraphLabelFilter no_filter = view.PrepareLabelFilter(std::nullopt);
  EXPECT_EQ(view.Degree(v1, GraphDirection::OUT, no_filter), 2u);
  EXPECT_EQ(view.Degree(v1, GraphDirection::IN, no_filter), 2u);
  // Directed `BOTH` must count self-loop (1->1) strictly ONCE: {1->1, 1->2, 2->1} = 3.
  EXPECT_EQ(view.Degree(v1, GraphDirection::BOTH, no_filter), 3u);

  // Read at ts=4 (< max_create_ts=5) disables the clean fast path and sees 0 edges.
  GraphReadView v_old(base, nullptr, nullptr, nullptr, /*read_ts=*/4);
  EXPECT_FALSE(v_old.IsCleanDenseSegment());
  EXPECT_EQ(v_old.Degree(v1, GraphDirection::OUT, no_filter), 0u);
}

TEST(GraphCsrTest, PruneAtOrBelowPreservesPostCompactDeleteBeforeReinsert) {
  // Regression for MVCC tombstone loss:
  //   base e1 [10, INF) -> ApplyDelete(28) -> ApplyPut(30, 1->9)
  //   -> Compact(compact_ts=25, safe_gc_ts=15) -> PruneAtOrBelow(25)
  // Snapshots at read_ts=27 see (1->2), [28, 30) see NOTHING (not zombie 1->2!),
  // and >=30 see (1->9).
  GraphSchemaConfig schema{GraphNodeKeyKind::INT64, true, false, false};
  GraphSegmentBuilder b(schema);
  ASSERT_TRUE(
      b.AddEdge({"e1", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 1.0,
                 std::nullopt, 10, std::numeric_limits<uint64_t>::max()})
          .ok());
  auto seg0 = b.Build();
  ASSERT_TRUE(seg0.ok());
  auto base0 = std::make_shared<GraphSegment>(std::move(seg0.value()));

  GraphDeltaStore delta(schema, base0.get());
  ASSERT_TRUE(delta.ApplyDelete("e1", 28).ok());
  ASSERT_TRUE(delta
                  .ApplyPut("e1", 30, GraphNodeKeyView::Int64(1),
                            GraphNodeKeyView::Int64(9), 1.0, std::nullopt)
                  .ok());

  auto tombs0 = delta.BuildTombstoneSnapshot();
  auto compacted =
      CompactGraphSegment(*base0, tombs0.get(), &delta, /*compact_ts=*/25,
                          /*safe_gc_ts=*/15);
  ASSERT_TRUE(compacted.ok()) << compacted.status().message();
  auto base1 = std::make_shared<GraphSegment>(std::move(compacted.value()));

  delta.PruneAtOrBelow(/*compact_ts=*/25, base1.get());
  auto snap1 = delta.BuildSnapshot();
  auto tombs1 = delta.BuildTombstoneSnapshot();

  auto out_neighbors_at = [&](uint64_t read_ts) -> std::vector<int64_t> {
    GraphReadView view(base1, tombs1, snap1, nullptr, read_ts);
    const auto u = view.LookupNode(GraphNodeKeyView::Int64(1));
    if (!u.has_value()) {
      return {};
    }
    const auto no_lbl = view.PrepareLabelFilter(std::nullopt);
    std::vector<int64_t> nbs;
    view.ForEachNeighbor(
        *u, GraphDirection::OUT, no_lbl, [&](const GraphNeighborEdge& e) {
          nbs.push_back(view.ResolveNode(e.neighbor).as_int64());
          return true;
        });
    return nbs;
  };

  EXPECT_EQ(out_neighbors_at(27), (std::vector<int64_t>{2}));
  EXPECT_TRUE(out_neighbors_at(28).empty());
  EXPECT_TRUE(out_neighbors_at(29).empty());
  EXPECT_EQ(out_neighbors_at(30), (std::vector<int64_t>{9}));

  // Also verify CompactGraphSegment clamps `safe_gc_ts > compact_ts` so passing
  // `UINT64_MAX` does NOT purge live edges.
  auto clamped =
      CompactGraphSegment(*base1, tombs1.get(), &delta, /*compact_ts=*/25,
                          /*safe_gc_ts=*/std::numeric_limits<uint64_t>::max());
  ASSERT_TRUE(clamped.ok());
  EXPECT_EQ(clamped.value().live_edge_count(), 1u);
}

TEST(GraphCsrTest, FromRawPartsAndFormatRejectStrictInvariants) {
  // 1. Duplicate live logical_pk rejected in FromRawParts / Builder.
  {
    GraphSchemaConfig schema{GraphNodeKeyKind::INT64, true, false, false};
    GraphSegmentBuilder b(schema);
    ASSERT_TRUE(
        b.AddEdge({"dup", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 1.0,
                   std::nullopt, 1, std::numeric_limits<uint64_t>::max()})
            .ok());
    ASSERT_TRUE(
        b.AddEdge({"dup", GraphNodeKey::Int64(2), GraphNodeKey::Int64(3), 1.0,
                   std::nullopt, 2, std::numeric_limits<uint64_t>::max()})
            .ok());
    auto res = b.Build();
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // 2. Mutable node_dict rejected by FromRawParts.
  {
    GraphSegmentRawParts parts;
    parts.schema =
        GraphSchemaConfig{GraphNodeKeyKind::INT64, true, false, false};
    parts.node_dict = GraphNodeDict(GraphNodeKeyKind::INT64, 0);  // mutable!
    parts.label_dict = GraphLabelDict();                          // mutable!
    parts.out_offsets = {0};
    parts.in_offsets = {0};
    parts.pk_offsets = {0};
    auto res = GraphSegment::FromRawParts(std::move(parts));
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // 3. Non-zero reserved header byte [17..23] rejected in LoadSegmentFromFile.
  {
    namespace fs = std::filesystem;
    const fs::path tmp_dir =
        fs::temp_directory_path() / "rocksql_graph_reserved_hdr_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);

    GraphSchemaConfig schema{GraphNodeKeyKind::INT64, true, false, false};
    GraphSegmentBuilder b(schema);
    ASSERT_TRUE(
        b.AddEdge({"e1", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 1.0,
                   std::nullopt, 1, std::numeric_limits<uint64_t>::max()})
            .ok());
    auto seg = b.Build();
    ASSERT_TRUE(seg.ok());
    const fs::path p = graph_format::SegmentFilePath(tmp_dir, 1);
    ASSERT_TRUE(graph_format::SaveSegmentToFile(p, seg.value(), 1, 1).ok());

    std::string raw;
    ASSERT_TRUE(atomic_file::ReadEntireFile(p, &raw).ok());
    raw[sidecar_frame::kFrameHeaderBytes + 4u] =
        0x01;  // Non-zero reserved payload byte (payload [1..8)).
    const uint64_t crc =
        XXH3_64bits(raw.data(), raw.size() - graph_format::kSegmentFooterBytes);
    std::memcpy(raw.data() + raw.size() - graph_format::kSegmentFooterBytes,
                &crc, sizeof(crc));
    ASSERT_TRUE(atomic_file::WriteFileAtomically(p, raw).ok());

    auto loaded = graph_format::LoadSegmentFromFile(p);
    ASSERT_FALSE(loaded.ok());
    EXPECT_EQ(loaded.status().sql_state(), SqlState::INTERNAL_ERROR);
    fs::remove_all(tmp_dir, ec);
  }
}

TEST(GraphCsrTest, FormatV2CompactMvccSortedPkAndVersionRejection) {
  namespace fs = std::filesystem;
  const fs::path tmp_dir =
      fs::temp_directory_path() / "rocksql_graph_format_v2_compact_test";
  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  fs::create_directories(tmp_dir, ec);

  const GraphSchemaConfig schema{GraphNodeKeyKind::INT64, true, false, false};

  // 1. Both `edge_create_ts` and `edge_delete_ts` elided on snapshot-frozen
  //    all-live segment, with unsorted builder PK inputs sorted canonically.
  uint64_t compact_disk_bytes = 0;
  uint64_t compact_ram_bytes = 0;
  fs::path compact_path = graph_format::SegmentFilePath(tmp_dir, 1);
  {
    GraphSegmentBuilder b(schema);
    // Insert edges in reverse PK order with distinct timestamps <= 100.
    for (int i = 200; i >= 1; --i) {
      ASSERT_TRUE(
          b.AddEdge({fmt::format("pk_{:04d}", i), GraphNodeKey::Int64(i),
                     GraphNodeKey::Int64((i % 200) + 1), 1.0, std::nullopt,
                     static_cast<uint64_t>(i % 100) + 1u,
                     std::numeric_limits<uint64_t>::max()})
              .ok());
    }
    auto seg_res =
        b.Build(GraphSegmentBuildOptions{.freeze_create_ts_at = 100u});
    ASSERT_TRUE(seg_res.ok()) << seg_res.status().message();
    const GraphSegment& seg = seg_res.value();

    EXPECT_TRUE(seg.omit_create_ts());
    EXPECT_TRUE(seg.omit_delete_ts());
    EXPECT_EQ(seg.uniform_create_ts(), 100u);
    EXPECT_EQ(seg.max_create_ts(), 100u);
    EXPECT_TRUE(seg.edge_create_ts().empty());
    EXPECT_TRUE(seg.edge_delete_ts().empty());
    EXPECT_EQ(seg.num_edges(), 200u);
    EXPECT_EQ(seg.live_edge_count(), 200u);
    EXPECT_EQ(seg.deleted_edge_count(), 0u);
    EXPECT_EQ(seg.LogicalPkOf(0u), "pk_0001");
    EXPECT_EQ(seg.LogicalPkOf(199u), "pk_0200");
    EXPECT_EQ(seg.FindLiveEdgeByPk("pk_0001"), 0u);
    EXPECT_EQ(seg.FindLiveEdgeByPk("pk_0123"), 122u);
    EXPECT_EQ(seg.FindLiveEdgeByPk("pk_0200"), 199u);
    EXPECT_EQ(seg.FindLiveEdgeByPk("pk_9999"), std::nullopt);

    ASSERT_TRUE(
        graph_format::SaveSegmentToFile(compact_path, seg, 42, 100).ok());
    compact_disk_bytes = fs::file_size(compact_path);
    compact_ram_bytes = seg.EstimatedMemoryBytes();

    auto loaded_res = graph_format::LoadSegmentFromFile(compact_path);
    ASSERT_TRUE(loaded_res.ok()) << loaded_res.status().message();
    const GraphSegment& loaded = loaded_res.value().segment;
    EXPECT_TRUE(loaded.omit_create_ts());
    EXPECT_TRUE(loaded.omit_delete_ts());
    EXPECT_EQ(loaded.uniform_create_ts(), 100u);
    EXPECT_EQ(loaded.EdgeCreateTs(0u), 100u);
    EXPECT_EQ(loaded.EdgeDeleteTs(0u), std::numeric_limits<uint64_t>::max());
    EXPECT_EQ(loaded.FindLiveEdgeByPk("pk_0042"), 41u);
  }

  // 2. Same 200 edges with distinct `create_ts` and 1 historical tombstone
  //    retains BOTH MVCC arrays and occupies >= 200*16 - 8 more bytes on disk.
  {
    GraphSegmentBuilder b(schema);
    for (int i = 1; i <= 200; ++i) {
      const uint64_t dts =
          (i == 1) ? 50u : std::numeric_limits<uint64_t>::max();
      ASSERT_TRUE(
          b.AddEdge({fmt::format("pk_{:04d}", i), GraphNodeKey::Int64(i),
                     GraphNodeKey::Int64((i % 200) + 1), 1.0, std::nullopt,
                     static_cast<uint64_t>(i), dts})
              .ok());
    }
    auto seg_res = b.Build();
    ASSERT_TRUE(seg_res.ok()) << seg_res.status().message();
    const GraphSegment& seg = seg_res.value();
    EXPECT_FALSE(seg.omit_create_ts());
    EXPECT_FALSE(seg.omit_delete_ts());
    EXPECT_EQ(seg.EdgeCreateTs(0u), 1u);
    EXPECT_EQ(seg.EdgeDeleteTs(0u), 50u);
    EXPECT_EQ(seg.EdgeDeleteTs(1u), std::numeric_limits<uint64_t>::max());
    EXPECT_EQ(seg.FindLiveEdgeByPk("pk_0001"), std::nullopt);
    EXPECT_EQ(seg.FindLiveEdgeByPk("pk_0002"), 1u);

    const fs::path full_path = graph_format::SegmentFilePath(tmp_dir, 2);
    ASSERT_TRUE(graph_format::SaveSegmentToFile(full_path, seg, 42, 200).ok());
    const uint64_t full_disk_bytes = fs::file_size(full_path);
    EXPECT_EQ(full_disk_bytes - compact_disk_bytes, 200u * 16u - 8u);
    EXPECT_GT(seg.EstimatedMemoryBytes(), compact_ram_bytes);

    auto loaded_res = graph_format::LoadSegmentFromFile(full_path);
    ASSERT_TRUE(loaded_res.ok()) << loaded_res.status().message();
    EXPECT_EQ(loaded_res.value().segment.EdgeCreateTs(99u), 100u);
    EXPECT_EQ(loaded_res.value().segment.EdgeDeleteTs(0u), 50u);
  }

  // 3. Delete-only elision (all live, distinct create_ts without freeze).
  {
    GraphSegmentBuilder b(schema);
    ASSERT_TRUE(
        b.AddEdge({"a", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 1.0,
                   std::nullopt, 10u, std::numeric_limits<uint64_t>::max()})
            .ok());
    ASSERT_TRUE(
        b.AddEdge({"b", GraphNodeKey::Int64(2), GraphNodeKey::Int64(3), 1.0,
                   std::nullopt, 20u, std::numeric_limits<uint64_t>::max()})
            .ok());
    auto seg_res = b.Build();
    ASSERT_TRUE(seg_res.ok());
    const GraphSegment& seg = seg_res.value();
    EXPECT_FALSE(seg.omit_create_ts());
    EXPECT_TRUE(seg.omit_delete_ts());

    const fs::path p = graph_format::SegmentFilePath(tmp_dir, 3);
    ASSERT_TRUE(graph_format::SaveSegmentToFile(p, seg, 42, 20).ok());
    auto loaded_res = graph_format::LoadSegmentFromFile(p);
    ASSERT_TRUE(loaded_res.ok()) << loaded_res.status().message();
    EXPECT_FALSE(loaded_res.value().segment.omit_create_ts());
    EXPECT_TRUE(loaded_res.value().segment.omit_delete_ts());
    EXPECT_EQ(loaded_res.value().segment.EdgeCreateTs(0u), 10u);
    EXPECT_EQ(loaded_res.value().segment.EdgeCreateTs(1u), 20u);
  }

  // 4. Reject version 1 (legacy), version 3 (future), and unknown flag bit 5.
  {
    std::string raw;
    ASSERT_TRUE(atomic_file::ReadEntireFile(compact_path, &raw).ok());

    auto rewrite_and_expect_reject = [&](size_t off, uint32_t val,
                                         const char* fname) {
      std::string bad = raw;
      std::memcpy(bad.data() + off, &val, sizeof(val));
      const uint64_t crc = XXH3_64bits(
          bad.data(), bad.size() - graph_format::kSegmentFooterBytes);
      std::memcpy(bad.data() + bad.size() - graph_format::kSegmentFooterBytes,
                  &crc, sizeof(crc));
      const fs::path bp = tmp_dir / fname;
      ASSERT_TRUE(atomic_file::WriteFileAtomically(bp, bad).ok());
      auto r = graph_format::LoadSegmentFromFile(bp);
      ASSERT_FALSE(r.ok()) << fname;
      EXPECT_EQ(r.status().sql_state(), SqlState::INTERNAL_ERROR);
    };

    rewrite_and_expect_reject(8u, 1u, "legacy_v1.graph");
    rewrite_and_expect_reject(8u, 3u, "future_v3.graph");
    uint32_t cur_flags = 0;
    std::memcpy(&cur_flags, raw.data() + 12u, sizeof(cur_flags));
    rewrite_and_expect_reject(12u, cur_flags | (1u << 5), "unknown_flag.graph");
  }

  // 5. FromRawParts rejects unsorted PKs and non-zero uniform_create_ts on
  //    empty segment.
  {
    GraphSegmentRawParts parts;
    parts.schema = schema;
    auto nd = GraphNodeDict::FromImmutableInt64({1, 2});
    ASSERT_TRUE(nd.ok());
    auto ld = GraphLabelDict::BuildImmutableSorted({});
    ASSERT_TRUE(ld.ok());
    parts.node_dict = std::move(nd.value());
    parts.label_dict = std::move(ld.value());
    parts.out_offsets = {0, 2, 2};
    parts.out_dst_vids = {1, 1};
    parts.out_edge_ids = {0, 1};
    parts.in_offsets = {0, 0, 2};
    parts.in_src_vids = {0, 0};
    parts.in_edge_ids = {0, 1};
    parts.omit_create_ts = true;
    parts.uniform_create_ts = 10u;
    parts.omit_delete_ts = true;
    parts.pk_offsets = {0u, 1u, 2u};
    parts.pk_arena = {'z', 'a'};  // Unsorted!
    EXPECT_FALSE(GraphSegment::FromRawParts(std::move(parts)).ok());
  }
  {
    GraphSegmentRawParts empty_bad;
    empty_bad.schema = schema;
    auto nd = GraphNodeDict::FromImmutableInt64({});
    ASSERT_TRUE(nd.ok());
    auto ld = GraphLabelDict::BuildImmutableSorted({});
    ASSERT_TRUE(ld.ok());
    empty_bad.node_dict = std::move(nd.value());
    empty_bad.label_dict = std::move(ld.value());
    empty_bad.out_offsets = {0};
    empty_bad.in_offsets = {0};
    empty_bad.omit_create_ts = true;
    empty_bad.uniform_create_ts = 99u;  // Invalid on 0-edge segment!
    empty_bad.omit_delete_ts = true;
    empty_bad.pk_offsets = {0u};
    EXPECT_FALSE(GraphSegment::FromRawParts(std::move(empty_bad)).ok());
  }

  // 6. Compaction with active snapshot keeps MVCC columns; GC-clean compaction
  //    with `min_visible_snapshot_ts == compact_ts` elides BOTH arrays.
  {
    GraphSegmentBuilder b(schema);
    ASSERT_TRUE(
        b.AddEdge({"e1", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 1.0,
                   std::nullopt, 10u, std::numeric_limits<uint64_t>::max()})
            .ok());
    auto base_res = b.Build();
    ASSERT_TRUE(base_res.ok());
    const GraphSegment& base = base_res.value();

    GraphDeltaStore delta(schema, &base);
    ASSERT_TRUE(delta
                    .ApplyPut("e2", 30u, GraphNodeKeyView::Int64(2),
                              GraphNodeKeyView::Int64(3), 1.0, std::nullopt)
                    .ok());
    ASSERT_TRUE(delta.ApplyDelete("e1", 25u).ok());
    auto tombs = delta.BuildTombstoneSnapshot();

    auto c_hist = CompactGraphSegment(base, tombs.get(), &delta,
                                      /*compact_ts=*/40u, /*safe_gc_ts=*/15u,
                                      /*min_visible_snapshot_ts=*/15u);
    ASSERT_TRUE(c_hist.ok());
    EXPECT_FALSE(c_hist.value().omit_create_ts());
    EXPECT_FALSE(c_hist.value().omit_delete_ts());

    auto c_clean = CompactGraphSegment(base, tombs.get(), &delta,
                                       /*compact_ts=*/40u, /*safe_gc_ts=*/40u,
                                       /*min_visible_snapshot_ts=*/40u);
    ASSERT_TRUE(c_clean.ok());
    EXPECT_TRUE(c_clean.value().omit_create_ts());
    EXPECT_TRUE(c_clean.value().omit_delete_ts());
    EXPECT_EQ(c_clean.value().uniform_create_ts(), 30u);
    EXPECT_LT(c_clean.value().EstimatedMemoryBytes(),
              c_hist.value().EstimatedMemoryBytes());
  }

  fs::remove_all(tmp_dir, ec);
}

TEST(GraphCsrTest, GraphIndexLifecycleEvictionCompactionAndRowDecoder) {
  namespace fs = std::filesystem;
  const fs::path tmp_dir =
      fs::temp_directory_path() / "rocksql_graph_index_runtime_unit_test";
  std::error_code ec;
  fs::remove_all(tmp_dir, ec);
  fs::create_directories(tmp_dir, ec);

  // 1. Build a table schema with INT4 src, INT8 dst, NUMERIC weight, TEXT label.
  TableCatalogEntry tbl;
  tbl.table_id = 42;
  tbl.schema_name = "public";
  tbl.table_name = "edges";
  tbl.schema_version = 1;
  tbl.columns = {
      ColumnDef{10, "src", LogicalType{TypeId::INT4}, true},
      ColumnDef{11, "dst", LogicalType{TypeId::INT8}, true},
      ColumnDef{12, "w", LogicalType::Numeric(10, 2), true},
      ColumnDef{13, "lbl", LogicalType{TypeId::TEXT}, true},
  };
  tbl.pk_col_indices = {0, 1};

  GraphIndexSpec spec(GraphNodeKeyKind::INT64, /*directed=*/true,
                      /*weight_col_id=*/12u, /*label_col_id=*/13u, "w", "lbl");
  IndexCatalogEntry idx_entry(
      100, 42, "public", "idx_edges_g", false,
      {IndexColumnDef{0, false}, IndexColumnDef{1, false}}, /*created_ts=*/1,
      /*constraint=*/false, IndexAccessMethod::GRAPH, /*artifact_id=*/777,
      std::make_shared<GraphIndexSpec>(spec));

  auto dec_res = GraphEdgeRowDecoder::Create(tbl, idx_entry, spec);
  ASSERT_TRUE(dec_res.ok()) << dec_res.status().message();
  const GraphEdgeRowDecoder decoder = std::move(dec_res).value();

  auto encode_row = [&](const Value& s, const Value& d, const Value& w,
                        const Value& l) {
    const std::vector<Value> vals = {s, d, w, l};
    return RowCodec::EncodeLiveRow(tbl.schema_version, vals);
  };

  // Row with NUMERIC weight and TEXT label.
  {
    const std::string raw = encode_row(
        Value::MakeInt4(1), Value::MakeInt8(2),
        Value::ParseFromText(LogicalType::Numeric(10, 2), "3.25").value(),
        Value::MakeText("follows"));
    auto edge = decoder.DecodeRow(tbl, raw);
    ASSERT_TRUE(edge.ok()) << edge.status().message();
    ASSERT_TRUE(edge.value().has_value());
    EXPECT_EQ(edge.value()->src, GraphNodeKey::Int64(1));
    EXPECT_EQ(edge.value()->dst, GraphNodeKey::Int64(2));
    EXPECT_DOUBLE_EQ(edge.value()->weight, 3.25);
    ASSERT_TRUE(edge.value()->label.has_value());
    EXPECT_EQ(*edge.value()->label, "follows");
  }

  // Row with NULL weight -> normalized to 1.0, NULL label -> std::nullopt.
  {
    const std::string raw = encode_row(Value::MakeInt4(2), Value::MakeInt8(3),
                                       Value::Null(LogicalType::Numeric(10, 2)),
                                       Value::Null(TypeId::TEXT));
    auto edge = decoder.DecodeRow(tbl, raw);
    ASSERT_TRUE(edge.ok());
    ASSERT_TRUE(edge.value().has_value());
    EXPECT_DOUBLE_EQ(edge.value()->weight, 1.0);
    EXPECT_FALSE(edge.value()->label.has_value());
  }

  // Row with NULL src or dst -> skipped (`std::nullopt`).
  {
    const std::string raw = encode_row(
        Value::Null(TypeId::INT4), Value::MakeInt8(3),
        Value::Null(LogicalType::Numeric(10, 2)), Value::Null(TypeId::TEXT));
    auto edge = decoder.DecodeRow(tbl, raw);
    ASSERT_TRUE(edge.ok());
    EXPECT_FALSE(edge.value().has_value());
  }

  // 2. Construct `GraphIndex` with initial segment gen=1 on disk + memory pool.
  RootMemoryPool pool(64ULL * 1024ULL * 1024ULL);
  pool.SetGraphIndexMemoryBudget(32ULL * 1024ULL * 1024ULL);

  GraphSchemaConfig schema{GraphNodeKeyKind::INT64, true, true, true};
  GraphSegmentBuilder builder(schema);
  ASSERT_TRUE(
      builder
          .AddEdge({"pk1", GraphNodeKey::Int64(1), GraphNodeKey::Int64(2), 2.5,
                    "follows", 10, std::numeric_limits<uint64_t>::max()})
          .ok());
  auto init_seg = std::make_shared<const GraphSegment>(builder.Build().value());
  ASSERT_TRUE(graph_format::SaveSegmentToFile(
                  graph_format::SegmentFilePath(tmp_dir, 1), *init_seg, 777, 10)
                  .ok());
  const uint64_t init_bytes = init_seg->EstimatedMemoryBytes();
  ASSERT_TRUE(pool.ReserveGraphIndex(init_bytes));

  GraphIndex gidx(std::make_shared<const TableCatalogEntry>(tbl), idx_entry,
                  spec, decoder, tmp_dir, &pool, init_seg,
                  /*initial_durable_applied_ts=*/10, /*initial_visible_ts=*/10,
                  /*initial_gen=*/1, init_bytes, /*initial_delta_bytes=*/0,
                  ChangeStream::Subscription{},
                  /*initial_min_visible_snapshot_ts=*/0);
  EXPECT_EQ(pool.GraphIndexBytes(), gidx.tracked_bytes());
  EXPECT_EQ(gidx.state(), SidecarResidencyState::READY);

  // 3. Multi-event batch atomicity: `ApplySingleEvent` must NOT advance
  //    `visible_ts` until `AdvanceVisibleTs` is called.
  ChangeEvent ev_put;
  ev_put.table_id = 42;
  ev_put.commit_ts = 20;
  ev_put.op = ChangeOp::PUT;
  ev_put.logical_pk = "pk2";
  ev_put.row_payload = encode_row(
      Value::MakeInt4(2), Value::MakeInt8(3),
      Value::ParseFromText(LogicalType::Numeric(10, 2), "4.50").value(),
      Value::MakeText("likes"));
  ASSERT_TRUE(gidx.ApplySingleEvent(ev_put).ok());
  EXPECT_EQ(gidx.visible_ts(), 10u);

  ChangeEvent ev_del;
  ev_del.table_id = 42;
  ev_del.commit_ts = 20;
  ev_del.op = ChangeOp::DELETE;
  ev_del.logical_pk = "pk1";
  ASSERT_TRUE(gidx.ApplySingleEvent(ev_del).ok());
  EXPECT_EQ(gidx.visible_ts(), 10u);

  // Publish batch atomically at ts=20.
  gidx.AdvanceVisibleTs(20);
  EXPECT_EQ(gidx.visible_ts(), 20u);
  EXPECT_EQ(pool.GraphIndexBytes(), gidx.tracked_bytes());

  // Pin read view at ts=15 (sees pk1, not pk2) vs ts=20 (sees pk2, not pk1).
  {
    auto v15 = gidx.PinReadView(15);
    ASSERT_TRUE(v15.has_value());
    auto u1 = v15->LookupNode(GraphNodeKeyView::Int64(1));
    ASSERT_TRUE(u1.has_value());
    EXPECT_EQ(v15->Degree(*u1, GraphDirection::OUT, GraphLabelFilter{}), 1u);

    auto v20 = gidx.PinReadView(20);
    ASSERT_TRUE(v20.has_value());
    auto u1_20 = v20->LookupNode(GraphNodeKeyView::Int64(1));
    if (u1_20.has_value()) {
      EXPECT_EQ(v20->Degree(*u1_20, GraphDirection::OUT, GraphLabelFilter{}),
                0u);
    }
    auto u2_20 = v20->LookupNode(GraphNodeKeyView::Int64(2));
    ASSERT_TRUE(u2_20.has_value());
    EXPECT_EQ(v20->Degree(*u2_20, GraphDirection::OUT, GraphLabelFilter{}), 1u);
  }

  // 4. `CompactAndCheckpoint` persists `seg_2.graph` + `manifest.bin` and
  //    unlinks `seg_1.graph`.
  ASSERT_TRUE(
      gidx.CompactAndCheckpoint(/*safe_gc_ts=*/20, /*force=*/true).ok());
  EXPECT_EQ(gidx.active_gen(), 2u);
  EXPECT_EQ(gidx.durable_applied_ts(), 20u);
  EXPECT_TRUE(fs::exists(graph_format::SegmentFilePath(tmp_dir, 2)));
  EXPECT_TRUE(fs::exists(graph_format::ManifestFilePath(tmp_dir)));
  EXPECT_FALSE(fs::exists(graph_format::SegmentFilePath(tmp_dir, 1)));
  EXPECT_EQ(pool.GraphIndexBytes(), gidx.tracked_bytes());

  // 5. Epoch-guarded eviction: stale epoch fails, matching epoch evicts & frees.
  const uint64_t cur_epoch = gidx.residency_epoch();
  EXPECT_FALSE(gidx.TryEvictFromMemory(cur_epoch + 99));
  EXPECT_EQ(gidx.state(), SidecarResidencyState::READY);
  EXPECT_TRUE(gidx.TryEvictFromMemory(cur_epoch));
  EXPECT_EQ(gidx.state(), SidecarResidencyState::EVICTED);
  EXPECT_EQ(gidx.tracked_bytes(), 0u);
  EXPECT_EQ(pool.GraphIndexBytes(), 0u);
  EXPECT_FALSE(gidx.PinReadView(20).has_value());

  const GraphIndexTelemetryRow trow = gidx.GetTelemetryRow(25);
  EXPECT_EQ(trow.index_id, 100u);
  EXPECT_EQ(trow.state, "EVICTED");
  EXPECT_EQ(trow.key_type, "bigint");
  EXPECT_EQ(trow.evict_count, 1u);
  EXPECT_EQ(trow.resident_bytes, 0u);
  EXPECT_EQ(trow.lag_ts, 5u);

  // 6. `MarkDroppingAndClose` leaves zero leaked bytes.
  gidx.MarkDroppingAndClose();
  EXPECT_TRUE(gidx.is_dropping());
  EXPECT_EQ(pool.GraphIndexBytes(), 0u);
  fs::remove_all(tmp_dir, ec);
}

TEST(GraphCsrTest, GraphIndexManagerPathConfigAndEmptyLifecycle) {
  GraphIndexManagerConfig cfg;
  cfg.delta_merge_threshold = 1024;
  cfg.compaction_delete_ratio_threshold = 0.25;

  GraphIndexManager mgr(/*storage=*/nullptr, /*txn_mgr=*/nullptr,
                        /*catalog=*/nullptr, /*memory_pool=*/nullptr,
                        /*scheduler=*/nullptr, cfg);
  EXPECT_EQ(mgr.kind(), SidecarKind::GRAPH_INDEX);
  EXPECT_EQ(mgr.ActiveCount(), 0u);
  EXPECT_EQ(mgr.MinDurableAppliedTs(), std::numeric_limits<uint64_t>::max());
  EXPECT_TRUE(mgr.GetTelemetryRows().empty());
  EXPECT_TRUE(mgr.RecoverOnOpen().ok());
  EXPECT_TRUE(mgr.FlushAll().ok());
  EXPECT_TRUE(
      mgr.CompactEligible(/*safe_gc_ts=*/0, /*schedule_async=*/false).ok());
  EXPECT_EQ(mgr.GetIndex(1), nullptr);
  mgr.Stop();
}

TEST(GraphCsrTest, GraphEdgeRowDecoderProjectedValuesAndProviderHeaderSeam) {
  // Verify `GraphTableFuncBindData` & `GraphProviderCacheStats` live cleanly
  // in `src/function/graph_query_provider.hpp` with zero `execution/` deps.
  GraphTableFuncBindData bind_data;
  bind_data.table_id = 7;
  bind_data.index_id = 42;
  bind_data.artifact_id = 9;
  bind_data.schema_name = "public";
  bind_data.index_name = "idx_edges";
  bind_data.key_kind = GraphNodeKeyKind::INT64;
  bind_data.directed = true;
  bind_data.has_weights = true;
  bind_data.has_labels = true;
  EXPECT_EQ(bind_data.index_id, 42u);

  const GraphProviderCacheStats zero_stats{};
  EXPECT_EQ(zero_stats.cache_hits, 0u);
  EXPECT_EQ(zero_stats.cache_misses, 0u);
  EXPECT_EQ(zero_stats.ephemeral_fallbacks, 0u);

  // Build a table whose immutable `col_id`s are shifted relative to physical
  // slots (simulating an O(1) `ALTER TABLE DROP COLUMN` of a leading column).
  TableCatalogEntry tbl;
  tbl.table_id = 7;
  tbl.schema_name = "public";
  tbl.table_name = "edges";
  tbl.schema_version = 2;
  tbl.columns = {
      ColumnDef{1, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{3, "src", LogicalType{TypeId::INT8}, true},
      ColumnDef{4, "dst", LogicalType{TypeId::INT4}, true},
      ColumnDef{5, "w", LogicalType{TypeId::FLOAT8}, true},
      ColumnDef{6, "lbl", LogicalType{TypeId::TEXT}, true},
  };

  auto spec = std::make_shared<GraphIndexSpec>(
      GraphNodeKeyKind::INT64, /*directed=*/true, /*weight_col_id=*/5u,
      /*label_col_id=*/6u, "w", "lbl");

  IndexCatalogEntry idx_entry(
      42, 7, "public", "idx_edges", /*unique=*/false,
      {IndexColumnDef{1, false}, IndexColumnDef{2, false}},
      /*created_ts=*/1, /*constraint=*/false, IndexAccessMethod::GRAPH,
      /*artifact_id=*/9, spec);

  auto dec_res = GraphEdgeRowDecoder::Create(tbl, idx_entry, *spec);
  ASSERT_TRUE(dec_res.ok()) << dec_res.status().message();
  const GraphEdgeRowDecoder& dec = dec_res.value();

  EXPECT_EQ(dec.full_schema().size(), 5u);
  EXPECT_EQ(dec.projected_col_indices().size(), 4u);

  // 1. Valid weighted + labeled edge (`INT4` dst widens to `INT64`).
  std::vector<Value> row1 = {Value::MakeInt8(10), Value::MakeInt4(20),
                             Value::MakeFloat8(3.25), Value::MakeText("knows")};
  auto e1 = dec.DecodeProjectedValues(row1);
  ASSERT_TRUE(e1.ok()) << e1.status().message();
  ASSERT_TRUE(e1.value().has_value());
  EXPECT_EQ(e1.value()->src, GraphNodeKey::Int64(10));
  EXPECT_EQ(e1.value()->dst, GraphNodeKey::Int64(20));
  EXPECT_DOUBLE_EQ(e1.value()->weight, 3.25);
  EXPECT_EQ(e1.value()->label, std::optional<std::string>("knows"));

  // 2. SQL NULL and NaN weights normalize to `1.0`; SQL NULL label -> nullopt.
  std::vector<Value> row2 = {
      Value::MakeInt8(10), Value::MakeInt4(30),
      Value::MakeFloat8(std::numeric_limits<double>::quiet_NaN()),
      Value::Null(TypeId::TEXT)};
  auto e2 = dec.DecodeProjectedValues(row2);
  ASSERT_TRUE(e2.ok());
  ASSERT_TRUE(e2.value().has_value());
  EXPECT_DOUBLE_EQ(e2.value()->weight, 1.0);
  EXPECT_FALSE(e2.value()->label.has_value());

  std::vector<Value> row3 = {Value::MakeInt8(10), Value::MakeInt4(40),
                             Value::Null(TypeId::FLOAT8),
                             Value::MakeText("likes")};
  auto e3 = dec.DecodeProjectedValues(row3);
  ASSERT_TRUE(e3.ok());
  ASSERT_TRUE(e3.value().has_value());
  EXPECT_DOUBLE_EQ(e3.value()->weight, 1.0);
  EXPECT_EQ(e3.value()->label, std::optional<std::string>("likes"));

  // 3. NULL endpoint returns `std::nullopt` (skipped/deleted edge).
  std::vector<Value> row4 = {Value::Null(TypeId::INT8), Value::MakeInt4(20),
                             Value::MakeFloat8(1.0), Value::MakeText("x")};
  auto e4 = dec.DecodeProjectedValues(row4);
  ASSERT_TRUE(e4.ok());
  EXPECT_FALSE(e4.value().has_value());
}

TEST(GraphCsrTest, ExecGraphQueryAdapterCachingRyowFallbackErrorsAndTelemetry) {
  namespace fs = std::filesystem;
  const fs::path dir =
      fs::temp_directory_path() / "rocksql_graph_query_adapter_unit_test";
  std::error_code ec;
  fs::remove_all(dir, ec);

  auto eng_res = RocksEngine::Open(dir.string());
  ASSERT_TRUE(eng_res.ok()) << eng_res.status().message();
  auto engine = std::move(eng_res).value();
  auto txn_mgr = std::make_unique<TxnManager>(engine.get());
  auto cat_res = Catalog::Load(engine.get(), /*sync_wal=*/false);
  ASSERT_TRUE(cat_res.ok()) << cat_res.status().message();
  auto catalog = std::move(cat_res).value();

  RootMemoryPool pool(64ULL * 1024ULL * 1024ULL);
  GraphIndexManager mgr(engine.get(), txn_mgr.get(), catalog.get(), &pool,
                        /*scheduler=*/nullptr);
  ASSERT_TRUE(mgr.RecoverOnOpen().ok());

  // 1. Create edge table `(id INT PRIMARY KEY, src BIGINT, dst BIGINT, w
  //    FLOAT8, lbl TEXT)` and populate committed edges:
  //      id=1: 1->2 (w=2.0, lbl='a')
  //      id=2: 2->3 (w=3.0, lbl='b')
  {
    auto txn = txn_mgr->Begin();
    CreateTableRequest req;
    req.schema_name = "public";
    req.table_name = "edges";
    req.columns = {
        ColumnDef{1, "id", LogicalType{TypeId::INT4}, false},
        ColumnDef{2, "src", LogicalType{TypeId::INT8}, true},
        ColumnDef{3, "dst", LogicalType{TypeId::INT8}, true},
        ColumnDef{4, "w", LogicalType{TypeId::FLOAT8}, true},
        ColumnDef{5, "lbl", LogicalType{TypeId::TEXT}, true},
    };
    req.pk_column_names = {"id"};
    ASSERT_TRUE(catalog->CreateTableInTxn(req, txn.get()).ok());
    ASSERT_TRUE(txn_mgr->Commit(txn.get(), catalog.get()).ok());
  }

  auto tbl = catalog->GetTable("public", "edges").value();
  auto put_edge = [&](Transaction& txn, int32_t id, std::optional<int64_t> src,
                      std::optional<int64_t> dst, double w,
                      std::optional<std::string> lbl) {
    const std::vector<Value> pk_vals = {Value::MakeInt4(id)};
    const std::string key =
        KeyCodec::EncodeTableLogicalKey(tbl->effective_storage_id(), pk_vals);
    const std::vector<Value> vals = {
        Value::MakeInt4(id),
        src.has_value() ? Value::MakeInt8(*src) : Value::Null(TypeId::INT8),
        dst.has_value() ? Value::MakeInt8(*dst) : Value::Null(TypeId::INT8),
        Value::MakeFloat8(w),
        lbl.has_value() ? Value::MakeText(*lbl) : Value::Null(TypeId::TEXT),
    };
    ASSERT_TRUE(
        txn.BufferPut(key, RowCodec::EncodeLiveRow(tbl->schema_version, vals),
                      WriteIntent::INSERT)
            .ok());
  };
  auto del_edge = [&](Transaction& txn, int32_t id) {
    const std::vector<Value> pk_vals = {Value::MakeInt4(id)};
    const std::string key =
        KeyCodec::EncodeTableLogicalKey(tbl->effective_storage_id(), pk_vals);
    ASSERT_TRUE(txn.BufferDelete(key).ok());
  };

  {
    auto txn = txn_mgr->Begin();
    put_edge(*txn, 1, 1, 2, 2.0, "a");
    put_edge(*txn, 2, 2, 3, 3.0, "b");
    ASSERT_TRUE(txn->CommitStatement().ok());
    ASSERT_TRUE(txn_mgr->Commit(txn.get()).ok());
  }

  // Create & activate graph index `idx_edges_g`.
  {
    auto txn = txn_mgr->Begin();
    CreateIndexRequest ireq;
    ireq.schema_name = "public";
    ireq.index_name = "idx_edges_g";
    ireq.table_name = "edges";
    ireq.key_columns = {IndexColumnDef{1, false}, IndexColumnDef{2, false}};
    ireq.access_method = IndexAccessMethod::GRAPH;
    ireq.sidecar_artifact_id = catalog->AllocateSidecarArtifactId().value();
    ireq.am_spec = std::make_shared<GraphIndexSpec>(
        GraphNodeKeyKind::INT64, /*directed=*/true,
        /*weight_col_id=*/tbl->columns[3].col_id,
        /*label_col_id=*/tbl->columns[4].col_id, "w", "lbl");
    auto ci = catalog->CreateIndexInTxn(ireq, txn.get());
    ASSERT_TRUE(ci.ok()) << ci.status().message();
    auto cm = txn_mgr->Commit(txn.get(), catalog.get());
    ASSERT_TRUE(cm.ok()) << cm.message();
  }

  tbl = catalog->GetTable("public", "edges").value();
  ASSERT_EQ(tbl->indexes.size(), 1u);
  const IndexCatalogEntry& meta = tbl->indexes[0];
  ASSERT_TRUE(mgr.OnTableCommitted(tbl, txn_mgr->CurrentTimestamp()).ok());

  GraphTableFuncBindData bind_data;
  bind_data.table_id = tbl->table_id;
  bind_data.index_id = meta.index_id;
  bind_data.artifact_id = meta.sidecar_artifact_id;
  bind_data.schema_name = meta.schema_name;
  bind_data.index_name = meta.index_name;
  bind_data.key_kind = GraphNodeKeyKind::INT64;
  bind_data.directed = true;
  bind_data.has_weights = true;
  bind_data.has_labels = true;

  auto make_ctx = [&](Transaction* txn) {
    ExecContext ectx;
    ectx.services.catalog = catalog.get();
    ectx.services.graph_index_manager = &mgr;
    ectx.services.memory_pool = &pool;
    ectx.config.txn = txn;
    ectx.state.query_memory_pool =
        std::make_shared<QueryMemoryPool>(&pool, MemoryClass::STANDARD);
    ectx.state.graph_provider = MakeExecGraphQueryAdapter(ectx);
    return ectx;
  };

  // 2. Statement-scoped view cache reuse + column-pruned `OpenBfs` + telemetry.
  {
    auto txn = txn_mgr->Begin();
    ExecContext ectx = make_ctx(txn.get());
    FunctionContext fctx = ectx.AsFunctionContext();
    OperatorMemoryPool op_pool(ectx.state.query_memory_pool, 0, false);
    fctx.operator_pool = &op_pool;

    auto d1 = ectx.state.graph_provider->EvalDegree(
        "idx_edges_g", Value::MakeInt8(1), GraphDirection::OUT, std::nullopt,
        fctx);
    ASSERT_TRUE(d1.ok()) << d1.status().message();
    EXPECT_EQ(d1.value(), std::optional<int64_t>(1));

    auto d2 = ectx.state.graph_provider->EvalDegree(
        "idx_edges_g", Value::MakeInt8(2), GraphDirection::OUT, std::nullopt,
        fctx);
    ASSERT_TRUE(d2.ok());
    EXPECT_EQ(d2.value(), std::optional<int64_t>(1));

    // Path-pruned BFS (`projected_columns = {1, 1, 0, 0, 0}`).
    const std::vector<uint8_t> pruned_mask = {1, 1, 0, 0, 0};
    fctx.projected_columns = pruned_mask;
    auto cur_res = ectx.state.graph_provider->OpenBfs(
        bind_data, Value::MakeInt8(1), 2, GraphDirection::OUT, std::nullopt,
        fctx);
    ASSERT_TRUE(cur_res.ok()) << cur_res.status().message();

    const std::vector<LogicalType> bfs_types = {
        LogicalType{TypeId::INT8}, LogicalType{TypeId::INT4},
        LogicalType{TypeId::INT8},
        LogicalType::Array(LogicalType{TypeId::INT8}),
        LogicalType{TypeId::FLOAT8}};
    DataChunk chunk;
    chunk.Initialize(bfs_types, kStandardVectorSize);
    auto has_rows = cur_res.value()->NextChunk(&chunk);
    ASSERT_TRUE(has_rows.ok() && has_rows.value());
    ASSERT_EQ(chunk.size(), 3u);
    // Column 3 (`path`) must be NULL when pruned.
    for (size_t r = 0; r < chunk.size(); ++r) {
      EXPECT_TRUE(chunk.data(3).GetValue(r).IsNull());
    }
    const std::string tel = cur_res.value()->FormatTelemetry();
    EXPECT_NE(tel.find("index=idx_edges_g"), std::string::npos) << tel;
    EXPECT_NE(tel.find("visited_nodes=3"), std::string::npos) << tel;

    const GraphProviderCacheStats stats =
        ectx.state.graph_provider->GetCacheStats();
    EXPECT_EQ(stats.cache_misses, 1u);
    EXPECT_GE(stats.cache_hits, 2u);
    EXPECT_EQ(stats.ephemeral_fallbacks, 0u);

    // 4-thread concurrent scalar evaluation on the same adapter.
    std::atomic<int> ok_count{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
      workers.emplace_back([&]() {
        FunctionContext lf = ectx.AsFunctionContext();
        auto r = ectx.state.graph_provider->EvalReachable(
            "idx_edges_g", Value::MakeInt8(1), Value::MakeInt8(3), 4,
            GraphDirection::OUT, std::nullopt, lf);
        if (r.ok() && r.value() == std::optional<bool>(true)) {
          ++ok_count;
        }
      });
    }
    for (auto& th : workers) {
      th.join();
    }
    EXPECT_EQ(ok_count.load(), 4);
    txn_mgr->Abort(txn.get());
  }

  // 3. Uncommitted RYOW overlay: INSERT (3->4), UPDATE (1->2 to src=NULL),
  //    DELETE (2->3) visible inside same txn, invisible to clean peer txn.
  {
    auto dirty_txn = txn_mgr->Begin();
    put_edge(*dirty_txn, 3, 3, 4, 1.5, "c");
    put_edge(*dirty_txn, 1, std::nullopt, 2, 2.0, "a");
    del_edge(*dirty_txn, 2);
    ASSERT_TRUE(dirty_txn->CommitStatement().ok());

    ExecContext dctx = make_ctx(dirty_txn.get());
    FunctionContext dfctx = dctx.AsFunctionContext();
    auto d1 = dctx.state.graph_provider->EvalDegree(
        "idx_edges_g", Value::MakeInt8(1), GraphDirection::OUT, std::nullopt,
        dfctx);
    ASSERT_TRUE(d1.ok());
    EXPECT_EQ(d1.value(), std::optional<int64_t>(0));

    auto d2 = dctx.state.graph_provider->EvalDegree(
        "idx_edges_g", Value::MakeInt8(2), GraphDirection::OUT, std::nullopt,
        dfctx);
    ASSERT_TRUE(d2.ok());
    EXPECT_EQ(d2.value(), std::optional<int64_t>(0));

    auto r34 = dctx.state.graph_provider->EvalReachable(
        "idx_edges_g", Value::MakeInt8(3), Value::MakeInt8(4), 2,
        GraphDirection::OUT, "c", dfctx);
    ASSERT_TRUE(r34.ok());
    EXPECT_EQ(r34.value(), std::optional<bool>(true));

    // Clean peer transaction still sees committed graph (1->2->3).
    auto clean_txn = txn_mgr->Begin();
    ExecContext cctx = make_ctx(clean_txn.get());
    FunctionContext cfctx = cctx.AsFunctionContext();
    auto r13 = cctx.state.graph_provider->EvalReachable(
        "idx_edges_g", Value::MakeInt8(1), Value::MakeInt8(3), 2,
        GraphDirection::OUT, std::nullopt, cfctx);
    ASSERT_TRUE(r13.ok());
    EXPECT_EQ(r13.value(), std::optional<bool>(true));

    txn_mgr->Abort(clean_txn.get());
    txn_mgr->Abort(dirty_txn.get());
  }

  // 4. Historical MVCC ephemeral fallback after compaction advances
  //    `min_visible_snapshot_ts` past `old_txn->read_ts()`.
  {
    auto old_txn = txn_mgr->Begin(IsolationLevel::REPEATABLE_READ);
    {
      auto mut = txn_mgr->Begin();
      del_edge(*mut, 2);
      ASSERT_TRUE(mut->CommitStatement().ok());
      ASSERT_TRUE(txn_mgr->Commit(mut.get()).ok());
    }
    ASSERT_TRUE(mgr.SyncAllNow().ok());
    ASSERT_TRUE(
        mgr.CompactIndex(meta.index_id, txn_mgr->CurrentTimestamp(), true)
            .ok());

    ExecContext octx = make_ctx(old_txn.get());
    FunctionContext ofctx = octx.AsFunctionContext();
    OperatorMemoryPool op_pool(octx.state.query_memory_pool, 0, false);
    ofctx.operator_pool = &op_pool;

    auto cur_res = octx.state.graph_provider->OpenShortestPath(
        bind_data, Value::MakeInt8(1), Value::MakeInt8(3), 4,
        GraphDirection::OUT, std::nullopt, ofctx);
    ASSERT_TRUE(cur_res.ok()) << cur_res.status().message();
    const std::string sp_telemetry = cur_res.value()->FormatTelemetry();
    EXPECT_NE(sp_telemetry.find("fallback=ephemeral_mvcc"), std::string::npos);
    EXPECT_NE(sp_telemetry.find("ephemeral_bytes="), std::string::npos);
    EXPECT_EQ(octx.state.graph_provider->GetCacheStats().ephemeral_fallbacks,
              1u);
    txn_mgr->Abort(old_txn.get());
  }

  // 4b. Single-flight cold-miss coordination across 4 concurrent scalar
  //     workers: strictly ONE build (`cache_misses == 1`) and 3 shared hits.
  {
    auto txn = txn_mgr->Begin();
    ExecContext ectx = make_ctx(txn.get());

    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<int> ok_count{0};
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
      workers.emplace_back([&]() {
        ready.fetch_add(1, std::memory_order_release);
        while (!go.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        FunctionContext lf = ectx.AsFunctionContext();
        auto r = ectx.state.graph_provider->EvalDegree(
            "idx_edges_g", Value::MakeInt8(1), GraphDirection::OUT,
            std::nullopt, lf);
        if (r.ok() && r.value() == std::optional<int64_t>(1)) {
          ++ok_count;
        }
      });
    }
    while (ready.load(std::memory_order_acquire) < 4) {
      std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);
    for (auto& th : workers) {
      th.join();
    }

    EXPECT_EQ(ok_count.load(), 4);
    const GraphProviderCacheStats stats =
        ectx.state.graph_provider->GetCacheStats();
    EXPECT_EQ(stats.cache_misses, 1u);
    EXPECT_EQ(stats.cache_hits, 3u);

    // 4c. `SessionActivity` cancellation propagates into `GraphExecContext`
    //     and returns `57014 QUERY_CANCELED`.
    SessionActivity act(/*pid=*/1);
    act.BeginStatementExecution(/*statement_timeout_ms=*/0);
    act.RequestCancel();
    ectx.services.activity = &act;
    FunctionContext cf = ectx.AsFunctionContext();
    auto cancel_res = ectx.state.graph_provider->EvalDegree(
        "idx_edges_g", Value::MakeInt8(1), GraphDirection::OUT, std::nullopt,
        cf);
    ASSERT_FALSE(cancel_res.ok());
    EXPECT_EQ(cancel_res.status().sql_state(), SqlState::QUERY_CANCELED);
    act.EndStatementExecution();

    // 4d. Analytics provider methods: `OpenPageRank`, `OpenWcc`,
    //     `OpenCommonNeighbors`, `EvalJaccard`, plus `SessionActivity`
    //     cancellation propagating through unified `GraphOpGuard` into
    //     `GraphPageRank` and `GraphWcc`.
    ectx.services.activity = nullptr;
    FunctionContext af = ectx.AsFunctionContext();
    OperatorMemoryPool analytics_pool(ectx.state.query_memory_pool, 0, false);
    af.operator_pool = &analytics_pool;

    {
      auto pr_res = ectx.state.graph_provider->OpenPageRank(
          bind_data, /*damping=*/0.85, /*max_iters=*/20, /*tolerance=*/1e-6,
          /*weighted=*/false, af);
      ASSERT_TRUE(pr_res.ok()) << pr_res.status().message();
      DataChunk chunk;
      const std::vector<LogicalType> pr_types = {LogicalType{TypeId::INT8},
                                                 LogicalType{TypeId::FLOAT8}};
      chunk.Initialize(pr_types, kStandardVectorSize);
      auto has = pr_res.value()->NextChunk(&chunk);
      ASSERT_TRUE(has.ok() && has.value());
      EXPECT_EQ(chunk.size(), 2u);
      double total_rank = 0.0;
      for (size_t i = 0; i < chunk.size(); ++i) {
        total_rank += chunk.data(1).GetValue(i).GetFloat8();
      }
      EXPECT_NEAR(total_rank, 1.0, 1e-4);
    }

    {
      auto wcc_res = ectx.state.graph_provider->OpenWcc(bind_data, af);
      ASSERT_TRUE(wcc_res.ok()) << wcc_res.status().message();
      DataChunk chunk;
      const std::vector<LogicalType> wcc_types = {LogicalType{TypeId::INT8},
                                                  LogicalType{TypeId::INT8}};
      chunk.Initialize(wcc_types, kStandardVectorSize);
      auto has = wcc_res.value()->NextChunk(&chunk);
      ASSERT_TRUE(has.ok() && has.value());
      EXPECT_EQ(chunk.size(), 2u);
      // Nodes 1 and 2 are in the same component with canonical min id = 1.
      EXPECT_EQ(chunk.data(1).GetValue(0).GetInt8(), 1);
      EXPECT_EQ(chunk.data(1).GetValue(1).GetInt8(), 1);
    }

    {
      auto cn_res = ectx.state.graph_provider->OpenCommonNeighbors(
          bind_data, Value::MakeInt8(1), Value::MakeInt8(2),
          GraphDirection::OUT, std::nullopt, af);
      ASSERT_TRUE(cn_res.ok()) << cn_res.status().message();
      DataChunk chunk;
      const std::vector<LogicalType> cn_types = {LogicalType{TypeId::INT8}};
      chunk.Initialize(cn_types, kStandardVectorSize);
      auto has = cn_res.value()->NextChunk(&chunk);
      ASSERT_TRUE(has.ok());
      EXPECT_FALSE(has.value());

      auto cn_null = ectx.state.graph_provider->OpenCommonNeighbors(
          bind_data, Value::Null(TypeId::INT8), Value::MakeInt8(2),
          GraphDirection::OUT, std::nullopt, af);
      ASSERT_TRUE(cn_null.ok());
      auto has_null = cn_null.value()->NextChunk(&chunk);
      ASSERT_TRUE(has_null.ok());
      EXPECT_FALSE(has_null.value());
    }

    {
      auto j_same = ectx.state.graph_provider->EvalJaccard(
          "idx_edges_g", Value::MakeInt8(1), Value::MakeInt8(1),
          GraphDirection::OUT, std::nullopt, af);
      ASSERT_TRUE(j_same.ok()) << j_same.status().message();
      ASSERT_TRUE(j_same.value().has_value());
      EXPECT_DOUBLE_EQ(*j_same.value(), 1.0);

      auto j_null = ectx.state.graph_provider->EvalJaccard(
          "idx_edges_g", Value::MakeInt8(1), Value::Null(TypeId::INT8),
          GraphDirection::OUT, std::nullopt, af);
      ASSERT_TRUE(j_null.ok());
      EXPECT_FALSE(j_null.value().has_value());

      auto j_missing = ectx.state.graph_provider->EvalJaccard(
          "idx_edges_g", Value::MakeInt8(999), Value::MakeInt8(1),
          GraphDirection::OUT, std::nullopt, af);
      ASSERT_TRUE(j_missing.ok());
      ASSERT_TRUE(j_missing.value().has_value());
      EXPECT_DOUBLE_EQ(*j_missing.value(), 0.0);
    }

    // Vectorized chunk scalar evaluators (`EvalDegreeChunk`,
    // `EvalReachableChunk`, `EvalJaccardChunk`): verify `FLAT`, `CONSTANT`,
    // and `DICTIONARY` (sliced) vectors, NULLs, dynamic per-row columns,
    // empty `count == 0`, error precedence, and strictly ONE `view_cache_`
    // lookup per chunk instead of per row.
    {
      const uint64_t hits_before =
          ectx.state.graph_provider->GetCacheStats().cache_hits;

      // Build a 6-row `FLAT` node vector `[1, 2, NULL, 999, 3, 1]` and slice it
      // into a 4-row `DICTIONARY` vector `[2, NULL, 1, 999]`.
      Vector raw_nodes(LogicalType{TypeId::INT8}, 6);
      raw_nodes.SetInt8(0, 1);
      raw_nodes.SetInt8(1, 2);
      raw_nodes.SetNull(2);
      raw_nodes.SetInt8(3, 999);
      raw_nodes.SetInt8(4, 3);
      raw_nodes.SetInt8(5, 1);
      SelectionVector sel{{1, 2, 0, 3}};
      Vector dict_nodes(raw_nodes);
      dict_nodes.Slice(sel, 4);

      Vector const_dir(Value::MakeText("out"));
      Vector out_deg(LogicalType{TypeId::INT8}, 4);
      ASSERT_TRUE(ectx.state.graph_provider
                      ->EvalDegreeChunk("idx_edges_g", dict_nodes, &const_dir,
                                        /*label_vec=*/nullptr, 4u, &out_deg, af)
                      .ok());
      // After step 4 deleted `2 -> 3`, only edge `1 -> 2` remains live.
      EXPECT_EQ(out_deg.GetInt8(0), 0);  // node 2 has 0 outgoing edges
      EXPECT_TRUE(out_deg.IsNull(1));
      EXPECT_EQ(out_deg.GetInt8(2), 1);  // node 1 -> 2
      EXPECT_EQ(out_deg.GetInt8(3), 0);  // absent node 999
      // Strictly ONE cache lookup for all 4 rows in the chunk!
      EXPECT_EQ(ectx.state.graph_provider->GetCacheStats().cache_hits,
                hits_before + 1u);

      // Dynamic per-row `dir` column (`['in', 'in', 'both', 'out']`) on
      // `[2, NULL, 1, 999]`.
      Vector dyn_dir(LogicalType{TypeId::TEXT}, 4);
      dyn_dir.SetText(0, "in");
      dyn_dir.SetText(1, "in");
      dyn_dir.SetText(2, "both");
      dyn_dir.SetText(3, "out");
      ASSERT_TRUE(ectx.state.graph_provider
                      ->EvalDegreeChunk("idx_edges_g", dict_nodes, &dyn_dir,
                                        /*label_vec=*/nullptr, 4u, &out_deg, af)
                      .ok());
      EXPECT_EQ(out_deg.GetInt8(0), 1);  // node 2 has incoming edge 1 -> 2
      EXPECT_TRUE(out_deg.IsNull(1));
      EXPECT_EQ(out_deg.GetInt8(2), 1);  // node 1 has outgoing edge 1 -> 2
      EXPECT_EQ(out_deg.GetInt8(3), 0);

      // Constant invalid direction must still fail with `22023` even when all
      // node_ids are NULL (preserving single-row error precedence).
      Vector all_null_nodes(Value::Null(TypeId::INT8));
      Vector bad_dir(Value::MakeText("sideways"));
      Status bad_dir_st = ectx.state.graph_provider->EvalDegreeChunk(
          "idx_edges_g", all_null_nodes, &bad_dir, nullptr, 3u, &out_deg, af);
      ASSERT_FALSE(bad_dir_st.ok());
      EXPECT_EQ(bad_dir_st.sql_state(), SqlState::INVALID_PARAMETER_VALUE);

      // Empty `count == 0` chunk returns `Ok()` without touching the cache.
      const uint64_t hits_pre_empty =
          ectx.state.graph_provider->GetCacheStats().cache_hits;
      ASSERT_TRUE(ectx.state.graph_provider
                      ->EvalDegreeChunk("idx_edges_g", dict_nodes, &const_dir,
                                        nullptr, 0u, &out_deg, af)
                      .ok());
      EXPECT_EQ(ectx.state.graph_provider->GetCacheStats().cache_hits,
                hits_pre_empty);

      // `EvalReachableChunk` with dynamic `max_hops` + `DICTIONARY` endpoints.
      Vector dst_raw(LogicalType{TypeId::INT8}, 4);
      dst_raw.SetInt8(0, 3);
      dst_raw.SetInt8(1, 2);
      dst_raw.SetInt8(2, 2);
      dst_raw.SetInt8(3, 2);
      Vector dyn_hops(LogicalType{TypeId::INT4}, 4);
      dyn_hops.SetInt4(0, 2);  // 2 -> 3: false (deleted in step 4)
      dyn_hops.SetInt4(1, 2);  // NULL -> 2: NULL
      dyn_hops.SetInt4(2, 1);  // 1 -> 2 in 1 hop: true
      dyn_hops.SetInt4(3, 2);  // 999 -> 2: false
      Vector out_reach(LogicalType{TypeId::BOOLEAN}, 4);
      const uint64_t hits_pre_reach =
          ectx.state.graph_provider->GetCacheStats().cache_hits;
      ASSERT_TRUE(ectx.state.graph_provider
                      ->EvalReachableChunk("idx_edges_g", dict_nodes, dst_raw,
                                           &dyn_hops, &const_dir, nullptr, 4u,
                                           &out_reach, af)
                      .ok());
      EXPECT_FALSE(out_reach.GetBool(0));
      EXPECT_TRUE(out_reach.IsNull(1));
      EXPECT_TRUE(out_reach.GetBool(2));
      EXPECT_FALSE(out_reach.GetBool(3));
      EXPECT_EQ(ectx.state.graph_provider->GetCacheStats().cache_hits,
                hits_pre_reach + 1u);

      // `EvalJaccardChunk` across `DICTIONARY` + `CONSTANT` endpoints.
      Vector const_b(Value::MakeInt8(1));
      Vector out_jac(LogicalType{TypeId::FLOAT8}, 4);
      const uint64_t hits_pre_jac =
          ectx.state.graph_provider->GetCacheStats().cache_hits;
      ASSERT_TRUE(ectx.state.graph_provider
                      ->EvalJaccardChunk("idx_edges_g", dict_nodes, const_b,
                                         &const_dir, nullptr, 4u, &out_jac, af)
                      .ok());
      EXPECT_DOUBLE_EQ(out_jac.GetFloat8(0), 0.0);  // {3} vs {2}
      EXPECT_TRUE(out_jac.IsNull(1));
      EXPECT_DOUBLE_EQ(out_jac.GetFloat8(2), 1.0);  // {2} vs {2}
      EXPECT_DOUBLE_EQ(out_jac.GetFloat8(3), 0.0);  // {} vs {2}
      EXPECT_EQ(ectx.state.graph_provider->GetCacheStats().cache_hits,
                hits_pre_jac + 1u);
    }

    // Verify `GraphPageRank` and `GraphWcc` directly honor `GraphExecContext::activity`
    // cancellation via unified `GraphOpGuard`.
    {
      auto gidx_direct = mgr.GetIndex(meta.index_id);
      ASSERT_NE(gidx_direct, nullptr);
      auto view_opt = gidx_direct->PinReadView(txn->read_ts());
      ASSERT_TRUE(view_opt.has_value());

      SessionActivity cancel_act(/*pid=*/2);
      cancel_act.BeginStatementExecution(/*statement_timeout_ms=*/0);
      cancel_act.RequestCancel();

      GraphExecContext gctx;
      gctx.memory_pool = &analytics_pool;
      gctx.activity = &cancel_act;

      auto pr_c = GraphPageRank(*view_opt, 0.85, 20, 1e-6, false, gctx);
      ASSERT_FALSE(pr_c.ok());
      EXPECT_EQ(pr_c.status().sql_state(), SqlState::QUERY_CANCELED);

      auto wcc_c = GraphWcc(*view_opt, gctx);
      ASSERT_FALSE(wcc_c.ok());
      EXPECT_EQ(wcc_c.status().sql_state(), SqlState::QUERY_CANCELED);
      cancel_act.EndStatementExecution();
    }

    txn_mgr->Abort(txn.get());
  }

  // 5. Un-reloadable EVICTED index fails fast with `53200 OUT_OF_MEMORY`.
  {
    auto gidx = mgr.GetIndex(meta.index_id);
    ASSERT_NE(gidx, nullptr);
    ASSERT_TRUE(gidx->TryEvictFromMemory(gidx->residency_epoch()));
    pool.SetGraphIndexMemoryBudget(64u);  // Strictly smaller than segment.

    auto txn = txn_mgr->Begin();
    ExecContext ectx = make_ctx(txn.get());
    FunctionContext fctx = ectx.AsFunctionContext();
    auto res = ectx.state.graph_provider->EvalDegree(
        "idx_edges_g", Value::MakeInt8(1), GraphDirection::OUT, std::nullopt,
        fctx);
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::OUT_OF_MEMORY);
    txn_mgr->Abort(txn.get());
  }

  mgr.Stop();
  catalog.reset();
  txn_mgr.reset();
  engine.reset();
  fs::remove_all(dir, ec);
}

}  // namespace
}  // namespace rocksql
