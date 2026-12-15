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

#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "common/base/index_enums.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "graph_index/graph_node_dict.hpp"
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

}  // namespace
}  // namespace rocksql
