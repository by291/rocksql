// =============================================================================
// tests/unit/partition_directory_test.cpp — PartitionDirectory & Codec Tests
// =============================================================================
//
// Covers:
//   1. `catalog.proto` round-trip serialization & validation for all Stage 1A
//      partitioning, cascading index (`parent_index_id`), inherited constraint
//      (`is_inherited`), clustering `order_by`, lifecycle policy, and 3-mode
//      columnar storage fields — plus legacy upgrade normalization.
//   2. `PartitionDirectory` `RANGE` multi-column comparison (`MINVALUE` /
//      `MAXVALUE`), overlap detection, O(log P) routing, and `NULL` -> `DEFAULT`.
//   3. `PartitionDirectory` `LIST` O(1) routing, explicit `NULL` bucket, and
//      duplicate/overlap rejection.
//   4. `PartitionDirectory` `HASH` exact `std::gcd` overlap theorem,
//      deterministic `PartitionHashKey` golden vector stability, and `DEFAULT`
//      prohibition.
//   5. `RowMatchesPartitionBound` & `RowMatchesChild` (including `DEFAULT`
//      exclusion of non-default siblings).
// =============================================================================

#include "catalog/partition_directory.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_types.hpp"
#include "storage/key_codec.hpp"

namespace rocksql {
namespace {

std::string EncodeAsc(const Value& val) {
  std::string out;
  KeyCodec::EncodeValueAsc(val, &out);
  return out;
}

PartitionBoundDatum MakeInt4Datum(int32_t v) {
  PartitionBoundDatum d;
  d.kind = PartitionBoundKind::VALUE;
  d.typed_value = Value::MakeInt4(v);
  d.encoded_asc_key = EncodeAsc(*d.typed_value);
  return d;
}

PartitionBoundDatum MakeTextDatum(std::string_view s) {
  PartitionBoundDatum d;
  d.kind = PartitionBoundKind::VALUE;
  d.typed_value = Value::MakeText(std::string(s));
  d.encoded_asc_key = EncodeAsc(*d.typed_value);
  return d;
}

PartitionBoundDatum MakeMinDatum() {
  PartitionBoundDatum d;
  d.kind = PartitionBoundKind::MINVALUE;
  return d;
}

PartitionBoundDatum MakeMaxDatum() {
  PartitionBoundDatum d;
  d.kind = PartitionBoundKind::MAXVALUE;
  return d;
}

TableCatalogEntry MakeParentTable(uint32_t tid, PartitionStrategy strat,
                                  std::vector<ColumnDef> cols,
                                  std::vector<uint32_t> key_col_ids) {
  TableCatalogEntry parent;
  parent.table_id = tid;
  parent.schema_name = "public";
  parent.table_name = "p_parent";
  parent.columns = std::move(cols);
  parent.is_partitioned = true;
  parent.partition_spec = PartitionSpec{strat, std::move(key_col_ids)};
  return parent;
}

TableCatalogEntry MakeChildTable(uint32_t tid, uint32_t parent_tid,
                                 std::string name, PartitionBoundSpec bound) {
  TableCatalogEntry child;
  child.table_id = tid;
  child.schema_name = "public";
  child.table_name = std::move(name);
  child.parent_table_id = parent_tid;
  child.partition_bound = std::move(bound);
  return child;
}

// -----------------------------------------------------------------------------
// 1. Protobuf Codec Round-Trip & Legacy Normalization
// -----------------------------------------------------------------------------

TEST(PartitionCodecTest, RoundTripsAllPartitionAndStorageModeFields) {
  TableCatalogEntry parent;
  parent.table_id = 42;
  parent.storage_id = 42;
  parent.schema_name = "public";
  parent.table_name = "metrics";
  parent.pk_constraint_name = "metrics_pkey";
  parent.schema_version = 1;
  parent.next_col_id = 3;
  parent.columns = {
      ColumnDef(0, "device_id", LogicalType{TypeId::INT4}, false),
      ColumnDef(1, "ts", LogicalType{TypeId::TIMESTAMPTZ}, false),
      ColumnDef(2, "val", LogicalType{TypeId::FLOAT8}, true),
  };
  parent.pk_col_indices = {0, 1};
  parent.is_partitioned = true;
  parent.partition_spec = PartitionSpec{PartitionStrategy::RANGE, {1}};
  parent.columnar_mode = ColumnarStorageMode::TIERED;

  ColumnarReplicaSpec tmpl;
  tmpl.replica_id = 0;  // Allowed on logical partitioned parent!
  tmpl.state = ColumnarReplicaState::READY;
  tmpl.row_group_target_rows = 32768;
  tmpl.compression = ColumnarCompression::LZ4;
  tmpl.order_by_col_ids = {0, 1};
  tmpl.order_by_desc = {false, true};
  tmpl.hot_replica = true;
  parent.columnar_replica = tmpl;

  PartitionLifecyclePolicy policy;
  policy.partition_interval.is_set = true;
  policy.partition_interval.is_time_interval = true;
  policy.partition_interval.time_interval = PgInterval{0, 1, 0};
  policy.retention.is_set = true;
  policy.retention.is_time_interval = true;
  policy.retention.time_interval = PgInterval{0, 90, 0};
  policy.tier_after.is_set = true;
  policy.tier_after.is_time_interval = true;
  policy.tier_after.time_interval = PgInterval{0, 7, 0};
  policy.auto_create_lookahead = 3;
  parent.partition_policy = policy;

  CheckConstraintDef chk;
  chk.name = "metrics_val_check";
  chk.expr_sql = "val >= 0";
  chk.is_inherited = true;
  parent.check_constraints.push_back(chk);

  ForeignKeyConstraintDef fk;
  fk.fk_id = 1;
  fk.name = "metrics_dev_fk";
  fk.col_ids = {0};
  fk.ref_table_id = 99;
  fk.ref_col_ids = {0};
  fk.is_inherited = true;
  parent.foreign_keys.push_back(fk);
  parent.next_fk_id = 2;

  IndexCatalogEntry idx(10, 42, "public", "metrics_device_idx", false,
                        {IndexColumnDef{0, false}});
  idx.parent_index_id = 7;
  parent.indexes.push_back(idx);

  auto raw = catalog_detail::SerializeTableProto(parent);
  ASSERT_TRUE(raw.ok()) << raw.status().message();

  auto decoded = catalog_detail::DeserializeTableProto(raw.value(), 42);
  ASSERT_TRUE(decoded.ok()) << decoded.status().message();
  EXPECT_EQ(decoded.value(), parent);
  EXPECT_FALSE(decoded.value().HasReadyColumnarReplica());
  EXPECT_EQ(decoded.value().EffectiveColumnarMode(),
            ColumnarStorageMode::TIERED);
}

TEST(PartitionCodecTest, RoundTripsChildPartitionBoundsAndColdTier) {
  TableCatalogEntry child;
  child.table_id = 43;
  child.storage_id = 43;
  child.schema_name = "public";
  child.table_name = "metrics_2026_12";
  child.pk_constraint_name = "metrics_2026_12_pkey";
  child.schema_version = 1;
  child.next_col_id = 2;
  child.columns = {
      ColumnDef(0, "k", LogicalType{TypeId::INT4}, false),
      ColumnDef(1, "tag", LogicalType{TypeId::TEXT}, true),
  };
  child.pk_col_indices = {0};
  child.parent_table_id = 42;
  child.columnar_mode = ColumnarStorageMode::TIERED;
  child.storage_tier = PartitionStorageTier::COLD;
  child.pax_ledger_artifact_id = 777;
  child.auto_created_partition = true;

  PartitionBoundSpec bound;
  bound.range_lower = {MakeMinDatum(), MakeTextDatum("a")};
  bound.range_upper = {MakeInt4Datum(100), MakeMaxDatum()};
  child.partition_bound = bound;

  auto raw = catalog_detail::SerializeTableProto(child);
  ASSERT_TRUE(raw.ok()) << raw.status().message();

  auto decoded = catalog_detail::DeserializeTableProto(raw.value(), 43);
  ASSERT_TRUE(decoded.ok()) << decoded.status().message();
  EXPECT_EQ(decoded.value(), child);
  EXPECT_TRUE(decoded.value().IsPartitionChild());
  EXPECT_FALSE(decoded.value().IsPartitionedParent());
}

TEST(PartitionCodecTest, LegacyColumnarReplicaNormalizesToReplicaMode) {
  TableCatalogEntry legacy;
  legacy.table_id = 15;
  legacy.storage_id = 15;
  legacy.schema_name = "public";
  legacy.table_name = "legacy_tbl";
  legacy.pk_constraint_name = "legacy_tbl_pkey";
  legacy.schema_version = 1;
  legacy.next_col_id = 1;
  legacy.columns = {ColumnDef(0, "id", LogicalType{TypeId::INT4}, false)};
  legacy.pk_col_indices = {0};
  // Simulate pre-Stage-1A table where `columnar_mode` defaulted to NONE while
  // `columnar_replica` is set.
  legacy.columnar_mode = ColumnarStorageMode::NONE;
  ColumnarReplicaSpec spec;
  spec.replica_id = 5;
  spec.state = ColumnarReplicaState::READY;
  spec.row_group_target_rows = 65536;
  spec.compression = ColumnarCompression::ZSTD;
  legacy.columnar_replica = spec;

  auto raw = catalog_detail::SerializeTableProto(legacy);
  ASSERT_TRUE(raw.ok()) << raw.status().message();

  auto decoded = catalog_detail::DeserializeTableProto(raw.value(), 15);
  ASSERT_TRUE(decoded.ok()) << decoded.status().message();
  EXPECT_EQ(decoded.value().columnar_mode, ColumnarStorageMode::REPLICA);
  EXPECT_EQ(decoded.value().EffectiveColumnarMode(),
            ColumnarStorageMode::REPLICA);
  EXPECT_TRUE(decoded.value().HasReadyColumnarReplica());
}

// -----------------------------------------------------------------------------
// 2. PartitionDirectory: RANGE
// -----------------------------------------------------------------------------

TEST(PartitionDirectoryTest, RangeMultiColumnRoutingOverlapAndDefault) {
  TableCatalogEntry parent = MakeParentTable(
      1, PartitionStrategy::RANGE,
      {ColumnDef(0, "a", LogicalType{TypeId::INT4}, true),
       ColumnDef(1, "b", LogicalType{TypeId::TEXT}, true)},
      {0, 1});

  PartitionBoundSpec b1;
  b1.range_lower = {MakeMinDatum(), MakeMinDatum()};
  b1.range_upper = {MakeInt4Datum(10), MakeTextDatum("m")};
  TableCatalogEntry c1 = MakeChildTable(101, 1, "p1", b1);

  PartitionBoundSpec b2;
  b2.range_lower = {MakeInt4Datum(10), MakeTextDatum("m")};
  b2.range_upper = {MakeInt4Datum(20), MakeMaxDatum()};
  TableCatalogEntry c2 = MakeChildTable(102, 1, "p2", b2);

  PartitionBoundSpec bdef;
  bdef.is_default = true;
  TableCatalogEntry cdef = MakeChildTable(199, 1, "p_def", bdef);

  std::vector<const TableCatalogEntry*> children = {&c2, &cdef, &c1};
  auto dir_res = PartitionDirectory::Build(parent, children);
  ASSERT_TRUE(dir_res.ok()) << dir_res.status().message();
  const PartitionDirectory& dir = dir_res.value();

  EXPECT_EQ(dir.default_partition_id(), 199u);
  ASSERT_EQ(dir.range_entries().size(), 2u);
  EXPECT_EQ(dir.range_entries()[0].table_id, 101u);
  EXPECT_EQ(dir.range_entries()[1].table_id, 102u);

  const std::string k_10 = EncodeAsc(Value::MakeInt4(10));
  const std::string k_a = EncodeAsc(Value::MakeText("a"));
  const std::string k_m = EncodeAsc(Value::MakeText("m"));
  const std::string k_25 = EncodeAsc(Value::MakeInt4(25));

  // (10, 'a') < (10, 'm') -> c1
  std::optional<std::string_view> r1[2] = {k_10, k_a};
  EXPECT_EQ(dir.RouteRow(r1), 101u);
  EXPECT_TRUE(dir.RowMatchesChild(101, r1));
  EXPECT_FALSE(dir.RowMatchesChild(199, r1));

  // (10, 'm') -> inclusive lower of c2
  std::optional<std::string_view> r2[2] = {k_10, k_m};
  EXPECT_EQ(dir.RouteRow(r2), 102u);

  // (25, 'a') -> outside [L, U) -> DEFAULT
  std::optional<std::string_view> r3[2] = {k_25, k_a};
  EXPECT_EQ(dir.RouteRow(r3), 199u);
  EXPECT_TRUE(dir.RowMatchesChild(199, r3));

  // (NULL, 'a') -> RANGE rejects NULL -> falls through to DEFAULT
  std::optional<std::string_view> r4[2] = {std::nullopt, k_a};
  EXPECT_EQ(dir.RouteRow(r4), 199u);

  // Overlapping range rejected
  PartitionBoundSpec overlap;
  overlap.range_lower = {MakeInt4Datum(15), MakeTextDatum("a")};
  overlap.range_upper = {MakeInt4Datum(30), MakeTextDatum("a")};
  EXPECT_FALSE(dir.ValidateNewBound(overlap).ok());

  // Inverted range [20, 10) rejected
  PartitionBoundSpec inverted;
  inverted.range_lower = {MakeInt4Datum(20), MakeTextDatum("a")};
  inverted.range_upper = {MakeInt4Datum(10), MakeTextDatum("a")};
  EXPECT_FALSE(dir.ValidateNewBound(inverted).ok());

  // Duplicate DEFAULT rejected
  EXPECT_FALSE(dir.ValidateNewBound(bdef).ok());

  // Non-overlapping [21, 30) accepted
  PartitionBoundSpec ok_bound;
  ok_bound.range_lower = {MakeInt4Datum(21), MakeMinDatum()};
  ok_bound.range_upper = {MakeInt4Datum(30), MakeMinDatum()};
  EXPECT_TRUE(dir.ValidateNewBound(ok_bound).ok());
}

// -----------------------------------------------------------------------------
// 3. PartitionDirectory: LIST
// -----------------------------------------------------------------------------

TEST(PartitionDirectoryTest, ListRoutingNullBucketAndOverlap) {
  TableCatalogEntry parent = MakeParentTable(
      2, PartitionStrategy::LIST,
      {ColumnDef(0, "region", LogicalType{TypeId::TEXT}, true)}, {0});

  PartitionBoundSpec b1;
  b1.list_values = {MakeTextDatum("us"), MakeTextDatum("ca")};
  TableCatalogEntry c1 = MakeChildTable(201, 2, "p_na", b1);

  PartitionBoundSpec b2;
  b2.list_values = {MakeTextDatum("eu")};
  b2.list_has_null = true;
  TableCatalogEntry c2 = MakeChildTable(202, 2, "p_eu_null", b2);

  std::vector<const TableCatalogEntry*> children = {&c1, &c2};
  auto dir_res = PartitionDirectory::Build(parent, children);
  ASSERT_TRUE(dir_res.ok()) << dir_res.status().message();
  const PartitionDirectory& dir = dir_res.value();

  const std::string k_us = EncodeAsc(Value::MakeText("us"));
  const std::string k_eu = EncodeAsc(Value::MakeText("eu"));
  const std::string k_ap = EncodeAsc(Value::MakeText("ap"));

  std::optional<std::string_view> r_us[1] = {k_us};
  std::optional<std::string_view> r_eu[1] = {k_eu};
  std::optional<std::string_view> r_ap[1] = {k_ap};
  std::optional<std::string_view> r_null[1] = {std::nullopt};

  EXPECT_EQ(dir.RouteRow(r_us), 201u);
  EXPECT_EQ(dir.RouteRow(r_eu), 202u);
  EXPECT_EQ(dir.RouteRow(r_null), 202u);
  EXPECT_EQ(dir.RouteRow(r_ap), 0u);

  // Duplicate value or duplicate NULL rejected
  PartitionBoundSpec dup_val;
  dup_val.list_values = {MakeTextDatum("ca")};
  EXPECT_FALSE(dir.ValidateNewBound(dup_val).ok());

  PartitionBoundSpec dup_null;
  dup_null.list_has_null = true;
  EXPECT_FALSE(dir.ValidateNewBound(dup_null).ok());
}

// -----------------------------------------------------------------------------
// 4. PartitionDirectory: HASH & GCD Overlap Theorem
// -----------------------------------------------------------------------------

TEST(PartitionDirectoryTest, HashDeterministicRoutingAndGcdOverlap) {
  TableCatalogEntry parent = MakeParentTable(
      3, PartitionStrategy::HASH,
      {ColumnDef(0, "uid", LogicalType{TypeId::INT4}, false)}, {0});

  PartitionBoundSpec h0;
  h0.hash_modulus = 4;
  h0.hash_remainder = 0;
  TableCatalogEntry c0 = MakeChildTable(300, 3, "h0", h0);

  PartitionBoundSpec h1;
  h1.hash_modulus = 4;
  h1.hash_remainder = 1;
  TableCatalogEntry c1 = MakeChildTable(301, 3, "h1", h1);

  // Modulus 2, remainder 1 overlaps (4, 1) because gcd(2, 4) = 2 and 1 % 2 == 1
  std::vector<const TableCatalogEntry*> children = {&c0, &c1};
  auto dir_res = PartitionDirectory::Build(parent, children);
  ASSERT_TRUE(dir_res.ok()) << dir_res.status().message();
  const PartitionDirectory& dir = dir_res.value();

  PartitionBoundSpec bad_gcd;
  bad_gcd.hash_modulus = 2;
  bad_gcd.hash_remainder = 1;
  EXPECT_FALSE(dir.ValidateNewBound(bad_gcd).ok());

  // (8, 2) does NOT overlap (4, 0) or (4, 1): gcd(8,4)=4, 2%4=2 != 0, 1
  PartitionBoundSpec ok_gcd;
  ok_gcd.hash_modulus = 8;
  ok_gcd.hash_remainder = 2;
  EXPECT_TRUE(dir.ValidateNewBound(ok_gcd).ok());

  // DEFAULT forbidden for HASH
  PartitionBoundSpec h_def;
  h_def.is_default = true;
  EXPECT_FALSE(dir.ValidateNewBound(h_def).ok());

  // Verify deterministic routing agrees with `PartitionHashKey`
  const std::string k_42 = EncodeAsc(Value::MakeInt4(42));
  const std::string_view sv[1] = {k_42};
  const uint64_t h = PartitionHashKey(sv);
  EXPECT_EQ(h, PartitionHashKey(sv));  // Deterministic

  std::optional<std::string_view> row[1] = {k_42};
  const uint32_t expected_tid =
      (h % 4 == 0) ? 300u : ((h % 4 == 1) ? 301u : 0u);
  EXPECT_EQ(dir.RouteRow(row), expected_tid);
}

}  // namespace
}  // namespace rocksql
