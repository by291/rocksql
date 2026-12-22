// =============================================================================
// tests/unit/index_metadata_codec_test.cpp — Generated Column, Expression/
// Partial Index & IndexStats Protobuf Codec Unit Tests
// =============================================================================
//
// Validates backward-compatible Protobuf round-tripping and catalog helpers for:
//   - `ColumnDef` generated-column fields (`generated_kind`,
//     `generated_expr_sql`, `generated_ref_col_ids`)
//   - `IndexColumnDef` expression-key fields (`is_expression`, `expr_sql`,
//     `expr_type`, `referenced_col_ids`, `KeyType`)
//   - `IndexCatalogEntry` partial-predicate fields (`predicate_sql`,
//     `predicate_ref_col_ids`, `IsInlineIndex`, `IsPlainBtree`,
//     `AllReferencedColumnIds`)
//   - `TableStats::index_stats` (`IndexStats` with `indexed_row_count`,
//     `indexed_frac`, and `expr_key_stats` MCV/histogram caches)
// =============================================================================

#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_types.hpp"
#include "common/base/index_enums.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {
namespace {

TableCatalogEntry BuildSampleDocumentTable() {
  TableCatalogEntry tbl;
  tbl.table_id = 42;
  tbl.storage_id = 42;
  tbl.schema_name = "public";
  tbl.table_name = "events";
  tbl.pk_constraint_name = "events_pkey";
  tbl.schema_version = 1;
  tbl.next_col_id = 5;

  ColumnDef id_col(1, "id", LogicalType{TypeId::INT8}, /*is_nullable=*/false);
  ColumnDef doc_col(2, "doc", LogicalType{TypeId::JSONB}, /*is_nullable=*/true);
  ColumnDef active_col(3, "active", LogicalType{TypeId::BOOLEAN},
                       /*is_nullable=*/false);

  ColumnDef email_col(4, "email", LogicalType{TypeId::TEXT},
                      /*is_nullable=*/true);
  email_col.generated_kind = GeneratedKind::STORED;
  email_col.generated_expr_sql = "(doc ->> 'email')";
  email_col.generated_ref_col_ids = {2};

  tbl.columns = {id_col, doc_col, active_col, email_col};
  tbl.pk_col_indices = {0};
  return tbl;
}

TEST(IndexMetadataCodecTest, GeneratedColumnAndExprPartialIndexRoundTrip) {
  TableCatalogEntry tbl = BuildSampleDocumentTable();

  // Plain column index (verifies IsPlainBtree == true).
  IndexCatalogEntry plain_idx(
      10, tbl.table_id, "public", "idx_active", /*unique=*/false,
      std::vector<IndexColumnDef>{IndexColumnDef{2, /*is_desc=*/false}});

  // Mixed plain column + expression key + partial WHERE predicate index.
  IndexColumnDef expr_kc;
  expr_kc.col_idx = 0;
  expr_kc.is_desc = true;
  expr_kc.is_expression = true;
  expr_kc.expr_sql = "(doc ->> 'city')";
  expr_kc.expr_type = LogicalType{TypeId::TEXT};
  expr_kc.referenced_col_ids = {2};

  IndexCatalogEntry expr_partial_idx(
      11, tbl.table_id, "public", "idx_active_city", /*unique=*/true,
      std::vector<IndexColumnDef>{IndexColumnDef{0, /*is_desc=*/false},
                                  expr_kc});
  expr_partial_idx.predicate_sql = "(active = true)";
  expr_partial_idx.predicate_ref_col_ids = {3};

  tbl.indexes = {plain_idx, expr_partial_idx};

  // Verify helper classification predicates before serialization.
  EXPECT_TRUE(tbl.columns[3].IsGenerated());
  EXPECT_TRUE(tbl.columns[3].IsGeneratedStored());
  EXPECT_FALSE(tbl.columns[1].IsGenerated());

  EXPECT_TRUE(plain_idx.IsInlineIndex());
  EXPECT_TRUE(plain_idx.IsPlainBtree());
  EXPECT_FALSE(plain_idx.HasExpressions());
  EXPECT_FALSE(plain_idx.HasPredicate());

  EXPECT_TRUE(expr_partial_idx.IsInlineIndex());
  EXPECT_FALSE(expr_partial_idx.IsPlainBtree());
  EXPECT_TRUE(expr_partial_idx.HasExpressions());
  EXPECT_TRUE(expr_partial_idx.HasPredicate());
  EXPECT_EQ(expr_partial_idx.key_columns[0].KeyType(tbl),
            LogicalType{TypeId::INT8});
  EXPECT_EQ(expr_partial_idx.key_columns[1].KeyType(tbl),
            LogicalType{TypeId::TEXT});

  // Union of plain key col_id (1), expr key col_id (2), and predicate col_id (3).
  EXPECT_EQ(expr_partial_idx.AllReferencedColumnIds(tbl),
            (std::vector<uint32_t>{1, 2, 3}));

  // Protobuf round-trip.
  auto raw_res = catalog_detail::SerializeTableProto(tbl);
  ASSERT_TRUE(raw_res.ok()) << raw_res.status().message();

  auto dec_res =
      catalog_detail::DeserializeTableProto(raw_res.value(), tbl.table_id);
  ASSERT_TRUE(dec_res.ok()) << dec_res.status().message();
  const TableCatalogEntry& decoded = dec_res.value();

  ASSERT_EQ(decoded.columns.size(), 4u);
  EXPECT_EQ(decoded.columns[3].generated_kind, GeneratedKind::STORED);
  EXPECT_EQ(decoded.columns[3].generated_expr_sql,
            std::optional<std::string>("(doc ->> 'email')"));
  EXPECT_EQ(decoded.columns[3].generated_ref_col_ids,
            (std::vector<uint32_t>{2}));

  ASSERT_EQ(decoded.indexes.size(), 2u);
  EXPECT_EQ(decoded.indexes[0], plain_idx);
  EXPECT_EQ(decoded.indexes[1], expr_partial_idx);
  EXPECT_TRUE(decoded.indexes[1].key_columns[1].IsExpression());
  EXPECT_EQ(decoded.indexes[1].key_columns[1].expr_sql, "(doc ->> 'city')");
  EXPECT_EQ(decoded.indexes[1].key_columns[1].expr_type,
            LogicalType{TypeId::TEXT});
  EXPECT_EQ(decoded.indexes[1].key_columns[1].referenced_col_ids,
            (std::vector<uint32_t>{2}));
  EXPECT_EQ(decoded.indexes[1].predicate_sql,
            std::optional<std::string>("(active = true)"));
  EXPECT_EQ(decoded.indexes[1].predicate_ref_col_ids,
            (std::vector<uint32_t>{3}));
}

TEST(IndexMetadataCodecTest, TableStatsIndexStatsRoundTrip) {
  TableCatalogEntry tbl = BuildSampleDocumentTable();

  IndexColumnDef expr_kc;
  expr_kc.is_expression = true;
  expr_kc.expr_sql = "(doc ->> 'city')";
  expr_kc.expr_type = LogicalType{TypeId::TEXT};
  expr_kc.referenced_col_ids = {2};

  IndexCatalogEntry idx(
      11, tbl.table_id, "public", "idx_active_city", /*unique=*/false,
      std::vector<IndexColumnDef>{IndexColumnDef{0, false}, expr_kc});
  idx.predicate_sql = "(active = true)";
  idx.predicate_ref_col_ids = {3};
  tbl.indexes = {idx};

  TableStats stats;
  stats.table_id = tbl.table_id;
  stats.row_count = 1000;

  ColumnStats expr_cs;
  expr_cs.col_id = 1;  // key_pos 1 in idx.key_columns
  expr_cs.null_frac = 0.05;
  expr_cs.ndv = 40;
  expr_cs.avg_width = 8;
  expr_cs.min_val = Value::MakeText("Austin");
  expr_cs.max_val = Value::MakeText("Zurich");
  expr_cs.mcv = {
      McvEntry{Value::MakeText("Beijing"), 0.45},
      McvEntry{Value::MakeText("Tokyo"), 0.25},
  };
  expr_cs.histogram_bounds = {
      Value::MakeText("Austin"),
      Value::MakeText("London"),
      Value::MakeText("Zurich"),
  };

  IndexStats idx_stats;
  idx_stats.index_id = 11;
  idx_stats.indexed_row_count = 250;
  idx_stats.indexed_frac = 0.25;
  idx_stats.expr_key_stats = {expr_cs};
  stats.index_stats = {idx_stats};

  auto raw_res = catalog_detail::SerializeTableStatsProto(stats);
  ASSERT_TRUE(raw_res.ok()) << raw_res.status().message();

  auto dec_res =
      catalog_detail::DeserializeTableStatsProto(raw_res.value(), tbl);
  ASSERT_TRUE(dec_res.ok()) << dec_res.status().message();
  const TableStats& decoded = dec_res.value();

  const IndexStats* found_idx = decoded.FindIndexStats(11);
  ASSERT_NE(found_idx, nullptr);
  EXPECT_EQ(found_idx->indexed_row_count, 250u);
  EXPECT_DOUBLE_EQ(found_idx->indexed_frac, 0.25);

  const ColumnStats* found_expr_cs = decoded.FindIndexExprKeyStats(11, 1);
  ASSERT_NE(found_expr_cs, nullptr);
  EXPECT_EQ(found_expr_cs->ndv, 40u);
  EXPECT_EQ(found_expr_cs->mcv.size(), 2u);
  EXPECT_EQ(found_expr_cs->encoded_mcv_keys.size(), 2u);
  EXPECT_EQ(found_expr_cs->encoded_histogram_bounds.size(), 3u);
  EXPECT_TRUE(found_expr_cs->encoded_min_key.has_value());
  EXPECT_TRUE(found_expr_cs->encoded_max_key.has_value());
  EXPECT_EQ(decoded.FindIndexExprKeyStats(11, 0), nullptr);
  EXPECT_EQ(decoded.FindIndexStats(999), nullptr);
}

}  // namespace
}  // namespace rocksql
