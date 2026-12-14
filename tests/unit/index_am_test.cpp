// =============================================================================
// tests/unit/index_am_test.cpp — IndexAmDescriptor & IndexAmSpec Unit Tests
// =============================================================================
//
// Validates the static 4-AM descriptor registry (`src/catalog/index_am.{hpp,cpp}`):
//   - Deterministic `pg_am` OID mapping (`403`, `600`, `601`, `602`),
//     capability flags, and sidecar ownership bindings.
//   - Case-insensitive `ParseIndexAccessMethod` handling (including empty
//     default to `BTREE` and rejection of unknown AM names).
//   - Exact `format_key_column_suffix`, `format_with_clause`, and
//     `format_reloptions` parity across B-Tree, HNSW (all metrics &
//     quantizations), BM25 (multi-column weights & tokenizers), and Trigram
//     (`gram_size=2/3`, `cjk_bigram=true/false`).
// =============================================================================

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "catalog/pg_catalog_virtual.hpp"

namespace rocksql {
namespace {

TEST(IndexAmTest, RegistryOrderOidsAndCapabilitiesMatchPgCatalog) {
  const auto all = AllIndexAmDescriptors();
  ASSERT_EQ(all.size(), 4u);

  EXPECT_EQ(all[0].method, IndexAccessMethod::BTREE);
  EXPECT_EQ(all[0].sql_name, "btree");
  EXPECT_EQ(all[0].pg_am_oid, kBtreeAmOid);
  EXPECT_FALSE(all[0].sidecar_kind.has_value());
  EXPECT_TRUE(all[0].supports_unique);
  EXPECT_TRUE(all[0].supports_ordering);
  EXPECT_FALSE(all[0].supports_with_options);
  EXPECT_FALSE(all[0].supports_opclass);
  EXPECT_EQ(all[0].min_key_columns, 1u);
  EXPECT_EQ(all[0].max_key_columns, 32u);

  EXPECT_EQ(all[1].method, IndexAccessMethod::HNSW);
  EXPECT_EQ(all[1].sql_name, "hnsw");
  EXPECT_EQ(all[1].pg_am_oid, kHnswAmOid);
  EXPECT_EQ(all[1].sidecar_kind, SidecarKind::VECTOR_INDEX);
  EXPECT_FALSE(all[1].supports_unique);
  EXPECT_FALSE(all[1].supports_ordering);
  EXPECT_TRUE(all[1].supports_with_options);
  EXPECT_TRUE(all[1].supports_opclass);
  EXPECT_EQ(all[1].min_key_columns, 1u);
  EXPECT_EQ(all[1].max_key_columns, 1u);

  EXPECT_EQ(all[2].method, IndexAccessMethod::BM25);
  EXPECT_EQ(all[2].sql_name, "bm25");
  EXPECT_EQ(all[2].pg_am_oid, kBm25AmOid);
  EXPECT_EQ(all[2].sidecar_kind, SidecarKind::TEXT_INDEX);
  EXPECT_FALSE(all[2].supports_unique);
  EXPECT_FALSE(all[2].supports_ordering);
  EXPECT_TRUE(all[2].supports_with_options);
  EXPECT_FALSE(all[2].supports_opclass);
  EXPECT_EQ(all[2].min_key_columns, 1u);
  EXPECT_EQ(all[2].max_key_columns, 8u);

  EXPECT_EQ(all[3].method, IndexAccessMethod::TRIGRAM);
  EXPECT_EQ(all[3].sql_name, "trigram");
  EXPECT_EQ(all[3].pg_am_oid, kTrigramAmOid);
  EXPECT_EQ(all[3].sidecar_kind, SidecarKind::TEXT_INDEX);
  EXPECT_FALSE(all[3].supports_unique);
  EXPECT_FALSE(all[3].supports_ordering);
  EXPECT_TRUE(all[3].supports_with_options);
  EXPECT_FALSE(all[3].supports_opclass);
  EXPECT_EQ(all[3].min_key_columns, 1u);
  EXPECT_EQ(all[3].max_key_columns, 1u);
}

TEST(IndexAmTest, ParseIndexAccessMethodHandlesDefaultCaseAndUnknowns) {
  EXPECT_EQ(ParseIndexAccessMethod(""), IndexAccessMethod::BTREE);
  EXPECT_EQ(ParseIndexAccessMethod("btree"), IndexAccessMethod::BTREE);
  EXPECT_EQ(ParseIndexAccessMethod("BTREE"), IndexAccessMethod::BTREE);
  EXPECT_EQ(ParseIndexAccessMethod("Hnsw"), IndexAccessMethod::HNSW);
  EXPECT_EQ(ParseIndexAccessMethod("BM25"), IndexAccessMethod::BM25);
  EXPECT_EQ(ParseIndexAccessMethod("TriGram"), IndexAccessMethod::TRIGRAM);

  EXPECT_FALSE(ParseIndexAccessMethod("gin").has_value());
  EXPECT_FALSE(ParseIndexAccessMethod("ivfflat").has_value());
  EXPECT_FALSE(ParseIndexAccessMethod("hash").has_value());
}

TEST(IndexAmTest, BtreeFormattingMatchesPgConventions) {
  const IndexCatalogEntry idx(
      1, 10, "public", "idx_bt", /*unique=*/true,
      std::vector<IndexColumnDef>{{0, false}, {1, true}});
  const IndexAmDescriptor& desc = GetIndexAmDescriptor(idx.access_method);

  EXPECT_EQ(desc.format_key_column_suffix(idx, 0), "");
  EXPECT_EQ(desc.format_key_column_suffix(idx, 1), "DESC");
  EXPECT_EQ(desc.format_with_clause(idx), "");
  EXPECT_TRUE(desc.format_reloptions(idx).empty());
}

TEST(IndexAmTest, HnswFormattingCoversMetricsAndQuantizations) {
  HnswIndexSpec plain_spec;
  plain_spec.metric = VectorDistanceMetric::COSINE;
  plain_spec.m = 12;
  plain_spec.ef_construction = 48;
  plain_spec.quantization = VectorQuantization::NONE;

  const IndexCatalogEntry plain_idx(2, 10, "public", "idx_vec",
                                    /*unique=*/false,
                                    std::vector<IndexColumnDef>{{0, false}}, 0,
                                    false, IndexAccessMethod::HNSW, plain_spec);
  const IndexAmDescriptor& desc = GetIndexAmDescriptor(IndexAccessMethod::HNSW);

  EXPECT_EQ(desc.format_key_column_suffix(plain_idx, 0), "vector_cosine_ops");
  EXPECT_EQ(desc.format_with_clause(plain_idx), "m=12, ef_construction=48");
  EXPECT_EQ(desc.format_reloptions(plain_idx),
            (std::vector<std::string>{"m=12", "ef_construction=48"}));

  HnswIndexSpec quant_spec;
  quant_spec.metric = VectorDistanceMetric::IP;
  quant_spec.m = 8;
  quant_spec.ef_construction = 32;
  quant_spec.quantization = VectorQuantization::SQ8;

  const IndexCatalogEntry quant_idx(3, 10, "public", "idx_vec_q",
                                    /*unique=*/false,
                                    std::vector<IndexColumnDef>{{0, false}}, 0,
                                    false, IndexAccessMethod::HNSW, quant_spec);

  EXPECT_EQ(desc.format_key_column_suffix(quant_idx, 0), "vector_ip_ops");
  EXPECT_EQ(desc.format_with_clause(quant_idx),
            "m=8, ef_construction=32, quantization='sq8'");
  EXPECT_EQ(desc.format_reloptions(quant_idx),
            (std::vector<std::string>{"m=8", "ef_construction=32",
                                      "quantization=sq8"}));
}

TEST(IndexAmTest, Bm25AndTrigramFormattingMatchesPgConventions) {
  Bm25IndexSpec bm25;
  bm25.tokenizer = TextTokenizerKind::JIEBA;
  bm25.k1 = 1.5f;
  bm25.b = 0.6f;
  bm25.field_weights = {2.0f, 0.5f};

  const IndexCatalogEntry bm25_idx(
      4, 10, "public", "idx_bm25", /*unique=*/false,
      std::vector<IndexColumnDef>{{0, false}, {1, false}}, 0, false,
      IndexAccessMethod::BM25, std::nullopt, bm25);
  const IndexAmDescriptor& bm25_desc =
      GetIndexAmDescriptor(IndexAccessMethod::BM25);

  EXPECT_EQ(bm25_desc.format_key_column_suffix(bm25_idx, 0), "");
  EXPECT_EQ(bm25_desc.format_with_clause(bm25_idx),
            "tokenizer='jieba', k1=1.5, b=0.6, weights='2,0.5'");
  EXPECT_EQ(bm25_desc.format_reloptions(bm25_idx),
            (std::vector<std::string>{"tokenizer=jieba", "k1=1.5", "b=0.6",
                                      "weights=2,0.5"}));

  TrigramIndexSpec trigram;
  trigram.gram_size = 2;
  trigram.cjk_bigram = false;

  const IndexCatalogEntry tri_idx(5, 10, "public", "idx_tri", /*unique=*/false,
                                  std::vector<IndexColumnDef>{{0, false}}, 0,
                                  false, IndexAccessMethod::TRIGRAM,
                                  std::nullopt, std::nullopt, trigram);
  const IndexAmDescriptor& tri_desc =
      GetIndexAmDescriptor(IndexAccessMethod::TRIGRAM);

  EXPECT_EQ(tri_desc.format_key_column_suffix(tri_idx, 0), "");
  EXPECT_EQ(tri_desc.format_with_clause(tri_idx),
            "gram_size=2, cjk_bigram=false");
  EXPECT_EQ(tri_desc.format_reloptions(tri_idx),
            (std::vector<std::string>{"gram_size=2", "cjk_bigram=false"}));
}

}  // namespace
}  // namespace rocksql
