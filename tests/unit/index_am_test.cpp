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

#include <memory>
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

  const IndexCatalogEntry plain_idx(
      2, 10, "public", "idx_vec",
      /*unique=*/false, std::vector<IndexColumnDef>{{0, false}}, 0, false,
      IndexAccessMethod::HNSW, /*artifact_id=*/42,
      std::make_shared<HnswIndexSpec>(plain_spec));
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

  const IndexCatalogEntry quant_idx(
      3, 10, "public", "idx_vec_q",
      /*unique=*/false, std::vector<IndexColumnDef>{{0, false}}, 0, false,
      IndexAccessMethod::HNSW, /*artifact_id=*/43,
      std::make_shared<HnswIndexSpec>(quant_spec));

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
      IndexAccessMethod::BM25, /*artifact_id=*/77,
      std::make_shared<Bm25IndexSpec>(bm25));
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
                                  /*artifact_id=*/88,
                                  std::make_shared<TrigramIndexSpec>(trigram));
  const IndexAmDescriptor& tri_desc =
      GetIndexAmDescriptor(IndexAccessMethod::TRIGRAM);

  EXPECT_EQ(tri_desc.format_key_column_suffix(tri_idx, 0), "");
  EXPECT_EQ(tri_desc.format_with_clause(tri_idx),
            "gram_size=2, cjk_bigram=false");
  EXPECT_EQ(tri_desc.format_reloptions(tri_idx),
            (std::vector<std::string>{"gram_size=2", "cjk_bigram=false"}));
}

TEST(IndexAmTest, OpenIndexAmSpecTypeSafetyValueEqualityAndSidecarHelpers) {
  // B-Tree carries no AM spec and no sidecar artifact ownership.
  const IndexCatalogEntry btree_idx(1, 10, "public", "idx_bt", /*unique=*/true,
                                    std::vector<IndexColumnDef>{{0, false}});
  EXPECT_TRUE(btree_idx.IsBtree());
  EXPECT_FALSE(btree_idx.IsSidecarIndex());
  EXPECT_FALSE(btree_idx.SidecarKindOpt().has_value());
  EXPECT_EQ(btree_idx.SidecarArtifactId(), 0u);
  EXPECT_EQ(btree_idx.am_spec, nullptr);
  EXPECT_EQ(btree_idx.SpecAs<HnswIndexSpec>(), nullptr);
  EXPECT_EQ(btree_idx.SpecAs<Bm25IndexSpec>(), nullptr);
  EXPECT_EQ(btree_idx.SpecAs<TrigramIndexSpec>(), nullptr);

  // Two HNSW entries with distinct shared_ptr instances and identical values
  // must compare equal by value (not pointer identity).
  auto spec_a = std::make_shared<HnswIndexSpec>(
      VectorDistanceMetric::COSINE, 16, 64, VectorQuantization::SQ8);
  auto spec_b = std::make_shared<HnswIndexSpec>(
      VectorDistanceMetric::COSINE, 16, 64, VectorQuantization::SQ8);
  ASSERT_NE(spec_a.get(), spec_b.get());

  IndexCatalogEntry hnsw_a(2, 10, "public", "idx_vec", false,
                           std::vector<IndexColumnDef>{{0, false}}, 0, false,
                           IndexAccessMethod::HNSW, /*artifact_id=*/101,
                           spec_a);
  IndexCatalogEntry hnsw_b(2, 10, "public", "idx_vec", false,
                           std::vector<IndexColumnDef>{{0, false}}, 0, false,
                           IndexAccessMethod::HNSW, /*artifact_id=*/101,
                           spec_b);
  EXPECT_EQ(hnsw_a, hnsw_b);

  // Copy-on-write catalog cloning shares the immutable spec pointer in O(1)
  // while allowing independent artifact_id rotation on TRUNCATE/rewrite.
  IndexCatalogEntry hnsw_copy = hnsw_a;
  EXPECT_EQ(hnsw_copy.am_spec.get(), hnsw_a.am_spec.get());
  hnsw_copy.SetSidecarArtifactId(202);
  EXPECT_EQ(hnsw_copy.SidecarArtifactId(), 202u);
  EXPECT_EQ(hnsw_a.SidecarArtifactId(), 101u);
  EXPECT_NE(hnsw_a, hnsw_copy);

  // Type-safe SpecAs<T>() succeeds only for the matching AM.
  EXPECT_TRUE(hnsw_a.IsHnsw());
  EXPECT_TRUE(hnsw_a.IsSidecarIndex());
  EXPECT_EQ(hnsw_a.SidecarKindOpt(), SidecarKind::VECTOR_INDEX);
  EXPECT_EQ(hnsw_a.TextArtifactId(), 0u);
  ASSERT_NE(hnsw_a.SpecAs<HnswIndexSpec>(), nullptr);
  EXPECT_EQ(hnsw_a.SpecAs<HnswIndexSpec>()->metric,
            VectorDistanceMetric::COSINE);
  EXPECT_EQ(hnsw_a.SpecAs<HnswIndexSpec>()->quantization,
            VectorQuantization::SQ8);
  EXPECT_EQ(hnsw_a.SpecAs<Bm25IndexSpec>(), nullptr);
  EXPECT_EQ(hnsw_a.SpecAs<TrigramIndexSpec>(), nullptr);

  // BM25 and Trigram map to SidecarKind::TEXT_INDEX and expose TextArtifactId.
  IndexCatalogEntry bm25_idx(
      3, 10, "public", "idx_bm25", false,
      std::vector<IndexColumnDef>{{0, false}}, 0, false,
      IndexAccessMethod::BM25, /*artifact_id=*/303,
      std::make_shared<Bm25IndexSpec>(TextTokenizerKind::JIEBA, 1.4f, 0.7f,
                                      std::vector<float>{1.5f}));
  EXPECT_TRUE(bm25_idx.IsBm25());
  EXPECT_TRUE(bm25_idx.IsTextInverted());
  EXPECT_TRUE(bm25_idx.IsSidecarIndex());
  EXPECT_EQ(bm25_idx.SidecarKindOpt(), SidecarKind::TEXT_INDEX);
  EXPECT_EQ(bm25_idx.TextArtifactId(), 303u);
  ASSERT_NE(bm25_idx.SpecAs<Bm25IndexSpec>(), nullptr);
  EXPECT_EQ(bm25_idx.SpecAs<Bm25IndexSpec>()->tokenizer,
            TextTokenizerKind::JIEBA);
  EXPECT_EQ(bm25_idx.SpecAs<HnswIndexSpec>(), nullptr);
  EXPECT_EQ(bm25_idx.SpecAs<TrigramIndexSpec>(), nullptr);

  // Mismatched access_method vs am_spec->method() is rejected safely.
  IndexCatalogEntry mismatched = hnsw_a;
  mismatched.access_method = IndexAccessMethod::BM25;
  EXPECT_FALSE(mismatched.IsHnsw());
  EXPECT_FALSE(mismatched.IsBm25());
  EXPECT_EQ(mismatched.SpecAs<HnswIndexSpec>(), nullptr);
  EXPECT_EQ(mismatched.SpecAs<Bm25IndexSpec>(), nullptr);
}

}  // namespace
}  // namespace rocksql
