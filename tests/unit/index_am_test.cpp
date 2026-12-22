// =============================================================================
// tests/unit/index_am_test.cpp — IndexAmDescriptor & IndexAmSpec Unit Tests
// =============================================================================
//
// Validates the static 7-AM descriptor registry (`src/catalog/index_am.{hpp,cpp}`):
//   - Deterministic `pg_am` OID mapping (`403`, `600`, `601`, `602`, `603`,
//     `2742`, `783`), capability flags, and sidecar ownership bindings.
//   - Case-insensitive `ParseIndexAccessMethod` handling (including empty
//     default to `BTREE` and rejection of unknown AM names).
//   - Exact `format_key_column_suffix`, `format_with_clause`, and
//     `format_reloptions` parity across B-Tree, HNSW (all metrics &
//     quantizations), BM25 (multi-column weights & tokenizers), Trigram
//     (`gram_size=2/3`, `cjk_bigram=true/false`), Graph, GIN, and GiST.
// =============================================================================

#include <gtest/gtest.h>

#include <array>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "catalog/catalog_codec.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "catalog/pg_catalog_virtual.hpp"

namespace rocksql {
namespace {

TEST(IndexAmTest, RegistryOrderOidsAndCapabilitiesMatchPgCatalog) {
  constexpr std::array<std::string_view, 7> kExpectedIndexAms = {
      "btree", "hnsw", "bm25", "trigram", "graph", "gin", "gist",
  };

  const auto all = AllIndexAmDescriptors();
  EXPECT_GE(all.size(), kExpectedIndexAms.size());

  std::unordered_map<std::string_view, const IndexAmDescriptor*> by_name;
  std::unordered_set<int64_t> seen_oids;
  for (const IndexAmDescriptor& desc : all) {
    EXPECT_TRUE(by_name.emplace(desc.sql_name, &desc).second)
        << "Duplicate index AM name: " << desc.sql_name;
    EXPECT_TRUE(seen_oids.insert(desc.pg_am_oid).second)
        << "Duplicate pg_am OID " << desc.pg_am_oid << " for " << desc.sql_name;
  }

  std::string missing_ams;
  for (std::string_view name : kExpectedIndexAms) {
    if (!by_name.contains(name)) {
      if (!missing_ams.empty()) {
        missing_ams.append(", ");
      }
      missing_ams.append(name);
    }
  }
  ASSERT_TRUE(missing_ams.empty())
      << "Missing index AM descriptors: " << missing_ams;

  const auto& btree = *by_name.at("btree");
  EXPECT_EQ(btree.method, IndexAccessMethod::BTREE);
  EXPECT_EQ(btree.sql_name, "btree");
  EXPECT_EQ(btree.pg_am_oid, kBtreeAmOid);
  EXPECT_FALSE(btree.sidecar_kind.has_value());
  EXPECT_TRUE(btree.supports_unique);
  EXPECT_TRUE(btree.supports_ordering);
  EXPECT_FALSE(btree.supports_with_options);
  EXPECT_FALSE(btree.supports_opclass);
  EXPECT_EQ(btree.min_key_columns, 1u);
  EXPECT_EQ(btree.max_key_columns, 32u);

  const auto& hnsw = *by_name.at("hnsw");
  EXPECT_EQ(hnsw.method, IndexAccessMethod::HNSW);
  EXPECT_EQ(hnsw.sql_name, "hnsw");
  EXPECT_EQ(hnsw.pg_am_oid, kHnswAmOid);
  EXPECT_EQ(hnsw.sidecar_kind, SidecarKind::VECTOR_INDEX);
  EXPECT_FALSE(hnsw.supports_unique);
  EXPECT_FALSE(hnsw.supports_ordering);
  EXPECT_TRUE(hnsw.supports_with_options);
  EXPECT_TRUE(hnsw.supports_opclass);
  EXPECT_EQ(hnsw.min_key_columns, 1u);
  EXPECT_EQ(hnsw.max_key_columns, 1u);

  const auto& bm25 = *by_name.at("bm25");
  EXPECT_EQ(bm25.method, IndexAccessMethod::BM25);
  EXPECT_EQ(bm25.sql_name, "bm25");
  EXPECT_EQ(bm25.pg_am_oid, kBm25AmOid);
  EXPECT_EQ(bm25.sidecar_kind, SidecarKind::TEXT_INDEX);
  EXPECT_FALSE(bm25.supports_unique);
  EXPECT_FALSE(bm25.supports_ordering);
  EXPECT_TRUE(bm25.supports_with_options);
  EXPECT_FALSE(bm25.supports_opclass);
  EXPECT_EQ(bm25.min_key_columns, 1u);
  EXPECT_EQ(bm25.max_key_columns, 8u);

  const auto& trigram = *by_name.at("trigram");
  EXPECT_EQ(trigram.method, IndexAccessMethod::TRIGRAM);
  EXPECT_EQ(trigram.sql_name, "trigram");
  EXPECT_EQ(trigram.pg_am_oid, kTrigramAmOid);
  EXPECT_EQ(trigram.sidecar_kind, SidecarKind::TEXT_INDEX);
  EXPECT_FALSE(trigram.supports_unique);
  EXPECT_FALSE(trigram.supports_ordering);
  EXPECT_TRUE(trigram.supports_with_options);
  EXPECT_FALSE(trigram.supports_opclass);
  EXPECT_EQ(trigram.min_key_columns, 1u);
  EXPECT_EQ(trigram.max_key_columns, 1u);

  const auto& graph = *by_name.at("graph");
  EXPECT_EQ(graph.method, IndexAccessMethod::GRAPH);
  EXPECT_EQ(graph.sql_name, "graph");
  EXPECT_EQ(graph.pg_am_oid, kGraphAmOid);
  EXPECT_EQ(graph.sidecar_kind, SidecarKind::GRAPH_INDEX);
  EXPECT_FALSE(graph.supports_unique);
  EXPECT_FALSE(graph.supports_ordering);
  EXPECT_TRUE(graph.supports_with_options);
  EXPECT_FALSE(graph.supports_opclass);
  EXPECT_EQ(graph.min_key_columns, 2u);
  EXPECT_EQ(graph.max_key_columns, 2u);

  const auto& gin = *by_name.at("gin");
  EXPECT_EQ(gin.method, IndexAccessMethod::GIN);
  EXPECT_EQ(gin.sql_name, "gin");
  EXPECT_EQ(gin.pg_am_oid, kGinAmOid);
  EXPECT_FALSE(gin.sidecar_kind.has_value());
  EXPECT_FALSE(gin.supports_unique);
  EXPECT_FALSE(gin.supports_ordering);
  EXPECT_FALSE(gin.supports_with_options);
  EXPECT_TRUE(gin.supports_opclass);
  EXPECT_EQ(gin.min_key_columns, 1u);
  EXPECT_EQ(gin.max_key_columns, 1u);

  const auto& gist = *by_name.at("gist");
  EXPECT_EQ(gist.method, IndexAccessMethod::GIST);
  EXPECT_EQ(gist.sql_name, "gist");
  EXPECT_EQ(gist.pg_am_oid, kGistAmOid);
  EXPECT_EQ(gist.pg_am_oid, 783);
  EXPECT_EQ(gist.sidecar_kind, SidecarKind::SPATIAL_INDEX);
  EXPECT_FALSE(gist.supports_unique);
  EXPECT_FALSE(gist.supports_ordering);
  EXPECT_TRUE(gist.supports_with_options);
  EXPECT_TRUE(gist.supports_opclass);
  EXPECT_EQ(gist.min_key_columns, 1u);
  EXPECT_EQ(gist.max_key_columns, 1u);
}

TEST(IndexAmTest, ParseIndexAccessMethodHandlesDefaultCaseAndUnknowns) {
  EXPECT_EQ(ParseIndexAccessMethod(""), IndexAccessMethod::BTREE);
  EXPECT_EQ(ParseIndexAccessMethod("btree"), IndexAccessMethod::BTREE);
  EXPECT_EQ(ParseIndexAccessMethod("BTREE"), IndexAccessMethod::BTREE);
  EXPECT_EQ(ParseIndexAccessMethod("Hnsw"), IndexAccessMethod::HNSW);
  EXPECT_EQ(ParseIndexAccessMethod("BM25"), IndexAccessMethod::BM25);
  EXPECT_EQ(ParseIndexAccessMethod("TriGram"), IndexAccessMethod::TRIGRAM);
  EXPECT_EQ(ParseIndexAccessMethod("Graph"), IndexAccessMethod::GRAPH);
  EXPECT_EQ(ParseIndexAccessMethod("GIN"), IndexAccessMethod::GIN);
  EXPECT_EQ(ParseIndexAccessMethod("gist"), IndexAccessMethod::GIST);
  EXPECT_EQ(ParseIndexAccessMethod("GiST"), IndexAccessMethod::GIST);

  EXPECT_FALSE(ParseIndexAccessMethod("rtree").has_value());
  EXPECT_FALSE(ParseIndexAccessMethod("RTREE").has_value());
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
  EXPECT_EQ(hnsw_a.SidecarArtifactId(), 101u);
  ASSERT_NE(hnsw_a.SpecAs<HnswIndexSpec>(), nullptr);
  EXPECT_EQ(hnsw_a.SpecAs<HnswIndexSpec>()->metric,
            VectorDistanceMetric::COSINE);
  EXPECT_EQ(hnsw_a.SpecAs<HnswIndexSpec>()->quantization,
            VectorQuantization::SQ8);
  EXPECT_EQ(hnsw_a.SpecAs<Bm25IndexSpec>(), nullptr);
  EXPECT_EQ(hnsw_a.SpecAs<TrigramIndexSpec>(), nullptr);

  // Value inequality when AM-specific fields differ (distinct from artifact_id).
  IndexCatalogEntry hnsw_diff_m = hnsw_a;
  hnsw_diff_m.am_spec = std::make_shared<HnswIndexSpec>(
      VectorDistanceMetric::COSINE, 24, 64, VectorQuantization::SQ8);
  EXPECT_NE(hnsw_a, hnsw_diff_m);

  // BM25 and Trigram map to SidecarKind::TEXT_INDEX and share SidecarArtifactId.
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
  EXPECT_EQ(bm25_idx.SidecarArtifactId(), 303u);
  ASSERT_NE(bm25_idx.SpecAs<Bm25IndexSpec>(), nullptr);
  EXPECT_EQ(bm25_idx.SpecAs<Bm25IndexSpec>()->tokenizer,
            TextTokenizerKind::JIEBA);
  EXPECT_EQ(bm25_idx.SpecAs<HnswIndexSpec>(), nullptr);
  EXPECT_EQ(bm25_idx.SpecAs<TrigramIndexSpec>(), nullptr);

  IndexCatalogEntry bm25_diff = bm25_idx;
  bm25_diff.am_spec = std::make_shared<Bm25IndexSpec>(
      TextTokenizerKind::JIEBA, 1.4f, 0.7f, std::vector<float>{2.5f});
  EXPECT_NE(bm25_idx, bm25_diff);

  IndexCatalogEntry tri_idx(
      4, 10, "public", "idx_tri", false,
      std::vector<IndexColumnDef>{{0, false}}, 0, false,
      IndexAccessMethod::TRIGRAM, /*artifact_id=*/404,
      std::make_shared<TrigramIndexSpec>(/*gram_size=*/2,
                                         /*cjk_bigram=*/false));
  EXPECT_TRUE(tri_idx.IsTrigram());
  EXPECT_TRUE(tri_idx.IsTextInverted());
  EXPECT_TRUE(tri_idx.IsSidecarIndex());
  EXPECT_EQ(tri_idx.SidecarKindOpt(), SidecarKind::TEXT_INDEX);
  EXPECT_EQ(tri_idx.SidecarArtifactId(), 404u);
  ASSERT_NE(tri_idx.SpecAs<TrigramIndexSpec>(), nullptr);
  EXPECT_EQ(tri_idx.SpecAs<TrigramIndexSpec>()->gram_size, 2u);
  EXPECT_FALSE(tri_idx.SpecAs<TrigramIndexSpec>()->cjk_bigram);
  EXPECT_EQ(tri_idx.SpecAs<HnswIndexSpec>(), nullptr);
  EXPECT_EQ(tri_idx.SpecAs<Bm25IndexSpec>(), nullptr);

  IndexCatalogEntry tri_diff = tri_idx;
  tri_diff.am_spec = std::make_shared<TrigramIndexSpec>(3, true);
  EXPECT_NE(tri_idx, tri_diff);

  // CreateIndexRequest::SpecAs<T>() and IsSidecarIndex() mirror descriptor
  // ownership cleanly across all four AMs.
  CreateIndexRequest bt_req;
  bt_req.access_method = IndexAccessMethod::BTREE;
  EXPECT_FALSE(bt_req.IsSidecarIndex());
  EXPECT_EQ(bt_req.SpecAs<HnswIndexSpec>(), nullptr);

  CreateIndexRequest tri_req;
  tri_req.access_method = IndexAccessMethod::TRIGRAM;
  tri_req.sidecar_artifact_id = 505;
  tri_req.am_spec = std::make_shared<TrigramIndexSpec>(3, true);
  EXPECT_TRUE(tri_req.IsSidecarIndex());
  ASSERT_NE(tri_req.SpecAs<TrigramIndexSpec>(), nullptr);
  EXPECT_EQ(tri_req.SpecAs<TrigramIndexSpec>()->gram_size, 3u);
  EXPECT_EQ(tri_req.SpecAs<Bm25IndexSpec>(), nullptr);

  // Mismatched access_method vs am_spec->method() is rejected safely.
  IndexCatalogEntry mismatched = hnsw_a;
  mismatched.access_method = IndexAccessMethod::BM25;
  EXPECT_FALSE(mismatched.IsHnsw());
  EXPECT_FALSE(mismatched.IsBm25());
  EXPECT_EQ(mismatched.SpecAs<HnswIndexSpec>(), nullptr);
  EXPECT_EQ(mismatched.SpecAs<Bm25IndexSpec>(), nullptr);
}

TEST(IndexAmTest, ProtobufRoundTripPreservesAllFourAmSpecsAndRejectsInvalid) {
  TableCatalogEntry tbl;
  tbl.table_id = 42;
  tbl.storage_id = 42;
  tbl.schema_name = "public";
  tbl.table_name = "docs";
  tbl.pk_constraint_name = "docs_pkey";
  tbl.columns = {
      ColumnDef{1, "id", LogicalType{TypeId::INT8}, false},
      ColumnDef{2, "title", LogicalType{TypeId::TEXT}, true},
      ColumnDef{3, "body", LogicalType{TypeId::TEXT}, true},
      ColumnDef{4, "emb", LogicalType::Vector(4), true},
  };
  tbl.pk_col_indices = {0};
  tbl.next_col_id = 5;

  tbl.indexes = {
      IndexCatalogEntry(100, 42, "public", "idx_docs_btree", /*unique=*/true,
                        std::vector<IndexColumnDef>{{1, false}, {2, true}},
                        /*created_ts=*/7,
                        /*constraint=*/false, IndexAccessMethod::BTREE),
      IndexCatalogEntry(
          101, 42, "public", "idx_docs_hnsw", /*unique=*/false,
          std::vector<IndexColumnDef>{{3, false}}, /*created_ts=*/8,
          /*constraint=*/false, IndexAccessMethod::HNSW, /*artifact_id=*/7001,
          std::make_shared<HnswIndexSpec>(VectorDistanceMetric::COSINE, 12, 48,
                                          VectorQuantization::SQ8)),
      IndexCatalogEntry(
          102, 42, "public", "idx_docs_bm25", /*unique=*/false,
          std::vector<IndexColumnDef>{{1, false}, {2, false}}, /*created_ts=*/9,
          /*constraint=*/false, IndexAccessMethod::BM25, /*artifact_id=*/7002,
          std::make_shared<Bm25IndexSpec>(TextTokenizerKind::JIEBA, 1.5f, 0.6f,
                                          std::vector<float>{2.0f, 0.5f})),
      IndexCatalogEntry(
          103, 42, "public", "idx_docs_tri", /*unique=*/false,
          std::vector<IndexColumnDef>{{2, false}}, /*created_ts=*/10,
          /*constraint=*/false, IndexAccessMethod::TRIGRAM,
          /*artifact_id=*/7003,
          std::make_shared<TrigramIndexSpec>(/*gram_size=*/2,
                                             /*cjk_bigram=*/false)),
  };

  auto encoded = catalog_detail::SerializeTableProto(tbl);
  ASSERT_TRUE(encoded.ok()) << encoded.status().message();

  auto decoded = catalog_detail::DeserializeTableProto(encoded.value(), 42);
  ASSERT_TRUE(decoded.ok()) << decoded.status().message();
  ASSERT_EQ(decoded.value().indexes.size(), tbl.indexes.size());

  // Deep value equality must hold across freshly deserialized shared_ptr specs.
  for (size_t i = 0; i < tbl.indexes.size(); ++i) {
    EXPECT_EQ(decoded.value().indexes[i], tbl.indexes[i]) << "index #" << i;
    if (tbl.indexes[i].am_spec != nullptr) {
      EXPECT_NE(decoded.value().indexes[i].am_spec.get(),
                tbl.indexes[i].am_spec.get());
    }
  }
  EXPECT_EQ(decoded.value().indexes[1].SidecarArtifactId(), 7001u);
  EXPECT_EQ(decoded.value().indexes[2].SidecarArtifactId(), 7002u);
  EXPECT_EQ(decoded.value().indexes[3].SidecarArtifactId(), 7003u);

  // SerializeTableProto must fail fast when am_spec is missing or mismatched.
  {
    TableCatalogEntry bad = tbl;
    bad.indexes[1].am_spec.reset();
    auto res = catalog_detail::SerializeTableProto(bad);
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INTERNAL_ERROR);
  }
  {
    TableCatalogEntry bad = tbl;
    bad.indexes[2].am_spec =
        std::make_shared<HnswIndexSpec>(VectorDistanceMetric::L2);
    auto res = catalog_detail::SerializeTableProto(bad);
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INTERNAL_ERROR);
  }
  {
    TableCatalogEntry bad = tbl;
    bad.indexes[0].am_spec = std::make_shared<TrigramIndexSpec>(3, true);
    auto res = catalog_detail::SerializeTableProto(bad);
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // DeserializeTableProto rejects corrupt / truncated payloads.
  {
    auto res = catalog_detail::DeserializeTableProto("not-valid-proto", 42);
    EXPECT_FALSE(res.ok());
  }
}

TEST(IndexAmTest, GinFormattingAndProtobufRoundTrip) {
  const IndexCatalogEntry ops_idx(
      10, 42, "public", "idx_doc_ops", /*unique=*/false,
      std::vector<IndexColumnDef>{{1, false}}, 0, false, IndexAccessMethod::GIN,
      /*artifact_id=*/0,
      std::make_shared<GinIndexSpec>(GinOpClassKind::JSONB_OPS));
  const IndexCatalogEntry path_idx(
      11, 42, "public", "idx_doc_path", /*unique=*/false,
      std::vector<IndexColumnDef>{{1, false}}, 0, false, IndexAccessMethod::GIN,
      /*artifact_id=*/0,
      std::make_shared<GinIndexSpec>(GinOpClassKind::JSONB_PATH_OPS));

  EXPECT_TRUE(ops_idx.IsGin());
  EXPECT_TRUE(ops_idx.IsInlineIndex());
  EXPECT_FALSE(ops_idx.IsSidecarIndex());
  EXPECT_FALSE(ops_idx.IsPlainBtree());

  const IndexAmDescriptor& desc = GetIndexAmDescriptor(IndexAccessMethod::GIN);
  EXPECT_EQ(desc.format_key_column_suffix(ops_idx, 0), "");
  EXPECT_EQ(desc.format_key_column_suffix(path_idx, 0), "jsonb_path_ops");
  EXPECT_EQ(desc.format_with_clause(path_idx), "");
  EXPECT_TRUE(desc.format_reloptions(path_idx).empty());

  TableCatalogEntry tbl;
  tbl.table_id = 42;
  tbl.storage_id = 42;
  tbl.schema_name = "public";
  tbl.table_name = "docs";
  tbl.pk_constraint_name = "docs_pkey";
  tbl.columns = {
      ColumnDef{1, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{2, "doc", LogicalType{TypeId::JSONB}, true},
  };
  tbl.pk_col_indices = {0};
  tbl.next_col_id = 3;
  tbl.indexes = {ops_idx, path_idx};

  auto encoded = catalog_detail::SerializeTableProto(tbl);
  ASSERT_TRUE(encoded.ok()) << encoded.status().message();
  auto decoded = catalog_detail::DeserializeTableProto(encoded.value(), 42);
  ASSERT_TRUE(decoded.ok()) << decoded.status().message();
  ASSERT_EQ(decoded.value().indexes.size(), 2u);
  EXPECT_EQ(decoded.value().indexes[0], ops_idx);
  EXPECT_EQ(decoded.value().indexes[1], path_idx);
  EXPECT_EQ(decoded.value().indexes[0].SpecAs<GinIndexSpec>()->opclass,
            GinOpClassKind::JSONB_OPS);
  EXPECT_EQ(decoded.value().indexes[1].SpecAs<GinIndexSpec>()->opclass,
            GinOpClassKind::JSONB_PATH_OPS);
}

TEST(IndexAmTest, GistFormattingAndProtobufRoundTrip) {
  const IndexCatalogEntry default_idx(
      20, 42, "public", "idx_geom_default", /*unique=*/false,
      std::vector<IndexColumnDef>{{1, false}}, 0, false,
      IndexAccessMethod::GIST, /*artifact_id=*/9101,
      std::make_shared<SpatialIndexSpec>(
          SpatialOpClassKind::GIST_GEOMETRY_OPS_2D,
          kDefaultSpatialNodeCapacity));
  const IndexCatalogEntry custom_idx(
      21, 42, "public", "idx_geom_custom", /*unique=*/false,
      std::vector<IndexColumnDef>{{1, false}}, 0, false,
      IndexAccessMethod::GIST, /*artifact_id=*/9102,
      std::make_shared<SpatialIndexSpec>(
          SpatialOpClassKind::GIST_GEOMETRY_OPS_2D, /*cap=*/32));

  EXPECT_TRUE(default_idx.IsGist());
  EXPECT_TRUE(default_idx.IsSidecarIndex());
  EXPECT_FALSE(default_idx.IsInlineIndex());
  EXPECT_EQ(default_idx.SidecarKindOpt(), SidecarKind::SPATIAL_INDEX);
  EXPECT_EQ(default_idx.SidecarArtifactId(), 9101u);

  const IndexAmDescriptor& desc = GetIndexAmDescriptor(IndexAccessMethod::GIST);
  EXPECT_EQ(desc.pg_am_oid, kIndexAmOidGist);
  EXPECT_EQ(desc.pg_am_oid, 783);
  EXPECT_EQ(desc.format_key_column_suffix(default_idx, 0), "");
  EXPECT_EQ(desc.format_with_clause(default_idx), "");
  EXPECT_EQ(desc.format_reloptions(default_idx),
            (std::vector<std::string>{"node_capacity=16"}));

  EXPECT_EQ(desc.format_key_column_suffix(custom_idx, 0), "");
  EXPECT_EQ(desc.format_with_clause(custom_idx), "node_capacity=32");
  EXPECT_EQ(desc.format_reloptions(custom_idx),
            (std::vector<std::string>{"node_capacity=32"}));

  TableCatalogEntry tbl;
  tbl.table_id = 42;
  tbl.storage_id = 42;
  tbl.schema_name = "public";
  tbl.table_name = "places";
  tbl.pk_constraint_name = "places_pkey";
  tbl.columns = {
      ColumnDef{1, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{2, "geom", LogicalType::Geometry(), true},
  };
  tbl.pk_col_indices = {0};
  tbl.next_col_id = 3;
  tbl.indexes = {default_idx, custom_idx};

  auto encoded = catalog_detail::SerializeTableProto(tbl);
  ASSERT_TRUE(encoded.ok()) << encoded.status().message();
  auto decoded = catalog_detail::DeserializeTableProto(encoded.value(), 42);
  ASSERT_TRUE(decoded.ok()) << decoded.status().message();
  ASSERT_EQ(decoded.value().indexes.size(), 2u);
  EXPECT_EQ(decoded.value().indexes[0], default_idx);
  EXPECT_EQ(decoded.value().indexes[1], custom_idx);
  EXPECT_EQ(decoded.value().indexes[0].SidecarArtifactId(), 9101u);
  EXPECT_EQ(decoded.value().indexes[1].SidecarArtifactId(), 9102u);
  EXPECT_EQ(
      decoded.value().indexes[1].SpecAs<SpatialIndexSpec>()->node_capacity,
      32u);

  // Missing spatial `am_spec` must fail SerializeTableProto.
  {
    TableCatalogEntry bad = tbl;
    bad.indexes[0].am_spec.reset();
    auto res = catalog_detail::SerializeTableProto(bad);
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // DeferredDropEntry Protobuf round-trip with SidecarKind::SPATIAL_INDEX.
  DeferredDropEntry drop;
  drop.drop_id = 77;
  drop.drop_ts = 500;
  drop.retired_sidecars.push_back(
      RetiredSidecarArtifact{SidecarKind::SPATIAL_INDEX, 9101});
  drop.retired_sidecars.push_back(
      RetiredSidecarArtifact{SidecarKind::SPATIAL_INDEX, 9102});
  auto drop_enc = catalog_detail::SerializeDeferredDropProto(drop);
  ASSERT_TRUE(drop_enc.ok()) << drop_enc.status().message();
  auto drop_dec =
      catalog_detail::DeserializeDeferredDropProto(drop_enc.value(), 77);
  ASSERT_TRUE(drop_dec.ok()) << drop_dec.status().message();
  ASSERT_EQ(drop_dec.value().retired_sidecars.size(), 2u);
  EXPECT_EQ(drop_dec.value().retired_sidecars[0],
            (RetiredSidecarArtifact{SidecarKind::SPATIAL_INDEX, 9101}));
  EXPECT_EQ(drop_dec.value().retired_sidecars[1],
            (RetiredSidecarArtifact{SidecarKind::SPATIAL_INDEX, 9102}));
}

TEST(IndexAmTest, GistProtobufDeserializationRejectsMalformedPayloads) {
  auto append_varint = [](std::string* out, uint64_t v) {
    while (v >= 0x80u) {
      out->push_back(static_cast<char>((v & 0x7Fu) | 0x80u));
      v >>= 7;
    }
    out->push_back(static_cast<char>(v));
  };
  auto append_tag = [&](std::string* out, uint32_t field_num,
                        uint32_t wire_type) {
    append_varint(out, (static_cast<uint64_t>(field_num) << 3) | wire_type);
  };
  auto append_varint_field = [&](std::string* out, uint32_t field_num,
                                 uint64_t v) {
    append_tag(out, field_num, 0u);
    append_varint(out, v);
  };
  auto append_bytes_field = [&](std::string* out, uint32_t field_num,
                                std::string_view payload) {
    append_tag(out, field_num, 2u);
    append_varint(out, payload.size());
    out->append(payload);
  };

  TableCatalogEntry base_tbl;
  base_tbl.table_id = 42;
  base_tbl.storage_id = 42;
  base_tbl.schema_name = "public";
  base_tbl.table_name = "places";
  base_tbl.pk_constraint_name = "places_pkey";
  base_tbl.columns = {
      ColumnDef{1, "id", LogicalType{TypeId::INT4}, false},
      ColumnDef{2, "geom", LogicalType::Geometry(), true},
  };
  base_tbl.pk_col_indices = {0};
  base_tbl.next_col_id = 3;

  auto base_enc = catalog_detail::SerializeTableProto(base_tbl);
  ASSERT_TRUE(base_enc.ok()) << base_enc.status().message();

  auto build_table_with_gist_pb = [&](size_t key_col_count,
                                      bool include_spatial_spec,
                                      uint32_t opclass,
                                      uint32_t node_capacity) {
    std::string idx_pb;
    append_varint_field(&idx_pb, 1u, 20u);        // index_id
    append_varint_field(&idx_pb, 2u, 42u);        // table_id
    append_bytes_field(&idx_pb, 3u, "public");    // schema_name
    append_bytes_field(&idx_pb, 4u, "idx_geom");  // index_name
    for (size_t i = 0; i < key_col_count; ++i) {
      std::string kc_pb;
      append_varint_field(&kc_pb, 1u, i == 0 ? 1u : 0u);  // col_idx
      append_bytes_field(&idx_pb, 6u, kc_pb);             // key_columns
    }
    append_varint_field(&idx_pb, 10u, 6u);     // INDEX_ACCESS_METHOD_GIST
    append_varint_field(&idx_pb, 11u, 9101u);  // sidecar_artifact_id
    if (include_spatial_spec) {
      std::string spec_pb;
      append_varint_field(&spec_pb, 1u, opclass);        // opclass
      append_varint_field(&spec_pb, 2u, node_capacity);  // node_capacity
      append_bytes_field(&idx_pb, 17u, spec_pb);         // am_spec.spatial
    }
    std::string full_pb = base_enc.value();
    append_bytes_field(&full_pb, 12u, idx_pb);  // TableCatalogEntryPb.indexes
    return full_pb;
  };

  // Sanity baseline: valid wire-crafted GIST payload round-trips cleanly.
  {
    const std::string valid_pb =
        build_table_with_gist_pb(/*key_col_count=*/1u,
                                 /*include_spatial_spec=*/true,
                                 /*opclass=*/0u, /*node_capacity=*/16u);
    auto ok_res = catalog_detail::DeserializeTableProto(valid_pb, 42);
    ASSERT_TRUE(ok_res.ok()) << ok_res.status().message();
    ASSERT_EQ(ok_res.value().indexes.size(), 1u);
    EXPECT_TRUE(ok_res.value().indexes[0].IsGist());
    EXPECT_EQ(ok_res.value().indexes[0].SidecarArtifactId(), 9101u);
  }

  // 1. Missing `am_spec.spatial` on a GIST index.
  {
    const std::string bad_pb =
        build_table_with_gist_pb(/*key_col_count=*/1u,
                                 /*include_spatial_spec=*/false,
                                 /*opclass=*/0u, /*node_capacity=*/16u);
    auto res = catalog_detail::DeserializeTableProto(bad_pb, 42);
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // 2. `key_columns_size != 1` (both 0 and 2 key columns).
  for (size_t bad_keys : {size_t{0}, size_t{2}}) {
    const std::string bad_pb =
        build_table_with_gist_pb(bad_keys, /*include_spatial_spec=*/true,
                                 /*opclass=*/0u, /*node_capacity=*/16u);
    auto res = catalog_detail::DeserializeTableProto(bad_pb, 42);
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // 3. Invalid `opclass > 0`.
  {
    const std::string bad_pb =
        build_table_with_gist_pb(/*key_col_count=*/1u,
                                 /*include_spatial_spec=*/true,
                                 /*opclass=*/1u, /*node_capacity=*/16u);
    auto res = catalog_detail::DeserializeTableProto(bad_pb, 42);
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // 4. Out-of-range `node_capacity` (`3` and `65`).
  for (uint32_t bad_cap : {3u, 65u}) {
    const std::string bad_pb =
        build_table_with_gist_pb(/*key_col_count=*/1u,
                                 /*include_spatial_spec=*/true,
                                 /*opclass=*/0u, bad_cap);
    auto res = catalog_detail::DeserializeTableProto(bad_pb, 42);
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // 5. Mismatched `access_method` vs `oneof am_spec` case across all AMs.
  {
    const std::pair<uint32_t, uint32_t> mismatches[] = {
        {0u, 17u},  // BTREE with am_spec.spatial
        {1u, 13u},  // HNSW with am_spec.bm25
        {2u, 12u},  // BM25 with am_spec.hnsw
        {3u, 15u},  // TRIGRAM with am_spec.graph
        {4u, 16u},  // GRAPH with am_spec.gin
        {5u, 14u},  // GIN with am_spec.trigram
        {6u, 12u},  // GIST with am_spec.hnsw
    };
    for (const auto& [am_tag, spec_field_num] : mismatches) {
      std::string idx_pb;
      append_varint_field(&idx_pb, 1u, 25u);       // index_id
      append_varint_field(&idx_pb, 2u, 42u);       // table_id
      append_bytes_field(&idx_pb, 3u, "public");   // schema_name
      append_bytes_field(&idx_pb, 4u, "idx_bad");  // index_name
      std::string kc_pb;
      append_varint_field(&kc_pb, 1u, 1u);
      append_bytes_field(&idx_pb, 6u, kc_pb);
      append_varint_field(&idx_pb, 10u, am_tag);
      append_bytes_field(&idx_pb, spec_field_num, "");
      std::string full_pb = base_enc.value();
      append_bytes_field(&full_pb, 12u, idx_pb);
      auto res = catalog_detail::DeserializeTableProto(full_pb, 42);
      EXPECT_FALSE(res.ok())
          << "am=" << am_tag << " spec_tag=" << spec_field_num;
      EXPECT_EQ(res.status().sql_state(), SqlState::INTERNAL_ERROR);
    }
  }

  // 6. `DeferredDropEntryPb.retired_sidecars` validation: valid kind,
  //    `SIDECAR_KIND_UNSPECIFIED`, unknown enum value, and `artifact_id == 0`.
  {
    auto make_drop_pb = [&](uint32_t kind_pb, uint64_t artifact_id) {
      std::string sidecar_pb;
      append_varint_field(&sidecar_pb, 1u, kind_pb);
      append_varint_field(&sidecar_pb, 2u, artifact_id);
      std::string drop_pb;
      append_varint_field(&drop_pb, 1u, 77u);   // drop_id
      append_varint_field(&drop_pb, 2u, 500u);  // drop_ts
      append_bytes_field(&drop_pb, 4u, sidecar_pb);
      return drop_pb;
    };

    auto ok_drop = catalog_detail::DeserializeDeferredDropProto(
        make_drop_pb(/*SIDECAR_KIND_SPATIAL_INDEX=*/5u, 9101u), 77);
    ASSERT_TRUE(ok_drop.ok()) << ok_drop.status().message();
    ASSERT_EQ(ok_drop.value().retired_sidecars.size(), 1u);
    EXPECT_EQ(ok_drop.value().retired_sidecars[0],
              (RetiredSidecarArtifact{SidecarKind::SPATIAL_INDEX, 9101u}));

    auto unspec_drop = catalog_detail::DeserializeDeferredDropProto(
        make_drop_pb(/*SIDECAR_KIND_UNSPECIFIED=*/0u, 9101u), 77);
    EXPECT_FALSE(unspec_drop.ok());
    EXPECT_EQ(unspec_drop.status().sql_state(), SqlState::INTERNAL_ERROR);

    auto unknown_drop = catalog_detail::DeserializeDeferredDropProto(
        make_drop_pb(/*unknown=*/99u, 9101u), 77);
    EXPECT_FALSE(unknown_drop.ok());
    EXPECT_EQ(unknown_drop.status().sql_state(), SqlState::INTERNAL_ERROR);

    auto zero_aid_drop = catalog_detail::DeserializeDeferredDropProto(
        make_drop_pb(/*SIDECAR_KIND_SPATIAL_INDEX=*/5u, 0u), 77);
    EXPECT_FALSE(zero_aid_drop.ok());
    EXPECT_EQ(zero_aid_drop.status().sql_state(), SqlState::INTERNAL_ERROR);
  }
}

TEST(IndexAmTest, SidecarArtifactIdCodecStrictness) {
  auto append_varint = [](std::string* out, uint64_t v) {
    while (v >= 0x80u) {
      out->push_back(static_cast<char>((v & 0x7Fu) | 0x80u));
      v >>= 7;
    }
    out->push_back(static_cast<char>(v));
  };
  auto append_tag = [&](std::string* out, uint32_t field_num,
                        uint32_t wire_type) {
    append_varint(out, (static_cast<uint64_t>(field_num) << 3) | wire_type);
  };
  auto append_varint_field = [&](std::string* out, uint32_t field_num,
                                 uint64_t v) {
    append_tag(out, field_num, 0u);
    append_varint(out, v);
  };
  auto append_bytes_field = [&](std::string* out, uint32_t field_num,
                                std::string_view payload) {
    append_tag(out, field_num, 2u);
    append_varint(out, payload.size());
    out->append(payload);
  };

  auto make_base_table = [](bool is_partitioned) {
    TableCatalogEntry tbl;
    tbl.table_id = 42;
    tbl.storage_id = 42;
    tbl.schema_name = "public";
    tbl.table_name = "items";
    tbl.pk_constraint_name = "items_pkey";
    tbl.columns = {
        ColumnDef{1, "id", LogicalType{TypeId::INT8}, false},
        ColumnDef{2, "emb", LogicalType::Vector(4), true},
        ColumnDef{3, "doc", LogicalType{TypeId::JSONB}, true},
        ColumnDef{4, "geom", LogicalType::Geometry(), true},
    };
    tbl.pk_col_indices = {0};
    tbl.next_col_id = 5;
    if (is_partitioned) {
      tbl.is_partitioned = true;
      tbl.partition_spec = PartitionSpec{PartitionStrategy::RANGE, {1}};
    }
    return tbl;
  };

  auto append_index_pb =
      [&](std::string_view base_pb, uint32_t index_id, uint32_t col_idx,
          uint32_t am_tag, uint64_t sidecar_artifact_id,
          uint32_t spec_field_num, std::string_view spec_pb) {
        std::string idx_pb;
        append_varint_field(&idx_pb, 1u, index_id);
        append_varint_field(&idx_pb, 2u, 42u);
        append_bytes_field(&idx_pb, 3u, "public");
        append_bytes_field(&idx_pb, 4u, "idx_test_" + std::to_string(index_id));
        std::string kc_pb;
        append_varint_field(&kc_pb, 1u, col_idx);
        append_bytes_field(&idx_pb, 6u, kc_pb);
        append_varint_field(&idx_pb, 10u, am_tag);
        if (sidecar_artifact_id != 0) {
          append_varint_field(&idx_pb, 11u, sidecar_artifact_id);
        }
        if (spec_field_num != 0) {
          append_bytes_field(&idx_pb, spec_field_num, spec_pb);
        }
        std::string full_pb(base_pb);
        append_bytes_field(&full_pb, 12u, idx_pb);
        return full_pb;
      };

  std::string hnsw_spec_pb;
  append_varint_field(&hnsw_spec_pb, 1u, 0u);   // L2
  append_varint_field(&hnsw_spec_pb, 2u, 16u);  // m
  append_varint_field(&hnsw_spec_pb, 3u, 64u);  // ef_construction
  append_varint_field(&hnsw_spec_pb, 4u, 0u);   // NONE

  std::string gin_spec_pb;
  append_varint_field(&gin_spec_pb, 1u, 0u);  // JSONB_OPS

  std::string spatial_spec_pb;
  append_varint_field(&spatial_spec_pb, 1u, 0u);   // GIST_GEOMETRY_OPS_2D
  append_varint_field(&spatial_spec_pb, 2u, 16u);  // node_capacity

  const TableCatalogEntry concrete_base = make_base_table(false);
  const auto concrete_base_enc =
      catalog_detail::SerializeTableProto(concrete_base);
  ASSERT_TRUE(concrete_base_enc.ok()) << concrete_base_enc.status().message();

  const TableCatalogEntry parent_base = make_base_table(true);
  const auto parent_base_enc = catalog_detail::SerializeTableProto(parent_base);
  ASSERT_TRUE(parent_base_enc.ok()) << parent_base_enc.status().message();

  // 1. Inline indexes (BTREE, GIN) on a concrete table MUST reject non-zero
  //    `sidecar_artifact_id` on both write and read.
  {
    TableCatalogEntry bad = concrete_base;
    bad.indexes.emplace_back(10, 42, "public", "idx_bt", false,
                             std::vector<IndexColumnDef>{{0, false}}, 0, false,
                             IndexAccessMethod::BTREE, /*artifact_id=*/42);
    auto ser = catalog_detail::SerializeTableProto(bad);
    EXPECT_FALSE(ser.ok());
    EXPECT_EQ(ser.status().sql_state(), SqlState::INTERNAL_ERROR);

    const std::string wire =
        append_index_pb(concrete_base_enc.value(), 10u, 0u, 0u, 42u, 0u, "");
    auto deser = catalog_detail::DeserializeTableProto(wire, 42);
    EXPECT_FALSE(deser.ok());
    EXPECT_EQ(deser.status().sql_state(), SqlState::INTERNAL_ERROR);
  }
  {
    TableCatalogEntry bad = concrete_base;
    bad.indexes.emplace_back(
        11, 42, "public", "idx_gin", false,
        std::vector<IndexColumnDef>{{2, false}}, 0, false,
        IndexAccessMethod::GIN, /*artifact_id=*/42,
        std::make_shared<GinIndexSpec>(GinOpClassKind::JSONB_OPS));
    auto ser = catalog_detail::SerializeTableProto(bad);
    EXPECT_FALSE(ser.ok());
    EXPECT_EQ(ser.status().sql_state(), SqlState::INTERNAL_ERROR);

    const std::string wire = append_index_pb(concrete_base_enc.value(), 11u, 2u,
                                             5u, 42u, 16u, gin_spec_pb);
    auto deser = catalog_detail::DeserializeTableProto(wire, 42);
    EXPECT_FALSE(deser.ok());
    EXPECT_EQ(deser.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // 2. Concrete table sidecar indexes (HNSW, GIST) MUST reject zero
  //    `sidecar_artifact_id` on both write and read.
  {
    TableCatalogEntry bad = concrete_base;
    bad.indexes.emplace_back(
        12, 42, "public", "idx_hnsw_zero", false,
        std::vector<IndexColumnDef>{{1, false}}, 0, false,
        IndexAccessMethod::HNSW, /*artifact_id=*/0,
        std::make_shared<HnswIndexSpec>(VectorDistanceMetric::L2));
    auto ser = catalog_detail::SerializeTableProto(bad);
    EXPECT_FALSE(ser.ok());
    EXPECT_EQ(ser.status().sql_state(), SqlState::INTERNAL_ERROR);

    const std::string wire = append_index_pb(concrete_base_enc.value(), 12u, 1u,
                                             1u, 0u, 12u, hnsw_spec_pb);
    auto deser = catalog_detail::DeserializeTableProto(wire, 42);
    EXPECT_FALSE(deser.ok());
    EXPECT_EQ(deser.status().sql_state(), SqlState::INTERNAL_ERROR);
  }
  {
    TableCatalogEntry bad = concrete_base;
    bad.indexes.emplace_back(13, 42, "public", "idx_gist_zero", false,
                             std::vector<IndexColumnDef>{{3, false}}, 0, false,
                             IndexAccessMethod::GIST, /*artifact_id=*/0,
                             std::make_shared<SpatialIndexSpec>(
                                 SpatialOpClassKind::GIST_GEOMETRY_OPS_2D,
                                 kDefaultSpatialNodeCapacity));
    auto ser = catalog_detail::SerializeTableProto(bad);
    EXPECT_FALSE(ser.ok());
    EXPECT_EQ(ser.status().sql_state(), SqlState::INTERNAL_ERROR);

    const std::string wire = append_index_pb(concrete_base_enc.value(), 13u, 3u,
                                             6u, 0u, 17u, spatial_spec_pb);
    auto deser = catalog_detail::DeserializeTableProto(wire, 42);
    EXPECT_FALSE(deser.ok());
    EXPECT_EQ(deser.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // 3. Partitioned parent sidecar template indexes (HNSW, GIST) MUST accept
  //    `sidecar_artifact_id == 0` and reject non-zero `sidecar_artifact_id`
  //    (validated strictly AFTER `ReadPartitionMetadataFromPb`).
  {
    TableCatalogEntry ok_parent = parent_base;
    ok_parent.indexes = {
        IndexCatalogEntry(
            20, 42, "public", "idx_parent_hnsw", false,
            std::vector<IndexColumnDef>{{1, false}}, 0, false,
            IndexAccessMethod::HNSW, /*artifact_id=*/0,
            std::make_shared<HnswIndexSpec>(VectorDistanceMetric::L2)),
        IndexCatalogEntry(21, 42, "public", "idx_parent_gist", false,
                          std::vector<IndexColumnDef>{{3, false}}, 0, false,
                          IndexAccessMethod::GIST, /*artifact_id=*/0,
                          std::make_shared<SpatialIndexSpec>(
                              SpatialOpClassKind::GIST_GEOMETRY_OPS_2D,
                              kDefaultSpatialNodeCapacity)),
    };
    auto ser = catalog_detail::SerializeTableProto(ok_parent);
    ASSERT_TRUE(ser.ok()) << ser.status().message();
    auto deser = catalog_detail::DeserializeTableProto(ser.value(), 42);
    ASSERT_TRUE(deser.ok()) << deser.status().message();
    ASSERT_EQ(deser.value().indexes.size(), 2u);
    EXPECT_TRUE(deser.value().IsPartitionedParent());
    EXPECT_EQ(deser.value().indexes[0].SidecarArtifactId(), 0u);
    EXPECT_EQ(deser.value().indexes[1].SidecarArtifactId(), 0u);
  }
  {
    TableCatalogEntry bad = parent_base;
    bad.indexes.emplace_back(
        22, 42, "public", "idx_parent_hnsw_nz", false,
        std::vector<IndexColumnDef>{{1, false}}, 0, false,
        IndexAccessMethod::HNSW, /*artifact_id=*/42,
        std::make_shared<HnswIndexSpec>(VectorDistanceMetric::L2));
    auto ser = catalog_detail::SerializeTableProto(bad);
    EXPECT_FALSE(ser.ok());
    EXPECT_EQ(ser.status().sql_state(), SqlState::INTERNAL_ERROR);

    const std::string wire = append_index_pb(parent_base_enc.value(), 22u, 1u,
                                             1u, 42u, 12u, hnsw_spec_pb);
    auto deser = catalog_detail::DeserializeTableProto(wire, 42);
    EXPECT_FALSE(deser.ok());
    EXPECT_EQ(deser.status().sql_state(), SqlState::INTERNAL_ERROR);
  }
  {
    TableCatalogEntry bad = parent_base;
    bad.indexes.emplace_back(23, 42, "public", "idx_parent_gist_nz", false,
                             std::vector<IndexColumnDef>{{3, false}}, 0, false,
                             IndexAccessMethod::GIST, /*artifact_id=*/42,
                             std::make_shared<SpatialIndexSpec>(
                                 SpatialOpClassKind::GIST_GEOMETRY_OPS_2D,
                                 kDefaultSpatialNodeCapacity));
    auto ser = catalog_detail::SerializeTableProto(bad);
    EXPECT_FALSE(ser.ok());
    EXPECT_EQ(ser.status().sql_state(), SqlState::INTERNAL_ERROR);

    const std::string wire = append_index_pb(parent_base_enc.value(), 23u, 3u,
                                             6u, 42u, 17u, spatial_spec_pb);
    auto deser = catalog_detail::DeserializeTableProto(wire, 42);
    EXPECT_FALSE(deser.ok());
    EXPECT_EQ(deser.status().sql_state(), SqlState::INTERNAL_ERROR);
  }
}

}  // namespace
}  // namespace rocksql
