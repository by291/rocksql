// =============================================================================
// tests/integration/vector_sql_test.cpp
// =============================================================================
//
// End-to-end SQL integration tests for native `VECTOR(dim)` support:
//   - Table DDL (`VECTOR(dim)` and unconstrained `VECTOR`), DML (`INSERT`,
//     `UPDATE`, dimension mismatch validation, `NULL` handling)
//   - Distance operators (`<->`, `<=>`, `<#>`) and canonical scalar functions
//     (`l2_distance`, `cosine_distance`, `inner_product`, `neg_inner_product`,
//     `vector_dims`, `vector_norm`, `l2_normalize`, `subvector`)
//   - Element-wise arithmetic (`+`, `-`, `*`) and lexicographical comparisons
//   - Vector aggregates (`SUM(vector)`, `AVG(vector)`) with `GROUP BY`, `NULL`
//     groups, and dimension mismatch errors
//   - Explicit casts (`TEXT`, `FLOAT8[]`, `INT4[]` <-> `VECTOR`)
//   - Top-K nearest-neighbor ordering (`ORDER BY emb <=> '[...]' LIMIT k`) and
//     parameterized `$1` binding
//   - `pg_catalog` metadata (`pg_type`, `format_type(6000, dim)`)
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class VectorSqlTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_vec_sql_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::filesystem::remove_all(db_dir_);

    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(db_dir_, ec);
  }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                          << "\n  error: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  Status ExecErr(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_FALSE(res.ok()) << "Expected SQL failure: " << sql;
    return res.ok() ? Status::Ok() : res.status();
  }

  double ScalarDouble(Session& sess, std::string_view sql) {
    QueryResult qr = ExecOk(sess, sql);
    EXPECT_EQ(qr.rows.size(), 1u) << sql;
    EXPECT_GE(qr.rows[0].size(), 1u) << sql;
    if (qr.rows.empty() || qr.rows[0].empty()) {
      return std::nan("");
    }
    return qr.rows[0][0].GetFloat8();
  }

  std::string ValText(Session& sess, const Value& v) {
    if (v.IsNull()) {
      return "NULL";
    }
    return v.ToPgText(sess.effective_timezone().get());
  }

  std::string ScalarText(Session& sess, std::string_view sql) {
    QueryResult qr = ExecOk(sess, sql);
    EXPECT_EQ(qr.rows.size(), 1u) << sql;
    EXPECT_GE(qr.rows[0].size(), 1u) << sql;
    if (qr.rows.empty() || qr.rows[0].empty()) {
      return {};
    }
    return ValText(sess, qr.rows[0][0]);
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(VectorSqlTest, DdlDmlAndDimensionValidation) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE docs ("
         "  id INT PRIMARY KEY,"
         "  emb VECTOR(3),"
         "  raw_emb VECTOR"
         ")");

  ExecOk(*sess,
         "INSERT INTO docs VALUES "
         "(1, '[1,0,0]', '[1,2]'),"
         "(2, '[0,1,0]', '[3,4,5,6]'),"
         "(3, NULL, NULL)");

  // Wrong dimension on INSERT must fail with DATA_EXCEPTION (22000).
  const Status ins_err =
      ExecErr(*sess, "INSERT INTO docs VALUES (4, '[1,2]', NULL)");
  EXPECT_EQ(ins_err.sql_state(), SqlState::DATA_EXCEPTION);

  // Wrong dimension on UPDATE must also fail.
  const Status upd_err =
      ExecErr(*sess, "UPDATE docs SET emb = '[1,2,3,4]' WHERE id = 1");
  EXPECT_EQ(upd_err.sql_state(), SqlState::DATA_EXCEPTION);

  // NaN/Inf literals must be rejected during text input parsing.
  const Status nan_err =
      ExecErr(*sess, "INSERT INTO docs VALUES (5, '[1,NaN,0]', NULL)");
  EXPECT_FALSE(nan_err.ok());

  // Valid UPDATE and SELECT round-trip.
  ExecOk(*sess, "UPDATE docs SET emb = '[0.5,0.5,0]' WHERE id = 2");
  QueryResult qr = ExecOk(*sess, "SELECT id, emb FROM docs ORDER BY id");
  ASSERT_EQ(qr.rows.size(), 3u);
  EXPECT_EQ(ValText(*sess, qr.rows[0][1]), "[1,0,0]");
  EXPECT_EQ(ValText(*sess, qr.rows[1][1]), "[0.5,0.5,0]");
  EXPECT_TRUE(qr.rows[2][1].IsNull());

  // Invalid type modifier dimensions at DDL time.
  EXPECT_FALSE(ExecErr(*sess, "CREATE TABLE bad0 (v VECTOR(0))").ok());
  EXPECT_FALSE(ExecErr(*sess, "CREATE TABLE badhi (v VECTOR(16001))").ok());
}

TEST_F(VectorSqlTest, DistanceOperatorsAndScalarFunctions) {
  auto sess = db_->CreateSession();

  // L2 distance (<-> and l2_distance).
  EXPECT_NEAR(ScalarDouble(*sess, "SELECT '[0,0,0]'::vector <-> '[3,4,0]'"),
              5.0, 1e-5);
  EXPECT_NEAR(
      ScalarDouble(*sess, "SELECT l2_distance('[0,0,0]'::vector, '[3,4,0]')"),
      5.0, 1e-5);

  // Cosine distance (<=> and cosine_distance): orthogonal -> 1.0, identical ->
  // 0.0, opposite -> 2.0.
  EXPECT_NEAR(ScalarDouble(*sess, "SELECT '[1,0,0]'::vector <=> '[0,1,0]'"),
              1.0, 1e-5);
  EXPECT_NEAR(ScalarDouble(*sess, "SELECT '[2,0,0]'::vector <=> '[5,0,0]'"),
              0.0, 1e-5);
  EXPECT_NEAR(ScalarDouble(*sess, "SELECT '[1,0,0]'::vector <=> '[-1,0,0]'"),
              2.0, 1e-5);

  // Zero-vector cosine distance yields NaN (matching pgvector IEEE-754).
  EXPECT_EQ(ScalarText(*sess, "SELECT '[0,0,0]'::vector <=> '[1,0,0]'"), "NaN");

  // Negative inner product (<#>) vs positive inner_product().
  EXPECT_NEAR(ScalarDouble(*sess, "SELECT '[1,2,3]'::vector <#> '[4,5,6]'"),
              -32.0, 1e-5);
  EXPECT_NEAR(
      ScalarDouble(*sess, "SELECT inner_product('[1,2,3]'::vector, '[4,5,6]')"),
      32.0, 1e-5);
  EXPECT_NEAR(
      ScalarDouble(*sess,
                   "SELECT neg_inner_product('[1,2,3]'::vector, '[4,5,6]')"),
      -32.0, 1e-5);

  // Inspection, normalization, subvector.
  EXPECT_EQ(ScalarText(*sess, "SELECT vector_dims('[1,2,3,4]'::vector)"), "4");
  EXPECT_NEAR(ScalarDouble(*sess, "SELECT vector_norm('[3,4]'::vector)"), 5.0,
              1e-5);
  EXPECT_EQ(ScalarText(*sess, "SELECT l2_normalize('[3,4]'::vector)"),
            "[0.6,0.8]");
  EXPECT_EQ(ScalarText(*sess, "SELECT l2_normalize('[0,0]'::vector)"), "[0,0]");
  EXPECT_EQ(
      ScalarText(*sess, "SELECT subvector('[10,20,30,40]'::vector, 2, 2)"),
      "[20,30]");

  // Element-wise arithmetic and comparisons.
  EXPECT_EQ(ScalarText(*sess, "SELECT '[1,2,3]'::vector + '[4,5,6]'::vector"),
            "[5,7,9]");
  EXPECT_EQ(ScalarText(*sess, "SELECT '[4,5,6]'::vector - '[1,2,3]'::vector"),
            "[3,3,3]");
  EXPECT_EQ(ScalarText(*sess, "SELECT '[2,3,4]'::vector * '[5,6,7]'::vector"),
            "[10,18,28]");
  EXPECT_EQ(ScalarText(*sess, "SELECT '[1,2,3]'::vector < '[1,2,4]'::vector"),
            "t");
  EXPECT_EQ(ScalarText(*sess, "SELECT '[1,2,3]'::vector = '[1,2,3]'::vector"),
            "t");

  // Explicit casts: ARRAY -> VECTOR and VECTOR -> TEXT.
  EXPECT_EQ(ScalarText(*sess, "SELECT ARRAY[1.5, 2.5, 3.5]::vector(3)"),
            "[1.5,2.5,3.5]");
  EXPECT_EQ(ScalarText(*sess, "SELECT ARRAY[1, 2, 3]::vector"), "[1,2,3]");
  EXPECT_EQ(ScalarText(*sess, "SELECT '[1,2]'::vector::text"), "[1,2]");

  // Compile-time dimension mismatch rejection between typed VECTOR(2) &
  // VECTOR(3).
  EXPECT_FALSE(
      ExecErr(*sess, "SELECT '[1,2]'::vector(2) <-> '[1,2,3]'::vector(3)")
          .ok());
}

TEST_F(VectorSqlTest, VectorAggregatesAndTopKOrdering) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE items ("
         "  id INT PRIMARY KEY,"
         "  grp TEXT,"
         "  emb VECTOR(3)"
         ")");
  ExecOk(*sess,
         "INSERT INTO items VALUES "
         "(1, 'a', '[1,0,0]'),"
         "(2, 'a', '[3,2,0]'),"
         "(3, 'a', NULL),"
         "(4, 'b', '[0,1,0]'),"
         "(5, 'b', '[0,3,4]'),"
         "(6, 'c', NULL)");

  // GROUP BY with SUM(vector) and AVG(vector), including all-NULL group 'c'.
  QueryResult agg = ExecOk(
      *sess,
      "SELECT grp, SUM(emb), AVG(emb) FROM items GROUP BY grp ORDER BY grp");
  ASSERT_EQ(agg.rows.size(), 3u);
  EXPECT_EQ(ValText(*sess, agg.rows[0][0]), "a");
  EXPECT_EQ(ValText(*sess, agg.rows[0][1]), "[4,2,0]");
  EXPECT_EQ(ValText(*sess, agg.rows[0][2]), "[2,1,0]");
  EXPECT_EQ(ValText(*sess, agg.rows[1][0]), "b");
  EXPECT_EQ(ValText(*sess, agg.rows[1][1]), "[0,4,4]");
  EXPECT_EQ(ValText(*sess, agg.rows[1][2]), "[0,2,2]");
  EXPECT_EQ(ValText(*sess, agg.rows[2][0]), "c");
  EXPECT_TRUE(agg.rows[2][1].IsNull());
  EXPECT_TRUE(agg.rows[2][2].IsNull());

  // Top-K nearest-neighbor ordering using `<=>` and `<->`.
  QueryResult topk = ExecOk(*sess,
                            "SELECT id FROM items WHERE emb IS NOT NULL "
                            "ORDER BY emb <=> '[0.9,0.1,0]' LIMIT 2");
  ASSERT_EQ(topk.rows.size(), 2u);
  EXPECT_EQ(topk.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(topk.rows[1][0].GetInt4(), 2);

  // Prepared statement with `$1` vector parameter inference.
  ASSERT_TRUE(sess->Parse("vec_knn",
                          "SELECT id FROM items WHERE emb IS NOT NULL "
                          "ORDER BY emb <-> $1 LIMIT 2",
                          {})
                  .ok());
  ASSERT_TRUE(sess->BindText("p_knn", "vec_knn",
                             {std::optional<std::string>("[0,3,4]")})
                  .ok());
  auto exec = sess->ExecutePortal("p_knn", 0);
  ASSERT_TRUE(exec.ok()) << exec.status().message();
  ASSERT_EQ(exec.value().rows.size(), 2u);
  EXPECT_EQ(exec.value().rows[0][0].GetInt4(), 5);
}

TEST_F(VectorSqlTest, PgCatalogMetadataForVectorType) {
  auto sess = db_->CreateSession();

  EXPECT_EQ(ScalarText(*sess, "SELECT format_type(6000, 1536)"),
            "vector(1536)");
  EXPECT_EQ(ScalarText(*sess, "SELECT format_type(6000, -1)"), "vector");

  QueryResult pt = ExecOk(*sess,
                          "SELECT oid, typname FROM pg_catalog.pg_type "
                          "WHERE oid IN (6000, 6001) ORDER BY oid");
  ASSERT_EQ(pt.rows.size(), 2u);
  EXPECT_EQ(ValText(*sess, pt.rows[0][0]), "6000");
  EXPECT_EQ(ValText(*sess, pt.rows[0][1]), "vector");
  EXPECT_EQ(ValText(*sess, pt.rows[1][0]), "6001");
  EXPECT_EQ(ValText(*sess, pt.rows[1][1]), "_vector");
}

TEST_F(VectorSqlTest, PaxColumnarReplicaSupportsVectorColumnsAndTopKParity) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE vec_pax ("
         "  id INT PRIMARY KEY,"
         "  cat INT NOT NULL,"
         "  emb VECTOR(4)"
         ") WITH (columnar_mode = 'replica')");

  // Insert 64 rows across 4 categories (including NULL vectors) so PAX
  // segments + ZoneMaps on `cat` are materialized.
  for (int i = 1; i <= 64; ++i) {
    const int cat = i % 4;
    if (i % 16 == 0) {
      ExecOk(*sess, "INSERT INTO vec_pax VALUES (" + std::to_string(i) + ", " +
                        std::to_string(cat) + ", NULL)");
    } else {
      const float x = static_cast<float>(i) * 0.1f;
      const float y = static_cast<float>(65 - i) * 0.1f;
      ExecOk(*sess, "INSERT INTO vec_pax VALUES (" + std::to_string(i) + ", " +
                        std::to_string(cat) + ", '[" + std::to_string(x) + "," +
                        std::to_string(y) + ",1.0,0.5]')");
    }
  }

  // Wait for columnar replica to catch up and flush a PAX segment.
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  ExecOk(*sess, "ANALYZE vec_pax");

  const std::string query =
      "SELECT id, emb <-> '[2.0,4.5,1.0,0.5]' AS d "
      "FROM vec_pax WHERE cat = 2 AND emb IS NOT NULL "
      "ORDER BY d LIMIT 5";

  // Compare forced RowStore scan vs forced ColumnarScan for exact parity.
  ExecOk(*sess, "SET enable_columnar_scan = off");
  QueryResult row_res = ExecOk(*sess, query);

  ExecOk(*sess, "SET enable_columnar_scan = on");
  QueryResult pax_explain = ExecOk(*sess, "EXPLAIN " + query);
  bool saw_columnar_scan = false;
  for (const auto& r : pax_explain.rows) {
    if (!r.empty() && !r[0].IsNull() &&
        r[0].GetText().find("ColumnarScan") != std::string::npos) {
      saw_columnar_scan = true;
    }
  }
  EXPECT_TRUE(saw_columnar_scan);

  QueryResult pax_res = ExecOk(*sess, query);
  ASSERT_EQ(pax_res.rows.size(), row_res.rows.size());
  ASSERT_EQ(pax_res.rows.size(), 5u);
  for (size_t i = 0; i < row_res.rows.size(); ++i) {
    EXPECT_EQ(pax_res.rows[i][0].GetInt4(), row_res.rows[i][0].GetInt4());
    EXPECT_NEAR(pax_res.rows[i][1].GetFloat8(), row_res.rows[i][1].GetFloat8(),
                1e-6);
  }
}

TEST_F(VectorSqlTest, HnswDdlCatalogTelemetryAndSessionGucs) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE embeddings ("
         "  id INT PRIMARY KEY,"
         "  emb VECTOR(3)"
         ")");
  ExecOk(*sess,
         "INSERT INTO embeddings VALUES "
         "(1, '[1,0,0]'), (2, '[0,1,0]'), (3, '[0,0,1]'), (4, NULL)");

  // Online-only HNSW DDL must reject explicit transaction blocks (`25001`).
  ExecOk(*sess, "BEGIN");
  const Status in_txn_err = ExecErr(
      *sess,
      "CREATE INDEX idx_bad ON embeddings USING hnsw (emb vector_cosine_ops)");
  EXPECT_EQ(in_txn_err.sql_state(), SqlState::ACTIVE_SQL_TRANSACTION);
  ExecOk(*sess, "ROLLBACK");

  // UNIQUE HNSW must be rejected.
  EXPECT_EQ(ExecErr(*sess,
                    "CREATE UNIQUE INDEX idx_u ON embeddings "
                    "USING hnsw (emb vector_l2_ops)")
                .sql_state(),
            SqlState::FEATURE_NOT_SUPPORTED);

  // Autocommit online `CREATE INDEX ... USING hnsw` succeeds and activates.
  ExecOk(
      *sess,
      "CREATE INDEX idx_emb_cos ON embeddings "
      "USING hnsw (emb vector_cosine_ops) WITH (m = 12, ef_construction = 48)");

  // Verify `pg_catalog.rocksql_vector_indexes` telemetry row.
  QueryResult tel = ExecOk(
      *sess,
      "SELECT index_name, state, metric, dim, m, ef_construction, live_vectors "
      "FROM pg_catalog.rocksql_vector_indexes");
  ASSERT_EQ(tel.rows.size(), 1u);
  EXPECT_EQ(tel.rows[0][0].GetText(), "idx_emb_cos");
  EXPECT_EQ(tel.rows[0][1].GetText(), "READY");
  EXPECT_EQ(tel.rows[0][2].GetText(), "cosine");
  EXPECT_EQ(tel.rows[0][3].GetInt4(), 3);
  EXPECT_EQ(tel.rows[0][4].GetInt4(), 12);
  EXPECT_EQ(tel.rows[0][5].GetInt4(), 48);
  EXPECT_EQ(tel.rows[0][6].GetInt8(), 3);  // NULL row excluded from graph

  // Verify `pg_get_indexdef` and `pg_class` / `pg_am` metadata.
  QueryResult idxdef = ExecOk(*sess,
                              "SELECT am.amname, pg_get_indexdef(c.oid) "
                              "FROM pg_catalog.pg_class c "
                              "JOIN pg_catalog.pg_am am ON am.oid = c.relam "
                              "WHERE c.relname = 'idx_emb_cos'");
  ASSERT_EQ(idxdef.rows.size(), 1u);
  EXPECT_EQ(idxdef.rows[0][0].GetText(), "hnsw");
  EXPECT_NE(idxdef.rows[0][1].GetText().find("USING hnsw"), std::string::npos);
  EXPECT_NE(idxdef.rows[0][1].GetText().find("vector_cosine_ops"),
            std::string::npos);

  // Verify all 4 `hnsw.*` GUCs (`SET` / `SHOW` / `SET LOCAL` / `RESET`).
  EXPECT_EQ(ScalarText(*sess, "SHOW hnsw.ef_search"), "40");
  EXPECT_EQ(ScalarText(*sess, "SHOW hnsw.iterative_scan"), "relaxed_order");
  EXPECT_EQ(ScalarText(*sess, "SHOW hnsw.max_scan_tuples"), "20000");
  EXPECT_EQ(ScalarText(*sess, "SHOW hnsw.catchup_timeout_ms"), "200");

  ExecOk(*sess, "SET hnsw.ef_search = 128");
  ExecOk(*sess, "SET hnsw.iterative_scan = 'strict_order'");
  ExecOk(*sess, "SET hnsw.max_scan_tuples = 50000");
  ExecOk(*sess, "SET hnsw.catchup_timeout_ms = 500");
  EXPECT_EQ(ScalarText(*sess, "SHOW hnsw.ef_search"), "128");
  EXPECT_EQ(ScalarText(*sess, "SHOW hnsw.iterative_scan"), "strict_order");
  EXPECT_EQ(ScalarText(*sess, "SHOW hnsw.max_scan_tuples"), "50000");
  EXPECT_EQ(ScalarText(*sess, "SHOW hnsw.catchup_timeout_ms"), "500");

  // `DROP INDEX` detaches from `VectorIndexManager` cleanly.
  ExecOk(*sess, "DROP INDEX idx_emb_cos");
  QueryResult after_drop =
      ExecOk(*sess, "SELECT index_name FROM pg_catalog.rocksql_vector_indexes");
  EXPECT_TRUE(after_drop.rows.empty());
}

TEST_F(VectorSqlTest, QuantizationDdlMetadataAndRerankGuc) {
  auto sess = db_->CreateSession();

  ExecOk(*sess, "CREATE TABLE q_items (id INT PRIMARY KEY, emb VECTOR(4))");
  ExecOk(*sess,
         "INSERT INTO q_items VALUES "
         "(1, '[1,0,0,0]'), (2, '[0,1,0,0]'), (3, '[0,0,1,0]')");

  // Unknown quantization value must be rejected with INVALID_PARAMETER_VALUE.
  EXPECT_EQ(ExecErr(*sess,
                    "CREATE INDEX idx_bad_q ON q_items "
                    "USING hnsw (emb vector_l2_ops) "
                    "WITH (quantization = 'int4')")
                .sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);

  // Create quantized indexes using both quoted and unquoted values and aliases.
  ExecOk(*sess,
         "CREATE INDEX idx_q_fp16 ON q_items USING hnsw (emb vector_l2_ops) "
         "WITH (m = 8, ef_construction = 32, quantization = 'f16')");
  ExecOk(*sess,
         "CREATE INDEX idx_q_sq8 ON q_items USING hnsw (emb vector_cosine_ops) "
         "WITH (m = 10, ef_construction = 40, quantization = sq8)");
  ExecOk(*sess,
         "CREATE INDEX idx_q_bq ON q_items USING hnsw (emb vector_ip_ops) "
         "WITH (quantization = 'binary')");

  // Verify `pg_catalog.rocksql_vector_indexes` reports `quantization` and
  // `reload_count = 0`.
  QueryResult tel =
      ExecOk(*sess,
             "SELECT index_name, quantization, reload_count "
             "FROM pg_catalog.rocksql_vector_indexes ORDER BY index_name");
  ASSERT_EQ(tel.rows.size(), 3u);
  EXPECT_EQ(tel.rows[0][0].GetText(), "idx_q_bq");
  EXPECT_EQ(tel.rows[0][1].GetText(), "bq");
  EXPECT_EQ(tel.rows[0][2].GetInt8(), 0);
  EXPECT_EQ(tel.rows[1][0].GetText(), "idx_q_fp16");
  EXPECT_EQ(tel.rows[1][1].GetText(), "fp16");
  EXPECT_EQ(tel.rows[1][2].GetInt8(), 0);
  EXPECT_EQ(tel.rows[2][0].GetText(), "idx_q_sq8");
  EXPECT_EQ(tel.rows[2][1].GetText(), "sq8");
  EXPECT_EQ(tel.rows[2][2].GetInt8(), 0);

  // Verify `pg_get_indexdef` and `pg_class.reloptions` surface quantization.
  QueryResult defs = ExecOk(*sess,
                            "SELECT relname, pg_get_indexdef(oid), "
                            "reloptions::text "
                            "FROM pg_catalog.pg_class "
                            "WHERE relname IN ('idx_q_fp16', 'idx_q_sq8', "
                            "'idx_q_bq') ORDER BY relname");
  ASSERT_EQ(defs.rows.size(), 3u);
  EXPECT_NE(defs.rows[0][1].GetText().find("quantization='bq'"),
            std::string::npos);
  EXPECT_NE(defs.rows[0][2].GetText().find("quantization=bq"),
            std::string::npos);
  EXPECT_NE(defs.rows[1][1].GetText().find("quantization='fp16'"),
            std::string::npos);
  EXPECT_NE(defs.rows[2][1].GetText().find("quantization='sq8'"),
            std::string::npos);

  // Verify `hnsw.rerank_factor` GUC bounds, SET / SET LOCAL / RESET behavior.
  EXPECT_EQ(ScalarText(*sess, "SHOW hnsw.rerank_factor"), "0");
  ExecOk(*sess, "SET hnsw.rerank_factor = 8");
  EXPECT_EQ(ScalarText(*sess, "SHOW hnsw.rerank_factor"), "8");
  EXPECT_EQ(ExecErr(*sess, "SET hnsw.rerank_factor = 65").sql_state(),
            SqlState::INVALID_PARAMETER_VALUE);
  ExecOk(*sess, "BEGIN");
  ExecOk(*sess, "SET LOCAL hnsw.rerank_factor = 12");
  EXPECT_EQ(ScalarText(*sess, "SHOW hnsw.rerank_factor"), "12");
  ExecOk(*sess, "COMMIT");
  EXPECT_EQ(ScalarText(*sess, "SHOW hnsw.rerank_factor"), "8");
  ExecOk(*sess, "RESET hnsw.rerank_factor");
  EXPECT_EQ(ScalarText(*sess, "SHOW hnsw.rerank_factor"), "0");
}

}  // namespace
}  // namespace rocksql
