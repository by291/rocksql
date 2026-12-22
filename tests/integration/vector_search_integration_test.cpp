// =============================================================================
// tests/integration/vector_search_integration_test.cpp
// =============================================================================
//
// End-to-end integration tests for Native Vector Search (`VECTOR(dim)` + HNSW):
//   1. End-to-end Recall@10 >= 0.95 across L2 / Cosine / IP with EXPLAIN
//      (ANALYZE, BUFFERS) verifying `VectorIndexScan` & telemetry counters.
//   2. Multi-version MVCC (`REPEATABLE READ` + `READ COMMITTED`) with
//      concurrent updates/deletes and `safe_gc_ts`-gated `VACUUM` compaction.
//   3. Read-Your-Own-Writes (`INSERT`, `UPDATE`, `DELETE`, `SET emb = NULL`,
//      and `ROLLBACK`) parity against exact scan (`enable_indexscan = off`).
//   4. Online non-blocking `CREATE INDEX ... USING hnsw` under concurrent DML
//      and explicit transaction block guard (`25001`).
//   5. DDL lifecycle cleanup (`TRUNCATE TABLE`, `DROP INDEX`, `ALTER TABLE
//      DROP COLUMN`, `DROP TABLE`) and `rocksql_vector_indexes` telemetry.
//   6. Nullable-column plan invariance (`VectorIndexScan` vs exact scan when
//      fewer than `LIMIT` non-NULL rows match) & iterative filtered scan
//      (`relaxed_order` and `strict_order`).
//   7. `VECTOR_INDEX` memory sub-cap OOM (`53200`) and `EVICTED` transparent
//      exact fallback (`fallback=exact`).
//   8. 3-way HTAP coexistence: HNSW (`VectorIndexScan`) + B-Tree (`IndexScan`)
//      + PAX columnar replica (`ColumnarScan`) on the same table.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <fmt/format.h>

#include "common/base/status.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "txn/txn_manager.hpp"
#include "vector_index/vector_index_manager.hpp"

namespace rocksql {
namespace {

std::string FormatVecLiteral(const std::vector<float>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i > 0) {
      s.push_back(',');
    }
    fmt::format_to(std::back_inserter(s), "{:.6g}", v[i]);
  }
  s.push_back(']');
  return s;
}

std::vector<float> MakeRandVec(std::mt19937& rng, size_t dim) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> v(dim);
  float norm_sq = 0.0f;
  for (size_t i = 0; i < dim; ++i) {
    v[i] = dist(rng);
    norm_sq += v[i] * v[i];
  }
  const float inv = 1.0f / std::sqrt(std::max(norm_sq, 1e-6f));
  for (float& x : v) {
    x *= inv;
  }
  return v;
}

class VectorSearchIntegrationTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_vec_integ_" + std::string(info->name()) + "_" +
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

  std::string ExplainText(Session& sess, std::string_view sql) {
    QueryResult qr = ExecOk(sess, sql);
    std::string out;
    for (const auto& row : qr.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  }

  std::vector<int32_t> CollectIntIds(const QueryResult& qr) {
    std::vector<int32_t> ids;
    ids.reserve(qr.rows.size());
    for (const auto& row : qr.rows) {
      EXPECT_FALSE(row.empty());
      ids.push_back(row[0].GetInt4());
    }
    return ids;
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(VectorSearchIntegrationTest,
       EndToEndRecallAcrossAllMetricsWithExplainAnalyze) {
  Session sess(db_.get());
  ExecOk(sess,
         "CREATE TABLE items ("
         "  id INT PRIMARY KEY,"
         "  cat INT NOT NULL,"
         "  emb VECTOR(16) NOT NULL"
         ")");

  std::mt19937 rng(42);
  constexpr int kRows = 400;
  std::string batch_sql = "INSERT INTO items VALUES ";
  for (int i = 0; i < kRows; ++i) {
    if (i > 0) {
      batch_sql += ",";
    }
    auto v = MakeRandVec(rng, 16);
    fmt::format_to(std::back_inserter(batch_sql), "({}, {}, '{}')", i, i % 4,
                   FormatVecLiteral(v));
  }
  ExecOk(sess, batch_sql);

  ExecOk(sess,
         "CREATE INDEX idx_items_l2 ON items USING hnsw (emb vector_l2_ops) "
         "WITH (m = 16, ef_construction = 64)");
  ExecOk(sess,
         "CREATE INDEX idx_items_cos ON items USING hnsw "
         "(emb vector_cosine_ops) WITH (m = 16, ef_construction = 64)");
  ExecOk(sess,
         "CREATE INDEX idx_items_ip ON items USING hnsw (emb vector_ip_ops) "
         "WITH (m = 16, ef_construction = 64)");
  ExecOk(sess, "ANALYZE items");
  ExecOk(sess, "SET hnsw.ef_search = 64");

  struct MetricCase {
    const char* op;
    const char* idx_name;
  };
  const std::vector<MetricCase> cases = {
      {"<->", "idx_items_l2"},
      {"<=>", "idx_items_cos"},
      {"<#>", "idx_items_ip"},
  };

  for (const auto& mc : cases) {
    // Verify EXPLAIN (ANALYZE, BUFFERS) selects `VectorIndexScan` and emits
    // vector telemetry without exact fallback.
    const std::string q0 = FormatVecLiteral(MakeRandVec(rng, 16));
    const std::string explain = ExplainText(
        sess, fmt::format("EXPLAIN (ANALYZE, BUFFERS) SELECT id, emb {} '{}' "
                          "AS d FROM items ORDER BY d LIMIT 10",
                          mc.op, q0));
    EXPECT_NE(explain.find("VectorIndexScan on items using " +
                           std::string(mc.idx_name)),
              std::string::npos)
        << explain;
    EXPECT_NE(explain.find("(vector: hnsw_visited="), std::string::npos)
        << explain;
    EXPECT_EQ(explain.find("fallback=exact"), std::string::npos) << explain;

    // Measure Recall@10 over 15 random queries against exact scan.
    int total_hits = 0;
    constexpr int kQueries = 15;
    constexpr int kTopK = 10;
    for (int q = 0; q < kQueries; ++q) {
      const std::string qstr = FormatVecLiteral(MakeRandVec(rng, 16));
      const std::string sql = fmt::format(
          "SELECT id, emb {} '{}' AS dist FROM items ORDER BY dist LIMIT {}",
          mc.op, qstr, kTopK);

      ExecOk(sess, "SET enable_indexscan = on");
      auto hnsw_qr = ExecOk(sess, sql);
      ASSERT_EQ(hnsw_qr.rows.size(), static_cast<size_t>(kTopK));
      // Verify monotonic non-decreasing distances.
      for (size_t i = 1; i < hnsw_qr.rows.size(); ++i) {
        EXPECT_LE(hnsw_qr.rows[i - 1][1].GetFloat8(),
                  hnsw_qr.rows[i][1].GetFloat8() + 1e-9);
      }
      auto hnsw_ids = CollectIntIds(hnsw_qr);

      ExecOk(sess, "SET enable_indexscan = off");
      auto exact_ids = CollectIntIds(ExecOk(sess, sql));
      std::set<int32_t> exact_set(exact_ids.begin(), exact_ids.end());

      for (int32_t id : hnsw_ids) {
        if (exact_set.contains(id)) {
          ++total_hits;
        }
      }
    }
    ExecOk(sess, "SET enable_indexscan = on");

    const double recall =
        static_cast<double>(total_hits) / static_cast<double>(kQueries * kTopK);
    EXPECT_GE(recall, 0.95)
        << "Low Recall@10 for op " << mc.op << ": " << recall;
  }
}

TEST_F(VectorSearchIntegrationTest, MultiVersionMvccAndGcGatedCompaction) {
  Session s1(db_.get());
  Session s2(db_.get());

  ExecOk(s1, "CREATE TABLE docs (id INT PRIMARY KEY, emb VECTOR(8) NOT NULL)");
  std::mt19937 rng(101);
  for (int i = 1; i <= 200; ++i) {
    auto v = MakeRandVec(rng, 8);
    // Row 1 is the exact match for `[1,0,0,0,0,0,0,0]`.
    if (i == 1) {
      v = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    } else if (i == 2) {
      v = {0.99f, 0.1f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    } else {
      v[0] = -std::abs(v[0]);
    }
    ExecOk(s1, fmt::format("INSERT INTO docs VALUES ({}, '{}')", i,
                           FormatVecLiteral(v)));
  }
  ExecOk(s1,
         "CREATE INDEX idx_docs_cos ON docs USING hnsw (emb vector_cosine_ops) "
         "WITH (m = 12, ef_construction = 48)");
  ExecOk(s1, "ANALYZE docs");

  const std::string qsql =
      "SELECT id FROM docs ORDER BY emb <=> '[1,0,0,0,0,0,0,0]' LIMIT 2";

  // Open a REPEATABLE READ snapshot in s1 and pin its read_ts.
  ExecOk(s1, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  const auto snap_before = CollectIntIds(ExecOk(s1, qsql));
  ASSERT_EQ(snap_before.size(), 2U);
  EXPECT_EQ(snap_before[0], 1);
  EXPECT_EQ(snap_before[1], 2);

  // s2 deletes row 1, updates row 2 away, and inserts row 201 as the new exact
  // match!
  ExecOk(s2, "DELETE FROM docs WHERE id = 1");
  ExecOk(s2, "UPDATE docs SET emb = '[-1,0,0,0,0,0,0,0]' WHERE id = 2");
  ExecOk(s2, "INSERT INTO docs VALUES (201, '[1,0,0,0,0,0,0,0]')");

  // Run VACUUM while s1 is STILL OPEN (`safe_gc_ts <= s1.read_ts()` must
  // preserve pre-mutation versions in the multi-version HNSW/delta!).
  ExecOk(s2, "VACUUM");

  // s1 MUST still see its exact snapshot `(1, 2)`.
  const auto snap_during = CollectIntIds(ExecOk(s1, qsql));
  EXPECT_EQ(snap_during, snap_before);

  // s2 MUST immediately see the new top match `201` (and NOT deleted `1` or
  // moved `2`).
  const auto s2_top = CollectIntIds(ExecOk(s2, qsql));
  ASSERT_EQ(s2_top.size(), 2U);
  EXPECT_EQ(s2_top[0], 201);
  EXPECT_NE(s2_top[1], 1);
  EXPECT_NE(s2_top[1], 2);

  // Commit s1 and run VACUUM again -> now GC advances and compacts safely.
  ExecOk(s1, "COMMIT");
  ExecOk(s2, "VACUUM");

  const auto after_gc = CollectIntIds(ExecOk(s2, qsql));
  ASSERT_EQ(after_gc.size(), 2U);
  EXPECT_EQ(after_gc[0], 201);
}

TEST_F(VectorSearchIntegrationTest,
       ReadYourOwnWritesUncommittedInsertUpdateDeleteAndSetNull) {
  Session sess(db_.get());
  ExecOk(sess, "CREATE TABLE ryow (id INT PRIMARY KEY, emb VECTOR(4))");
  for (int i = 1; i <= 250; ++i) {
    const float angle = static_cast<float>(i) * 0.02f;
    ExecOk(sess,
           fmt::format("INSERT INTO ryow VALUES ({}, '[{:.5f},{:.5f},0,0]')", i,
                       std::cos(angle), std::sin(angle)));
  }
  ExecOk(sess,
         "CREATE INDEX idx_ryow_l2 ON ryow USING hnsw (emb vector_l2_ops)");
  ExecOk(sess, "ANALYZE ryow");

  const std::string qsql =
      "SELECT id FROM ryow ORDER BY emb <-> '[1,0,0,0]' LIMIT 5";
  const auto baseline = CollectIntIds(ExecOk(sess, qsql));
  ASSERT_EQ(baseline.size(), 5U);

  // Start an explicit transaction with mixed uncommitted mutations:
  //   - INSERT a new exact match (id = 999)
  //   - DELETE current #1 (`baseline[0]`)
  //   - UPDATE current #2 (`baseline[1]`) far away
  //   - UPDATE current #3 (`baseline[2]`) to NULL
  ExecOk(sess, "BEGIN");
  ExecOk(sess, "INSERT INTO ryow VALUES (999, '[1,0,0,0]')");
  ExecOk(sess, fmt::format("DELETE FROM ryow WHERE id = {}", baseline[0]));
  ExecOk(sess, fmt::format("UPDATE ryow SET emb = '[-10,-10,-10,-10]' "
                           "WHERE id = {}",
                           baseline[1]));
  ExecOk(sess,
         fmt::format("UPDATE ryow SET emb = NULL WHERE id = {}", baseline[2]));

  ExecOk(sess, "SET enable_indexscan = on");
  const auto ryow_hnsw = CollectIntIds(ExecOk(sess, qsql));

  ExecOk(sess, "SET enable_indexscan = off");
  const auto ryow_exact = CollectIntIds(ExecOk(sess, qsql));
  ExecOk(sess, "SET enable_indexscan = on");

  EXPECT_EQ(ryow_hnsw, ryow_exact);
  EXPECT_EQ(ryow_hnsw[0], 999);

  // ROLLBACK must restore the pre-transaction top-5 cleanly.
  ExecOk(sess, "ROLLBACK");
  const auto after_rb = CollectIntIds(ExecOk(sess, qsql));
  EXPECT_EQ(after_rb, baseline);
}

TEST_F(VectorSearchIntegrationTest, OnlineCreateIndexConcurrentDmlAndTxnGuard) {
  Session sess(db_.get());
  ExecOk(sess,
         "CREATE TABLE live_docs (id INT PRIMARY KEY, emb VECTOR(8) NOT NULL)");

  std::mt19937 rng(7);
  for (int i = 1; i <= 300; ++i) {
    ExecOk(sess, fmt::format("INSERT INTO live_docs VALUES ({}, '{}')", i,
                             FormatVecLiteral(MakeRandVec(rng, 8))));
  }

  // Online-only guard: `CREATE INDEX ... USING hnsw` inside an explicit
  // transaction block MUST fail with SQLSTATE `25001`.
  ExecOk(sess, "BEGIN");
  Status txn_err = ExecErr(
      sess, "CREATE INDEX idx_bad ON live_docs USING hnsw (emb vector_l2_ops)");
  EXPECT_EQ(txn_err.sql_state(), SqlState::ACTIVE_SQL_TRANSACTION);
  ExecOk(sess, "ROLLBACK");

  // Concurrently write new rows (including an exact-match row `id = 10001`)
  // while building the online HNSW index under `SHARE_UPDATE_EXCLUSIVE`.
  std::atomic<bool> stop_writer{false};
  std::atomic<int> committed_extra{0};
  std::thread writer([&]() {
    Session ws(db_.get());
    std::mt19937 wrng(99);
    for (int id = 10001; id <= 10050 && !stop_writer.load(); ++id) {
      std::string vstr = (id == 10001) ? "[1,0,0,0,0,0,0,0]"
                                       : FormatVecLiteral(MakeRandVec(wrng, 8));
      auto res = ws.Execute(
          fmt::format("INSERT INTO live_docs VALUES ({}, '{}')", id, vstr));
      if (res.ok()) {
        committed_extra.fetch_add(1);
      }
    }
  });

  ExecOk(sess,
         "CREATE INDEX idx_live_hnsw ON live_docs USING hnsw "
         "(emb vector_l2_ops) WITH (m = 12, ef_construction = 48)");
  writer.join();
  EXPECT_GT(committed_extra.load(), 0);

  ExecOk(sess, "ANALYZE live_docs");
  // Row `10001` (exact match `[1,0,0,0,0,0,0,0]`) written concurrently MUST be
  // immediately visible to `VectorIndexScan`!
  const auto top =
      CollectIntIds(ExecOk(sess,
                           "SELECT id FROM live_docs "
                           "ORDER BY emb <-> '[1,0,0,0,0,0,0,0]' LIMIT 1"));
  ASSERT_EQ(top.size(), 1U);
  EXPECT_EQ(top[0], 10001);
}

TEST_F(VectorSearchIntegrationTest,
       DdlLifecycleDropTruncateAndAlterDropColumn) {
  Session sess(db_.get());
  ExecOk(sess,
         "CREATE TABLE lifecycle ("
         "  id INT PRIMARY KEY,"
         "  emb VECTOR(4) NOT NULL"
         ")");
  ExecOk(sess,
         "INSERT INTO lifecycle VALUES (1, '[1,0,0,0]'), (2, '[0,1,0,0]')");
  ExecOk(sess,
         "CREATE INDEX idx_lc ON lifecycle USING hnsw (emb vector_l2_ops)");

  auto tele = ExecOk(sess,
                     "SELECT index_name, state FROM "
                     "pg_catalog.rocksql_vector_indexes");
  ASSERT_EQ(tele.rows.size(), 1U);
  EXPECT_EQ(tele.rows[0][0].GetText(), "idx_lc");
  EXPECT_EQ(tele.rows[0][1].GetText(), "READY");

  // `TRUNCATE TABLE` must rotate the vector artifact cleanly so old rows vanish.
  ExecOk(sess, "TRUNCATE TABLE lifecycle");
  ExecOk(sess, "INSERT INTO lifecycle VALUES (10, '[0,0,1,0]')");
  const auto after_trunc = CollectIntIds(
      ExecOk(sess,
             "SELECT id FROM lifecycle ORDER BY emb <-> '[1,0,0,0]' "
             "LIMIT 5"));
  ASSERT_EQ(after_trunc.size(), 1U);
  EXPECT_EQ(after_trunc[0], 10);

  // `ALTER TABLE DROP COLUMN CASCADE` drops the HNSW index too.
  ExecOk(sess, "ALTER TABLE lifecycle DROP COLUMN emb CASCADE");
  auto tele_after_drop_col =
      ExecOk(sess, "SELECT index_name FROM pg_catalog.rocksql_vector_indexes");
  EXPECT_TRUE(tele_after_drop_col.rows.empty());

  ExecOk(sess, "DROP TABLE lifecycle");
  ExecOk(sess, "VACUUM");
}

TEST_F(VectorSearchIntegrationTest,
       NullableColumnPlanInvarianceAndIterativeFilteredScan) {
  Session sess(db_.get());
  ExecOk(sess,
         "CREATE TABLE mixed ("
         "  id INT PRIMARY KEY,"
         "  tenant_id INT NOT NULL,"
         "  emb VECTOR(8)"
         ")");

  std::mt19937 rng(321);
  // 300 rows across 30 tenants; tenant 7 has strictly 1 non-NULL vector + 2
  // NULL vectors!
  for (int i = 1; i <= 300; ++i) {
    const int tenant = i % 30;
    if (tenant == 7) {
      if (i == 7) {
        ExecOk(sess, "INSERT INTO mixed VALUES (7, 7, '[1,0,0,0,0,0,0,0]')");
      } else if (i == 37 || i == 67) {
        ExecOk(sess, fmt::format("INSERT INTO mixed VALUES ({}, 7, NULL)", i));
      } else {
        // Assign other rows to tenant 8 so tenant 7 has exactly 3 rows total.
        ExecOk(sess, fmt::format("INSERT INTO mixed VALUES ({}, 8, '{}')", i,
                                 FormatVecLiteral(MakeRandVec(rng, 8))));
      }
    } else {
      ExecOk(sess, fmt::format("INSERT INTO mixed VALUES ({}, {}, '{}')", i,
                               tenant, FormatVecLiteral(MakeRandVec(rng, 8))));
    }
  }

  ExecOk(sess,
         "CREATE INDEX idx_mixed_cos ON mixed USING hnsw "
         "(emb vector_cosine_ops) WITH (m = 12, ef_construction = 48)");
  ExecOk(sess, "ANALYZE mixed");

  // 1. Nullable plan invariance: tenant 7 has 1 non-NULL + 2 NULL rows while
  // LIMIT = 5. `VectorIndexScan` MUST NOT drop the 2 NULL rows!
  const std::string null_sql =
      "SELECT id, emb <=> '[1,0,0,0,0,0,0,0]' AS d FROM mixed "
      "WHERE tenant_id = 7 ORDER BY d LIMIT 5";
  ExecOk(sess, "SET enable_indexscan = on");
  auto hnsw_null_qr = ExecOk(sess, null_sql);
  ExecOk(sess, "SET enable_indexscan = off");
  auto exact_null_qr = ExecOk(sess, null_sql);
  ExecOk(sess, "SET enable_indexscan = on");

  ASSERT_EQ(hnsw_null_qr.rows.size(), 3U);
  ASSERT_EQ(exact_null_qr.rows.size(), 3U);
  EXPECT_EQ(hnsw_null_qr.rows[0][0].GetInt4(), 7);
  EXPECT_FALSE(hnsw_null_qr.rows[0][1].IsNull());
  EXPECT_TRUE(hnsw_null_qr.rows[1][1].IsNull());
  EXPECT_TRUE(hnsw_null_qr.rows[2][1].IsNull());
  EXPECT_EQ(CollectIntIds(hnsw_null_qr), CollectIntIds(exact_null_qr));

  // 2. Selective filtered iterative scan on tenant 3 (10 non-NULL rows) under
  // both `relaxed_order` and `strict_order`.
  const std::string filt_sql =
      "SELECT id FROM mixed WHERE tenant_id = 3 AND emb IS NOT NULL "
      "ORDER BY emb <=> '[1,0,0,0,0,0,0,0]' LIMIT 5";
  ExecOk(sess, "SET enable_indexscan = off");
  const auto exact_filt = CollectIntIds(ExecOk(sess, filt_sql));
  ExecOk(sess, "SET enable_indexscan = on");

  ExecOk(sess, "SET hnsw.iterative_scan = 'relaxed_order'");
  const auto relaxed = CollectIntIds(ExecOk(sess, filt_sql));
  EXPECT_EQ(relaxed.size(), 5U);

  ExecOk(sess, "SET hnsw.iterative_scan = 'strict_order'");
  const auto strict = CollectIntIds(ExecOk(sess, filt_sql));
  EXPECT_EQ(strict.size(), 5U);
  EXPECT_EQ(strict[0], exact_filt[0]);
}

TEST_F(VectorSearchIntegrationTest, MemorySubCapOomAndEvictedFallback) {
  Session sess(db_.get());
  ExecOk(sess,
         "CREATE TABLE mem_t (id INT PRIMARY KEY, emb VECTOR(32) NOT NULL)");

  std::mt19937 rng(555);
  for (int i = 1; i <= 250; ++i) {
    ExecOk(sess, fmt::format("INSERT INTO mem_t VALUES ({}, '{}')", i,
                             FormatVecLiteral(MakeRandVec(rng, 32))));
  }
  ExecOk(sess,
         "CREATE INDEX idx_mem_1 ON mem_t USING hnsw (emb vector_l2_ops) "
         "WITH (m = 16, ef_construction = 64)");
  ExecOk(sess, "ANALYZE mem_t");

  // Evict the resident HNSW index from memory while enforcing a 1-byte
  // `VECTOR_INDEX` sub-cap: reload MUST abort cleanly (cannot fit in budget),
  // queries MUST transparently fall back to exact scan (`fallback=exact`) with
  // exact parity, and `CREATE INDEX ... USING hnsw` MUST fail with `53200
  // OUT_OF_MEMORY`!
  auto tele_rows = db_->vector_index_manager()->GetTelemetryRows();
  ASSERT_EQ(tele_rows.size(), 1U);
  auto vidx = db_->vector_index_manager()->GetIndex(tele_rows[0].index_id);
  ASSERT_NE(vidx, nullptr);
  db_->memory_pool()->SetVectorIndexMemoryBudget(1);
  ASSERT_TRUE(vidx->TryEvictFromMemory(vidx->residency_epoch()));

  const std::string qstr = FormatVecLiteral(MakeRandVec(rng, 32));
  const std::string qsql =
      fmt::format("SELECT id FROM mem_t ORDER BY emb <-> '{}' LIMIT 5", qstr);

  const std::string exp = ExplainText(sess, "EXPLAIN (ANALYZE) " + qsql);
  EXPECT_NE(exp.find("fallback=exact"), std::string::npos) << exp;
  EXPECT_EQ(vidx->state(), SidecarResidencyState::EVICTED);

  ExecOk(sess, "SET enable_indexscan = on");
  const auto evicted_res = CollectIntIds(ExecOk(sess, qsql));
  ExecOk(sess, "SET enable_indexscan = off");
  const auto exact_res = CollectIntIds(ExecOk(sess, qsql));
  ExecOk(sess, "SET enable_indexscan = on");
  EXPECT_EQ(evicted_res, exact_res);

  Status oom_st = ExecErr(
      sess,
      "CREATE INDEX idx_mem_oom ON mem_t USING hnsw (emb vector_cosine_ops)");
  EXPECT_EQ(oom_st.sql_state(), SqlState::OUT_OF_MEMORY) << oom_st.message();
}

TEST_F(VectorSearchIntegrationTest, PaxColumnarAndHnswThreeWayCoexistence) {
  Session sess(db_.get());
  ExecOk(sess,
         "CREATE TABLE htap_vec ("
         "  id INT PRIMARY KEY,"
         "  tenant_id INT NOT NULL,"
         "  category INT NOT NULL,"
         "  emb VECTOR(16) NOT NULL"
         ") WITH (columnar_mode = 'replica')");

  std::mt19937 rng(888);
  constexpr int kRows = 600;
  std::string batch = "INSERT INTO htap_vec VALUES ";
  for (int i = 0; i < kRows; ++i) {
    if (i > 0) {
      batch += ",";
    }
    fmt::format_to(std::back_inserter(batch), "({}, {}, {}, '{}')", i, i % 200,
                   i % 4, FormatVecLiteral(MakeRandVec(rng, 16)));
  }
  ExecOk(sess, batch);
  ExecOk(sess, "CREATE INDEX idx_htap_tenant ON htap_vec (tenant_id)");
  ExecOk(sess,
         "CREATE INDEX idx_htap_hnsw ON htap_vec USING hnsw "
         "(emb vector_cosine_ops) WITH (m = 16, ef_construction = 64)");
  ASSERT_TRUE(db_->FlushSidecar(SidecarKind::COLUMNAR_REPLICA).ok());
  ExecOk(sess, "ANALYZE htap_vec");

  const std::string qvec = FormatVecLiteral(MakeRandVec(rng, 16));

  // Path 1: Unfiltered Top-K -> HNSW `VectorIndexScan`.
  const std::string exp_hnsw = ExplainText(
      sess, fmt::format("EXPLAIN SELECT id FROM htap_vec ORDER BY emb <=> '{}' "
                        "LIMIT 10",
                        qvec));
  EXPECT_NE(exp_hnsw.find("VectorIndexScan on htap_vec using idx_htap_hnsw"),
            std::string::npos)
      << exp_hnsw;

  // Path 2: Highly selective B-Tree filter (`tenant_id = 42`, ~3 rows out of
  // 600) -> `IndexScan` (B-Tree) + `TopN`.
  const std::string exp_btree = ExplainText(
      sess, fmt::format("EXPLAIN SELECT id FROM htap_vec WHERE tenant_id = 42 "
                        "ORDER BY emb <=> '{}' LIMIT 5",
                        qvec));
  EXPECT_NE(exp_btree.find("IndexScan on htap_vec using idx_htap_tenant"),
            std::string::npos)
      << exp_btree;
  EXPECT_EQ(exp_btree.find("VectorIndexScan"), std::string::npos) << exp_btree;

  // Path 3: Analytical full-table `AVG(emb)` grouped by `category` -> PAX
  // `ColumnarScan` with exact parity against row-store!
  const std::string agg_sql =
      "SELECT category, AVG(emb) FROM htap_vec GROUP BY category "
      "ORDER BY category";
  const std::string exp_pax = ExplainText(sess, "EXPLAIN " + agg_sql);
  EXPECT_NE(exp_pax.find("ColumnarScan"), std::string::npos) << exp_pax;

  ExecOk(sess, "SET enable_columnar_scan = on");
  auto pax_qr = ExecOk(sess, agg_sql);
  ExecOk(sess, "SET enable_columnar_scan = off");
  auto row_qr = ExecOk(sess, agg_sql);
  ExecOk(sess, "SET enable_columnar_scan = on");

  ASSERT_EQ(pax_qr.rows.size(), 4U);
  ASSERT_EQ(row_qr.rows.size(), 4U);
  for (size_t i = 0; i < 4U; ++i) {
    EXPECT_EQ(pax_qr.rows[i][0].GetInt4(), row_qr.rows[i][0].GetInt4());
    EXPECT_EQ(pax_qr.rows[i][1].GetVectorBytes(),
              row_qr.rows[i][1].GetVectorBytes());
  }
}

TEST_F(VectorSearchIntegrationTest,
       AlterTableDropPrecedingColumnAndRejectInvalidAlterType) {
  Session sess(db_.get());
  ExecOk(sess,
         "CREATE TABLE evol ("
         "  id INT PRIMARY KEY,"
         "  extra TEXT NOT NULL,"
         "  emb VECTOR(4) NOT NULL,"
         "  note TEXT NOT NULL"
         ")");
  std::mt19937 rng(404);
  for (int i = 1; i <= 200; ++i) {
    ExecOk(sess, fmt::format("INSERT INTO evol VALUES ({}, 'x', '{}', 'n{}')",
                             i, FormatVecLiteral(MakeRandVec(rng, 4)), i));
  }
  ExecOk(sess,
         "CREATE INDEX idx_evol_cos ON evol USING hnsw (emb vector_cosine_ops) "
         "WITH (m = 12, ef_construction = 48)");
  ExecOk(sess, "ANALYZE evol");

  // 1. O(1) `ALTER TABLE DROP COLUMN extra` shifts `emb` from slot 2 -> slot 1
  //    while `note` (`TEXT`) moves into slot 2. Subsequent `INSERT`s and
  //    `UPDATE`s MUST decode `emb` at slot 1 (never slot 2) and remain
  //    searchable via `VectorIndexScan`.
  ExecOk(sess, "ALTER TABLE evol DROP COLUMN extra");
  ExecOk(sess, "INSERT INTO evol VALUES (999, '[1,0,0,0]', 'after_drop')");

  const auto top = CollectIntIds(
      ExecOk(sess, "SELECT id FROM evol ORDER BY emb <=> '[1,0,0,0]' LIMIT 1"));
  ASSERT_EQ(top.size(), 1U);
  EXPECT_EQ(top[0], 999);

  // 2. `ALTER COLUMN emb TYPE TEXT` and `TYPE VECTOR` (unconstrained) MUST be
  //    rejected cleanly while an HNSW index depends on `emb`.
  Status err_text =
      ExecErr(sess, "ALTER TABLE evol ALTER COLUMN emb TYPE TEXT");
  EXPECT_EQ(err_text.sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
      << err_text.message();

  Status err_unconstrained =
      ExecErr(sess, "ALTER TABLE evol ALTER COLUMN emb TYPE VECTOR");
  EXPECT_EQ(err_unconstrained.sql_state(), SqlState::FEATURE_NOT_SUPPORTED)
      << err_unconstrained.message();
}

TEST_F(VectorSearchIntegrationTest, QuantizedSqlSearchRerankAndExplain) {
  Session sess(db_.get());
  ExecOk(sess,
         "CREATE TABLE qvec ("
         "  id INT PRIMARY KEY,"
         "  emb VECTOR(32) NOT NULL"
         ")");

  // Build clustered 32D dataset so BQ, SQ8, and FP16 all exhibit strong
  // directional recall under SQL exact float32 reranking.
  std::mt19937 rng(707);
  std::normal_distribution<float> center_dist(0.0f, 1.0f);
  std::normal_distribution<float> noise_dist(0.0f, 0.25f);
  constexpr int kClusters = 12;
  constexpr int kRows = 240;
  std::vector<std::vector<float>> centers(kClusters, std::vector<float>(32));
  for (auto& c : centers) {
    for (float& x : c) {
      x = center_dist(rng);
    }
  }

  std::string batch = "INSERT INTO qvec VALUES ";
  for (int i = 1; i <= kRows; ++i) {
    if (i > 1) {
      batch += ",";
    }
    std::vector<float> v(32);
    const auto& c = centers[i % kClusters];
    for (size_t d = 0; d < 32; ++d) {
      v[d] = c[d] + noise_dist(rng);
    }
    fmt::format_to(std::back_inserter(batch), "({}, '{}')", i,
                   FormatVecLiteral(v));
  }
  ExecOk(sess, batch);
  ExecOk(sess, "ANALYZE qvec");

  auto measure_mode = [&](std::string_view quant, uint64_t* out_bytes,
                          double* out_recall) {
    ExecOk(sess, fmt::format("CREATE INDEX idx_q_cur ON qvec USING hnsw "
                             "(emb vector_cosine_ops) WITH (m = 16, "
                             "ef_construction = 64, quantization = '{}')",
                             quant));
    auto tel = ExecOk(sess,
                      "SELECT quantization, graph_bytes, reload_count "
                      "FROM pg_catalog.rocksql_vector_indexes "
                      "WHERE index_name = 'idx_q_cur'");
    ASSERT_EQ(tel.rows.size(), 1U);
    EXPECT_EQ(tel.rows[0][0].GetText(), quant);
    EXPECT_EQ(tel.rows[0][2].GetInt8(), 0);
    *out_bytes = static_cast<uint64_t>(tel.rows[0][1].GetInt8());

    const std::string probe = FormatVecLiteral(centers[0]);
    const std::string sql = fmt::format(
        "SELECT id FROM qvec ORDER BY emb <=> '{}' LIMIT 10", probe);
    const std::string exp = ExplainText(sess, "EXPLAIN (ANALYZE) " + sql);
    EXPECT_NE(exp.find("VectorIndexScan"), std::string::npos) << exp;
    EXPECT_EQ(exp.find("fallback=exact"), std::string::npos) << exp;
    if (quant != "none") {
      EXPECT_NE(exp.find(fmt::format("quant={}", quant)), std::string::npos)
          << exp;
    }

    // Measure Recall@10 across 12 cluster-center queries.
    size_t hits = 0;
    for (int ci = 0; ci < kClusters; ++ci) {
      const std::string qsql =
          fmt::format("SELECT id FROM qvec ORDER BY emb <=> '{}' LIMIT 10",
                      FormatVecLiteral(centers[ci]));
      ExecOk(sess, "SET enable_indexscan = off");
      const auto exact_ids = CollectIntIds(ExecOk(sess, qsql));
      ExecOk(sess, "SET enable_indexscan = on");
      const auto ann_ids = CollectIntIds(ExecOk(sess, qsql));
      const std::set<int32_t> gt(exact_ids.begin(), exact_ids.end());
      for (int32_t id : ann_ids) {
        if (gt.contains(id)) {
          ++hits;
        }
      }
    }
    *out_recall =
        static_cast<double>(hits) / static_cast<double>(kClusters * 10);

    // Verify RYOW uncommitted insert with exact distance 0.0 is NEVER dropped
    // under `STRICT_ORDER` or `RELAXED_ORDER` even for quantized `BQ`/`SQ8`!
    ExecOk(sess, "BEGIN");
    ExecOk(sess, fmt::format("INSERT INTO qvec VALUES (99999, '{}')", probe));
    ExecOk(sess, "SET LOCAL hnsw.iterative_scan = 'strict_order'");
    const auto ryow_top = CollectIntIds(ExecOk(sess, sql));
    ASSERT_FALSE(ryow_top.empty());
    EXPECT_EQ(ryow_top[0], 99999) << "quant=" << quant;
    ExecOk(sess, "ROLLBACK");

    ExecOk(sess, "DROP INDEX idx_q_cur");
  };

  uint64_t bytes_none = 0;
  uint64_t bytes_fp16 = 0;
  uint64_t bytes_sq8 = 0;
  uint64_t bytes_bq = 0;
  double rec_none = 0.0;
  double rec_fp16 = 0.0;
  double rec_sq8 = 0.0;
  double rec_bq = 0.0;

  measure_mode("none", &bytes_none, &rec_none);
  measure_mode("fp16", &bytes_fp16, &rec_fp16);
  measure_mode("sq8", &bytes_sq8, &rec_sq8);
  ExecOk(sess, "SET hnsw.rerank_factor = 6");
  measure_mode("bq", &bytes_bq, &rec_bq);
  ExecOk(sess, "RESET hnsw.rerank_factor");

  EXPECT_LT(bytes_fp16, bytes_none);
  EXPECT_LT(bytes_sq8, bytes_fp16);
  EXPECT_LT(bytes_bq, bytes_sq8);
  EXPECT_GE(rec_none, 0.95);
  EXPECT_GE(rec_fp16, 0.95);
  EXPECT_GE(rec_sq8, 0.92);
  EXPECT_GE(rec_bq, 0.85);
}

TEST_F(VectorSearchIntegrationTest,
       SingleFlightColdIndexReloadWithPostEvictionDml) {
  Session sess(db_.get());
  ExecOk(sess,
         "CREATE TABLE reload_t (id INT PRIMARY KEY, emb VECTOR(16) NOT NULL)");

  std::mt19937 rng(919);
  for (int i = 1; i <= 200; ++i) {
    // Keep rows away from `[1, 0, ...]` so our post-eviction insert stands out.
    std::vector<float> v = MakeRandVec(rng, 16);
    v[0] = -std::abs(v[0]) - 0.5f;
    ExecOk(sess, fmt::format("INSERT INTO reload_t VALUES ({}, '{}')", i,
                             FormatVecLiteral(v)));
  }
  ExecOk(sess,
         "CREATE INDEX idx_reload_sq8 ON reload_t USING hnsw "
         "(emb vector_cosine_ops) WITH (m = 12, ef_construction = 48, "
         "quantization = 'sq8')");
  ExecOk(sess, "ANALYZE reload_t");

  auto tele_before = db_->vector_index_manager()->GetTelemetryRows();
  ASSERT_EQ(tele_before.size(), 1U);
  auto vidx = db_->vector_index_manager()->GetIndex(tele_before[0].index_id);
  ASSERT_NE(vidx, nullptr);
  EXPECT_EQ(vidx->reload_count(), 0U);

  // Evict resident graph from memory (`READY -> EVICTED`).
  ASSERT_TRUE(vidx->TryEvictFromMemory(vidx->residency_epoch()));
  EXPECT_EQ(vidx->state(), SidecarResidencyState::EVICTED);

  // Commit post-eviction DML while the index is cold on disk:
  //   - INSERT exact target row `id = 9999`
  //   - DELETE existing row `id = 2`
  //   - UPDATE existing row `id = 1`
  ExecOk(sess,
         "INSERT INTO reload_t VALUES "
         "(9999, '[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]')");
  ExecOk(sess, "DELETE FROM reload_t WHERE id = 2");
  ExecOk(sess,
         "UPDATE reload_t SET emb = '[0.9,0.1,0,0,0,0,0,0,0,0,0,0,0,0,0,0]' "
         "WHERE id = 1");

  // Fire an 8-thread stampede simultaneously against the evicted index.
  constexpr int kThreads = 8;
  std::atomic<int> ready_count{0};
  std::atomic<bool> go{false};
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  workers.reserve(kThreads);

  const std::string qsql =
      "SELECT id FROM reload_t "
      "ORDER BY emb <=> '[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]' LIMIT 5";

  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&]() {
      Session ws(db_.get());
      (void)ws.Execute("SET hnsw.catchup_timeout_ms = 5000");
      ready_count.fetch_add(1, std::memory_order_acq_rel);
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      auto res = ws.Execute(qsql);
      if (!res.ok() || res.value().empty() || res.value()[0].rows.size() < 2U) {
        failures.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      const auto& rows = res.value()[0].rows;
      const int32_t top1 = rows[0][0].GetInt4();
      const int32_t top2 = rows[1][0].GetInt4();
      if (top1 != 9999 || top2 != 1) {
        failures.fetch_add(1, std::memory_order_relaxed);
      }
      for (const auto& r : rows) {
        if (r[0].GetInt4() == 2) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }

  while (ready_count.load(std::memory_order_acquire) < kThreads) {
    std::this_thread::yield();
  }
  go.store(true, std::memory_order_release);
  for (auto& w : workers) {
    w.join();
  }
  EXPECT_EQ(failures.load(), 0);

  // Verify strictly single-flight reload (`reload_count == 1`), `READY` state,
  // and subsequent queries serve directly from HNSW with zero `fallback=exact`.
  auto tel_after = ExecOk(sess,
                          "SELECT state, quantization, reload_count "
                          "FROM pg_catalog.rocksql_vector_indexes "
                          "WHERE index_name = 'idx_reload_sq8'");
  ASSERT_EQ(tel_after.rows.size(), 1U);
  EXPECT_EQ(tel_after.rows[0][0].GetText(), "READY");
  EXPECT_EQ(tel_after.rows[0][1].GetText(), "sq8");
  EXPECT_EQ(tel_after.rows[0][2].GetInt8(), 1);

  const std::string exp = ExplainText(sess, "EXPLAIN (ANALYZE) " + qsql);
  EXPECT_NE(exp.find("VectorIndexScan"), std::string::npos) << exp;
  EXPECT_NE(exp.find("quant=sq8"), std::string::npos) << exp;
  EXPECT_EQ(exp.find("fallback=exact"), std::string::npos) << exp;
}

TEST_F(VectorSearchIntegrationTest,
       AntiThrashBudgetCapProtectsSiblingResidentIndex) {
  Session sess(db_.get());
  ExecOk(sess,
         "CREATE TABLE small_t (id INT PRIMARY KEY, emb VECTOR(8) NOT NULL)");
  ExecOk(sess,
         "CREATE TABLE big_t (id INT PRIMARY KEY, emb VECTOR(64) NOT NULL)");

  std::mt19937 rng(1234);
  for (int i = 1; i <= 60; ++i) {
    ExecOk(sess, fmt::format("INSERT INTO small_t VALUES ({}, '{}')", i,
                             FormatVecLiteral(MakeRandVec(rng, 8))));
  }
  for (int i = 1; i <= 350; ++i) {
    ExecOk(sess, fmt::format("INSERT INTO big_t VALUES ({}, '{}')", i,
                             FormatVecLiteral(MakeRandVec(rng, 64))));
  }

  ExecOk(sess,
         "CREATE INDEX idx_small_bq ON small_t USING hnsw "
         "(emb vector_cosine_ops) WITH (m = 8, ef_construction = 32, "
         "quantization = 'bq')");
  ExecOk(sess,
         "CREATE INDEX idx_big_f32 ON big_t USING hnsw "
         "(emb vector_l2_ops) WITH (m = 16, ef_construction = 64)");
  ExecOk(sess, "ANALYZE small_t");
  ExecOk(sess, "ANALYZE big_t");

  std::shared_ptr<VectorIndex> small_idx;
  std::shared_ptr<VectorIndex> big_idx;
  for (const auto& row : db_->vector_index_manager()->GetTelemetryRows()) {
    auto ptr = db_->vector_index_manager()->GetIndex(row.index_id);
    if (row.index_name == "idx_small_bq") {
      small_idx = ptr;
    } else if (row.index_name == "idx_big_f32") {
      big_idx = ptr;
    }
  }
  ASSERT_NE(small_idx, nullptr);
  ASSERT_NE(big_idx, nullptr);

  const uint64_t small_bytes = small_idx->tracked_bytes();
  const uint64_t big_bytes = big_idx->tracked_bytes();
  ASSERT_GT(big_bytes, small_bytes * 2u);

  // Evict `big_idx`, then set total `VECTOR_INDEX` budget strictly below
  // `big_bytes` (while comfortably above `small_bytes`).
  ASSERT_TRUE(big_idx->TryEvictFromMemory(big_idx->residency_epoch()));
  db_->memory_pool()->SetVectorIndexMemoryBudget(small_bytes +
                                                 (big_bytes / 2u));

  // Querying `big_t` MUST abort reload with backoff and fall back cleanly
  // without evicting sibling `small_idx`!
  const std::string big_sql =
      fmt::format("SELECT id FROM big_t ORDER BY emb <-> '{}' LIMIT 5",
                  FormatVecLiteral(MakeRandVec(rng, 64)));
  const std::string exp = ExplainText(sess, "EXPLAIN (ANALYZE) " + big_sql);
  EXPECT_NE(exp.find("fallback=exact"), std::string::npos) << exp;
  EXPECT_EQ(big_idx->state(), SidecarResidencyState::EVICTED);
  EXPECT_EQ(big_idx->reload_count(), 0U);

  // Sibling resident index MUST remain completely untouched!
  EXPECT_EQ(small_idx->state(), SidecarResidencyState::READY);
  EXPECT_EQ(small_idx->tracked_bytes(), small_bytes);
}

TEST_F(VectorSearchIntegrationTest,
       ConcurrentDropIndexDuringColdReloadReleasesAllBytes) {
  Session sess(db_.get());
  ExecOk(sess,
         "CREATE TABLE drop_race_t (id INT PRIMARY KEY, emb VECTOR(32) NOT "
         "NULL)");

  std::mt19937 rng(2027);
  for (int i = 1; i <= 200; ++i) {
    ExecOk(sess, fmt::format("INSERT INTO drop_race_t VALUES ({}, '{}')", i,
                             FormatVecLiteral(MakeRandVec(rng, 32))));
  }
  ExecOk(sess, "ANALYZE drop_race_t");

  for (int iter = 0; iter < 3; ++iter) {
    const std::string idx_name = fmt::format("idx_race_{}", iter);
    ExecOk(sess, fmt::format("CREATE INDEX {} ON drop_race_t USING hnsw "
                             "(emb vector_l2_ops) WITH (quantization = 'fp16')",
                             idx_name));

    auto tele = db_->vector_index_manager()->GetTelemetryRows();
    ASSERT_EQ(tele.size(), 1U);
    auto vidx = db_->vector_index_manager()->GetIndex(tele[0].index_id);
    ASSERT_NE(vidx, nullptr);
    ASSERT_TRUE(vidx->TryEvictFromMemory(vidx->residency_epoch()));

    std::atomic<bool> go{false};
    const std::string qsql =
        fmt::format("SELECT id FROM drop_race_t ORDER BY emb <-> '{}' LIMIT 5",
                    FormatVecLiteral(MakeRandVec(rng, 32)));

    std::thread reader([&]() {
      Session rs(db_.get());
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      // Reader either succeeds via reload/fallback or observes table/index
      // change cleanly; must never crash or deadlock.
      (void)rs.Execute(qsql);
    });

    std::thread dropper([&]() {
      Session ds(db_.get());
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      ExecOk(ds, fmt::format("DROP INDEX {}", idx_name));
    });

    go.store(true, std::memory_order_release);
    reader.join();
    dropper.join();

    // Wait briefly for any in-flight background reload task to finish aborting
    // cleanly, then verify zero leaked `VECTOR_INDEX` bytes.
    for (int spin = 0; spin < 100 && db_->memory_pool()->VectorIndexBytes() > 0;
         ++spin) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_EQ(db_->memory_pool()->VectorIndexBytes(), 0U);
    EXPECT_TRUE(db_->vector_index_manager()->GetTelemetryRows().empty());
  }
}

TEST_F(VectorSearchIntegrationTest,
       InstantAlterTableAdvancesVectorVisibleTsWithoutStall) {
  Session sess(db_.get());
  ExecOk(sess,
         "CREATE TABLE alter_vis_t (id INT PRIMARY KEY, emb VECTOR(3) NOT "
         "NULL)");

  // Seed enough rows so CBO prefers `VectorIndexScan` over a sequential scan.
  for (int i = 1; i <= 120; ++i) {
    ExecOk(sess, fmt::format("INSERT INTO alter_vis_t VALUES ({}, '[{},{},0]')",
                             i, i, i));
  }
  ExecOk(sess,
         "CREATE INDEX idx_alter_vis ON alter_vis_t USING hnsw "
         "(emb vector_l2_ops)");
  ExecOk(sess, "ANALYZE alter_vis_t");

  // 1. Metadata-only instant `ALTER TABLE ADD COLUMN` advances the table's
  //    `TableWriteTsTracker` without emitting row-level `ChangeStream` deltas.
  //    `VectorIndexManager::OnTableCommitted` must advance `visible_ts` to at
  //    least the DDL `commit_ts` so immediate ANN queries do not stall or fall
  //    back to an exact scan.
  ExecOk(sess, "ALTER TABLE alter_vis_t ADD COLUMN note TEXT DEFAULT 'x'");
  const uint64_t ddl_commit_ts = db_->txn_manager()->CurrentTimestamp();

  auto tele = db_->vector_index_manager()->GetTelemetryRows();
  ASSERT_EQ(tele.size(), 1U);
  EXPECT_GE(tele[0].visible_ts, ddl_commit_ts);

  ExecOk(sess, "SET hnsw.catchup_timeout_ms = 5");
  const std::string qsql =
      "SELECT id FROM alter_vis_t ORDER BY emb <-> '[1,1,0]' LIMIT 3";
  const std::string exp = ExplainText(sess, "EXPLAIN (ANALYZE) " + qsql);
  EXPECT_NE(exp.find("VectorIndexScan"), std::string::npos) << exp;
  EXPECT_EQ(exp.find("fallback=exact"), std::string::npos) << exp;

  auto res = ExecOk(sess, qsql);
  ASSERT_EQ(res.rows.size(), 3U);
  EXPECT_EQ(res.rows[0][0].GetInt4(), 1);

  // 2. Explicit transaction combining DML (`INSERT`) + instant `ALTER TABLE`
  //    in the same commit: `OnTableCommitted` must sync the same-txn DML into
  //    the HNSW delta store BEFORE advancing `visible_ts`, so the newly
  //    inserted row is immediately visible through `VectorIndexScan`.
  ExecOk(sess, "BEGIN");
  ExecOk(sess, "INSERT INTO alter_vis_t (id, emb) VALUES (999, '[0,0,0]')");
  ExecOk(sess, "ALTER TABLE alter_vis_t ADD COLUMN tag INT DEFAULT 7");
  ExecOk(sess, "COMMIT");

  const uint64_t combined_commit_ts = db_->txn_manager()->CurrentTimestamp();
  tele = db_->vector_index_manager()->GetTelemetryRows();
  ASSERT_EQ(tele.size(), 1U);
  EXPECT_GE(tele[0].visible_ts, combined_commit_ts);

  const std::string qsql2 =
      "SELECT id FROM alter_vis_t ORDER BY emb <-> '[0,0,0]' LIMIT 1";
  const std::string exp2 = ExplainText(sess, "EXPLAIN (ANALYZE) " + qsql2);
  EXPECT_NE(exp2.find("VectorIndexScan"), std::string::npos) << exp2;
  EXPECT_EQ(exp2.find("fallback=exact"), std::string::npos) << exp2;

  auto res2 = ExecOk(sess, qsql2);
  ASSERT_EQ(res2.rows.size(), 1U);
  EXPECT_EQ(res2.rows[0][0].GetInt4(), 999);
}

TEST_F(VectorSearchIntegrationTest,
       RapidBackToBackCommitsDoNotLoseVectorWakeSync) {
  Session sess(db_.get());
  ExecOk(sess,
         "CREATE TABLE burst_vec_t (id INT PRIMARY KEY, emb VECTOR(3) NOT "
         "NULL)");

  for (int i = 1; i <= 100; ++i) {
    ExecOk(sess, fmt::format("INSERT INTO burst_vec_t VALUES ({}, '[{},0,0]')",
                             i, i + 100));
  }
  ExecOk(sess,
         "CREATE INDEX idx_burst_vec ON burst_vec_t USING hnsw "
         "(emb vector_l2_ops)");
  ExecOk(sess, "ANALYZE burst_vec_t");

  // Rapid burst of 50 autocommit writes exercises `WakeSync()` arriving while a
  // prior `RunCooperativeSyncPass()` is clearing `sync_scheduled_`.
  for (int i = 101; i <= 150; ++i) {
    ExecOk(sess, fmt::format("INSERT INTO burst_vec_t VALUES ({}, '[{},0,0]')",
                             i, 151 - i));
  }

  ExecOk(sess, "SET hnsw.catchup_timeout_ms = 200");
  const std::string qsql =
      "SELECT id FROM burst_vec_t ORDER BY emb <-> '[1,0,0]' LIMIT 5";
  const std::string exp = ExplainText(sess, "EXPLAIN (ANALYZE) " + qsql);
  EXPECT_NE(exp.find("VectorIndexScan"), std::string::npos) << exp;
  EXPECT_EQ(exp.find("fallback=exact"), std::string::npos) << exp;

  auto res = ExecOk(sess, qsql);
  ASSERT_EQ(res.rows.size(), 5U);
  EXPECT_EQ(res.rows[0][0].GetInt4(), 150);
}

TEST_F(VectorSearchIntegrationTest,
       InstantAlterFollowedByFullRewriteSuppressesBulkChangeCapture) {
  Session sess(db_.get());
  ExecOk(sess,
         "CREATE TABLE rewrite_cs_t (id INT PRIMARY KEY, emb VECTOR(3) NOT "
         "NULL)");

  for (int i = 1; i <= 60; ++i) {
    ExecOk(sess, fmt::format("INSERT INTO rewrite_cs_t VALUES ({}, '[{},0,0]')",
                             i, i));
  }
  ExecOk(sess,
         "CREATE INDEX idx_rewrite_cs ON rewrite_cs_t USING hnsw "
         "(emb vector_l2_ops)");
  ExecOk(sess, "ANALYZE rewrite_cs_t");

  auto tele_before = db_->vector_index_manager()->GetTelemetryRows();
  ASSERT_EQ(tele_before.size(), 1U);
  const uint32_t table_id = tele_before[0].table_id;
  const uint64_t old_artifact_id = tele_before[0].artifact_id;

  // Subscribe to `ChangeStream` before the combined DDL transaction so we can
  // verify whether bulk-rewrite rows leaked into the bounded change ring.
  ChangeStream* cs = db_->change_stream();
  ASSERT_NE(cs, nullptr);
  ChangeStream::Subscription sub = cs->Subscribe({table_id});

  // Combine an instant metadata-only `ALTER TABLE` (`preserves_existing_index`)
  // with a full-table rewrite (`ALTER COLUMN id TYPE BIGINT`, which allocates
  // new `index_id`s and rotates all HNSW `artifact_id`s) in one transaction.
  ExecOk(sess, "BEGIN");
  ExecOk(sess, "ALTER TABLE rewrite_cs_t ADD COLUMN note TEXT DEFAULT 'x'");
  ExecOk(sess, "ALTER TABLE rewrite_cs_t ALTER COLUMN id TYPE BIGINT");
  ExecOk(sess, "COMMIT");

  // Full-table rewrite rotated all HNSW artifacts, so bulk-rewrite capture into
  // `ChangeStream` MUST stay suppressed (`TIMEOUT` -> zero captured events).
  std::vector<ChangeBatch> batches;
  uint64_t resync_ts = 0;
  const ChangePollStatus poll_st =
      cs->Poll(&sub, /*timeout_ms=*/0, &batches, &resync_ts);
  EXPECT_EQ(poll_st, ChangePollStatus::TIMEOUT);
  EXPECT_TRUE(batches.empty());
  sub.Close();

  // Verify the HNSW index rotated cleanly to a fresh artifact and serves exact
  // ANN results after the rewrite.
  auto tele_after = db_->vector_index_manager()->GetTelemetryRows();
  ASSERT_EQ(tele_after.size(), 1U);
  EXPECT_NE(tele_after[0].artifact_id, old_artifact_id);

  auto res = ExecOk(
      sess, "SELECT id FROM rewrite_cs_t ORDER BY emb <-> '[1,0,0]' LIMIT 3");
  ASSERT_EQ(res.rows.size(), 3U);
  EXPECT_EQ(res.rows[0][0].GetInt8(), 1);
}

}  // namespace
}  // namespace rocksql
