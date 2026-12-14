// =============================================================================
// tests/integration/bm25_hybrid_search_integration_test.cpp
// =============================================================================
//
// End-to-end integration tests for Native BM25/BM25F Full-Text Search and
// Hybrid Vector + Full-Text Reciprocal Rank Fusion (RRF):
//   1. Single-column & multi-column weighted BM25F (`STANDARD` + CJK,
//      `ENGLISH` Porter stemming + stopwords, `SIMPLE`), phrases (`"foo bar"`,
//      `"foo foo"`), boolean `AND` / `-term` / `NOT`, UTF-8 `bm25_snippet`,
//      unordered `COUNT(*)`, and exact EXPLAIN `(bm25: ...)` telemetry.
//   2. Tokenizer plan invariance (`Bm25IndexScan` vs `B-Tree + __bm25_match_tok`
//      vs `SeqScan + __bm25_match_tok`), compound `ROUND(bm25_score(...))`
//      substitution, and `!require_match` zero-score padding / `NULL` queries.
//   3. MVCC `REPEATABLE READ` snapshot isolation + uncommitted RYOW (`INSERT`,
//      `UPDATE`, `DELETE`, `SET body = NULL`, `SAVEPOINT`, `ROLLBACK`).
//   4. Online non-blocking `CREATE INDEX ... USING bm25` under concurrent OLTP
//      DML, `VACUUM`, `TRUNCATE`, O(1) `ALTER TABLE DROP COLUMN` (surviving
//      shift + touching retirement), `ALTER COLUMN TYPE` guard, conflicting
//      tokenizer guard, `DROP INDEX`/`DROP TABLE`, `rocksql_text_indexes`,
//      `pg_get_indexdef`, and `bm25.catchup_timeout_ms`.
//   5. Cold-reload concurrency & `TEXT_INDEX` memory governance: 8-thread
//      single-flight cold reload (`reload_count == 1`) + post-eviction DML,
//      anti-thrash budget rejection preserving hot sibling (`fallback=exact`),
//      and concurrent `DROP INDEX` during reload (`0` leaked pool bytes).
//   6. Hybrid Vector (`SQ8` HNSW) + Full-Text (`BM25F`) RRF 2-level CTE query
//      verifying BOTH `VectorIndexScan` and `Bm25IndexScan` in one `EXPLAIN`
//      plan plus `rrf_score` & `rrf_score_weighted` ranking accuracy.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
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
#include "text_index/text_index_manager.hpp"

namespace rocksql {
namespace {

std::string MakeUnitVecLiteral(std::mt19937& rng, size_t dim) {
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<float> v(dim);
  float norm_sq = 0.0f;
  for (float& x : v) {
    x = dist(rng);
    norm_sq += x * x;
  }
  const float inv = 1.0f / std::sqrt(std::max(norm_sq, 1e-6f));
  std::string s = "[";
  for (size_t i = 0; i < dim; ++i) {
    if (i > 0) {
      s.push_back(',');
    }
    fmt::format_to(std::back_inserter(s), "{:.5f}", v[i] * inv);
  }
  s.push_back(']');
  return s;
}

class Bm25HybridIntegrationTest : public ::testing::Test {
 protected:
  void SetUp() override { OpenDb(DbConfig{}); }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(db_dir_, ec);
  }

  void OpenDb(DbConfig cfg) {
    db_.reset();
    if (db_dir_.empty()) {
      const auto* info =
          ::testing::UnitTest::GetInstance()->current_test_info();
      const auto nonce =
          std::chrono::steady_clock::now().time_since_epoch().count();
      db_dir_ = std::filesystem::temp_directory_path() /
                ("rocksql_bm25_integ_" + std::string(info->name()) + "_" +
                 std::to_string(nonce));
      std::filesystem::remove_all(db_dir_);
    }
    cfg.data_dir = db_dir_.string();
    cfg.gc_interval_ms = 0;
    cfg.auto_analyze_interval_ms = 0;
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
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
      if (!row.empty()) {
        out += row[0].ToPgText();
        out.push_back('\n');
      }
    }
    return out;
  }

  std::vector<int32_t> CollectInt4Col(const QueryResult& qr, size_t col = 0) {
    std::vector<int32_t> out;
    out.reserve(qr.rows.size());
    for (const auto& row : qr.rows) {
      out.push_back(row[col].GetInt4());
    }
    return out;
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

// -----------------------------------------------------------------------------
// 1. Single & Multi-Column BM25F, CJK / English / Simple, Phrases & Snippets
// -----------------------------------------------------------------------------
TEST_F(Bm25HybridIntegrationTest,
       SingleAndMultiColumnBm25FTokenizersPhrasesAndSnippets) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE docs ("
         "  id INT PRIMARY KEY,"
         "  title TEXT,"
         "  body TEXT"
         ")");

  // Insert 300 filler rows + targeted anchor rows so CBO confidently selects
  // `Bm25IndexScan` over `SeqScan`.
  std::string batch = "INSERT INTO docs VALUES ";
  for (int i = 1; i <= 300; ++i) {
    if (i > 1) {
      batch += ",";
    }
    batch += fmt::format(
        "({}, 'Filler Report {}', 'routine quarterly telemetry record {}')", i,
        i, i);
  }
  ExecOk(*sess, batch);

  ExecOk(*sess,
         "INSERT INTO docs VALUES "
         "(1001, 'Vector Database Architecture', "
         " 'Modern storage engines support fast indexing and transactions.'),"
         "(1002, 'Storage Engine Internals', "
         " 'A vector database combines vector search with relational ACID.'),"
         "(1003, 'Distributed Consensus Notes', "
         " 'Database vector pipelines without adjacency do not match phrase.'),"
         "(1004, '重复词测试', "
         " 'foo foo bar and RockSQL 原生全文检索支持中文数据库查询。'),"
         "(1005, 'Legacy Archive', "
         " 'vector database deprecated archive legacy copy')");

  ExecOk(*sess,
         "CREATE INDEX idx_docs_tb_bm25f ON docs USING bm25 (title, body) "
         "WITH (tokenizer = 'standard', k1 = 1.2, b = 0.75, "
         "      weights = '2.0,1.0')");
  ExecOk(*sess,
         "CREATE INDEX idx_docs_body_std ON docs USING bm25 (body) "
         "WITH (tokenizer = 'standard')");
  ExecOk(*sess, "ANALYZE docs");

  // 1a. Multi-column BM25F: title weight 2.0 makes id=1001 outrank id=1002!
  const std::string ex_bm25f = ExplainText(
      *sess,
      "EXPLAIN (ANALYZE, BUFFERS) "
      "SELECT id, bm25_score(title, body, 'vector database') AS s "
      "FROM docs WHERE bm25_match(title, body, 'vector database') "
      "ORDER BY bm25_score(title, body, 'vector database') DESC LIMIT 5");
  EXPECT_NE(ex_bm25f.find("Bm25IndexScan on docs using idx_docs_tb_bm25f"),
            std::string::npos)
      << ex_bm25f;
  EXPECT_NE(ex_bm25f.find("(bm25:"), std::string::npos) << ex_bm25f;
  EXPECT_EQ(ex_bm25f.find("fallback=exact"), std::string::npos) << ex_bm25f;

  QueryResult bf = ExecOk(
      *sess,
      "SELECT id, bm25_score(title, body, 'vector database') AS s "
      "FROM docs WHERE bm25_match(title, body, 'vector database') "
      "ORDER BY bm25_score(title, body, 'vector database') DESC LIMIT 5");
  ASSERT_GE(bf.rows.size(), 3u);
  EXPECT_EQ(bf.rows[0][0].GetInt4(), 1001);
  EXPECT_GT(bf.rows[0][1].GetFloat8(), bf.rows[1][1].GetFloat8());

  // 1b. Phrase search `"vector database"` excludes non-adjacent id=1003,
  //     and negated term `-deprecated` excludes id=1005!
  QueryResult phrase = ExecOk(
      *sess,
      "SELECT id FROM docs "
      "WHERE bm25_match(title, body, '\"vector database\" -deprecated') "
      "ORDER BY bm25_score(title, body, '\"vector database\" -deprecated') "
      "DESC LIMIT 5");
  auto phrase_ids = CollectInt4Col(phrase);
  ASSERT_EQ(phrase_ids.size(), 2u);
  EXPECT_EQ(phrase_ids[0], 1001);
  EXPECT_EQ(phrase_ids[1], 1002);

  // 1c. Repeated-token phrase `"foo foo"` and CJK bigram `数据库` via `@@@`.
  QueryResult rep =
      ExecOk(*sess, "SELECT id FROM docs WHERE body @@@ '\"foo foo\"'");
  EXPECT_EQ(CollectInt4Col(rep), (std::vector<int32_t>{1004}));

  QueryResult cjk =
      ExecOk(*sess, "SELECT id FROM docs WHERE body @@@ '全文检索'");
  EXPECT_EQ(CollectInt4Col(cjk), (std::vector<int32_t>{1004}));

  // 1d. `bm25_snippet` preserves valid UTF-8 boundaries with CJK + ASCII!
  QueryResult snip =
      ExecOk(*sess,
             "SELECT bm25_snippet(body, '全文检索', 64, '<b>', '</b>') "
             "FROM docs WHERE id = 1004");
  ASSERT_EQ(snip.rows.size(), 1u);
  const std::string snip_txt = snip.rows[0][0].GetText();
  EXPECT_NE(snip_txt.find("<b>"), std::string::npos) << snip_txt;
  EXPECT_NE(snip_txt.find("</b>"), std::string::npos) << snip_txt;

  // 1e. Unordered `COUNT(*) WHERE body @@@ 'vector'` uses zero-column
  //     `Bm25IndexScan` and returns exact match count (1002, 1003, 1005 = 3).
  const std::string ex_cnt = ExplainText(
      *sess, "EXPLAIN SELECT COUNT(*) FROM docs WHERE body @@@ 'vector'");
  EXPECT_NE(ex_cnt.find("Bm25IndexScan on docs using idx_docs_body_std"),
            std::string::npos)
      << ex_cnt;
  QueryResult cnt =
      ExecOk(*sess, "SELECT COUNT(*) FROM docs WHERE body @@@ 'vector'");
  ASSERT_EQ(cnt.rows.size(), 1u);
  EXPECT_EQ(cnt.rows[0][0].GetInt8(), 3);

  // 1f. `SIMPLE` tokenizer preserves literal tokens without stemming or
  //     stop-word stripping (`the` matches literally; `running` does NOT match
  //     `run`).
  ExecOk(*sess, "CREATE TABLE simple_docs (id INT PRIMARY KEY, body TEXT)");
  ExecOk(*sess,
         "INSERT INTO simple_docs VALUES "
         "(1, 'the runner runs fast'), (2, 'running databases')");
  ExecOk(*sess,
         "CREATE INDEX idx_simple_body ON simple_docs USING bm25 (body) "
         "WITH (tokenizer = 'simple')");
  QueryResult simple_the = ExecOk(
      *sess, "SELECT id FROM simple_docs WHERE body @@@ 'the' ORDER BY id");
  EXPECT_EQ(CollectInt4Col(simple_the), (std::vector<int32_t>{1}));
  QueryResult simple_run = ExecOk(
      *sess, "SELECT id FROM simple_docs WHERE body @@@ 'run' ORDER BY id");
  EXPECT_TRUE(simple_run.rows.empty());
}

// -----------------------------------------------------------------------------
// 2. Tokenizer Plan Invariance, Compound Score Substitution & Unfiltered Pad
// -----------------------------------------------------------------------------
TEST_F(Bm25HybridIntegrationTest,
       TokenizerPlanInvarianceCompoundScoreAndUnfilteredFallback) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE articles ("
         "  id INT PRIMARY KEY,"
         "  tenant_id INT NOT NULL,"
         "  title TEXT,"
         "  body TEXT"
         ")");

  std::string batch = "INSERT INTO articles VALUES ";
  for (int i = 1; i <= 400; ++i) {
    if (i > 1) {
      batch += ",";
    }
    const int tenant = (i <= 3) ? 42 : (100 + i);
    const std::string body =
        (i == 1)   ? "The engines are running queries rapidly."
        : (i == 2) ? "She runs distributed queries every day."
        : (i == 3) ? "Unrelated finance ledger summary."
                   : fmt::format("generic telemetry line {}", i);
    const std::string title =
        (i == 1) ? "Hybrid RAG Running Guide" : fmt::format("Doc {}", i);
    batch += fmt::format("({}, {}, '{}', '{}')", i, tenant, title, body);
  }
  ExecOk(*sess, batch);

  ExecOk(*sess, "CREATE INDEX idx_art_tenant ON articles (tenant_id)");
  ExecOk(*sess,
         "CREATE INDEX idx_art_body_en ON articles USING bm25 (body) "
         "WITH (tokenizer = 'english')");
  ExecOk(*sess,
         "CREATE INDEX idx_art_tb_en ON articles USING bm25 (title, body) "
         "WITH (tokenizer = 'english', weights = '2.0,1.0')");
  ExecOk(*sess, "ANALYZE articles");

  // 2a. Tokenizer Plan Invariance on `'english'` index:
  //     Query `'run'` stems identically to `'running'` (id=1) & `'runs'` (id=2)
  //     across ALL THREE physical paths:
  //       (i)   Bm25IndexScan (`WHERE body @@@ 'run'`)
  //       (ii)  B-Tree IndexScan + `__bm25_match_tok` (`tenant_id = 42 AND ...`)
  //       (iii) SeqScan + `__bm25_match_tok` (`enable_indexscan = off`)
  const std::string ex_bm25 = ExplainText(
      *sess, "EXPLAIN SELECT id FROM articles WHERE body @@@ 'run'");
  EXPECT_NE(ex_bm25.find("Bm25IndexScan"), std::string::npos) << ex_bm25;

  QueryResult via_bm25 =
      ExecOk(*sess, "SELECT id FROM articles WHERE body @@@ 'run' ORDER BY id");
  EXPECT_EQ(CollectInt4Col(via_bm25), (std::vector<int32_t>{1, 2}));

  const std::string ex_btree =
      ExplainText(*sess,
                  "EXPLAIN SELECT id FROM articles "
                  "WHERE tenant_id = 42 AND body @@@ 'run'");
  EXPECT_NE(ex_btree.find("IndexScan on articles using idx_art_tenant"),
            std::string::npos)
      << ex_btree;
  EXPECT_EQ(ex_btree.find("Bm25IndexScan"), std::string::npos) << ex_btree;

  QueryResult via_btree =
      ExecOk(*sess,
             "SELECT id FROM articles WHERE tenant_id = 42 AND body @@@ 'run' "
             "ORDER BY id");
  EXPECT_EQ(CollectInt4Col(via_btree), (std::vector<int32_t>{1, 2}));

  ExecOk(*sess, "SET enable_indexscan = off");
  QueryResult via_seq =
      ExecOk(*sess, "SELECT id FROM articles WHERE body @@@ 'run' ORDER BY id");
  ExecOk(*sess, "SET enable_indexscan = on");
  EXPECT_EQ(CollectInt4Col(via_seq), (std::vector<int32_t>{1, 2}));

  // 2b. Compound `ROUND(bm25_score(...)::numeric, 4)` projection substitution:
  //     must match raw `bm25_score(...)` rounded to 4 decimals (true corpus IDF
  //     from `Bm25IndexScan`, NOT single-doc fallback).
  QueryResult raw_scores =
      ExecOk(*sess,
             "SELECT id, bm25_score(title, body, 'running') AS s "
             "FROM articles WHERE bm25_match(title, body, 'running') "
             "ORDER BY bm25_score(title, body, 'running') DESC LIMIT 2");
  QueryResult rounded_scores = ExecOk(
      *sess,
      "SELECT id, ROUND(bm25_score(title, body, 'running')::numeric, 4) AS rs "
      "FROM articles WHERE bm25_match(title, body, 'running') "
      "ORDER BY bm25_score(title, body, 'running') DESC LIMIT 2");
  ASSERT_EQ(raw_scores.rows.size(), 2u);
  ASSERT_EQ(rounded_scores.rows.size(), 2u);
  for (size_t i = 0; i < 2; ++i) {
    EXPECT_EQ(raw_scores.rows[i][0].GetInt4(),
              rounded_scores.rows[i][0].GetInt4());
    const double raw_v = raw_scores.rows[i][1].GetFloat8();
    const double rounded_v = std::stod(rounded_scores.rows[i][1].ToPgText());
    EXPECT_NEAR(rounded_v, std::round(raw_v * 10000.0) / 10000.0, 1e-4);
  }

  // 2c. Unfiltered Top-K (`require_match = false`) when only 2 rows match
  //     `LIMIT 6` (including a row whose `body IS NULL`): must zero-pad with
  //     non-NULL `0.0` matching `SeqScan + TopN`!
  ExecOk(*sess, "INSERT INTO articles VALUES (9999, 777, 'NullDoc', NULL)");
  QueryResult unfilt =
      ExecOk(*sess,
             "SELECT id, bm25_score(body, 'running') AS s "
             "FROM articles ORDER BY bm25_score(body, 'running') DESC LIMIT 6");
  ASSERT_EQ(unfilt.rows.size(), 6u);
  EXPECT_GT(unfilt.rows[0][1].GetFloat8(), 0.0);
  EXPECT_GT(unfilt.rows[1][1].GetFloat8(), 0.0);
  for (size_t i = 2; i < 6; ++i) {
    ASSERT_FALSE(unfilt.rows[i][1].IsNull());
    EXPECT_DOUBLE_EQ(unfilt.rows[i][1].GetFloat8(), 0.0);
  }

  // Exact fallback on a row with `body IS NULL` must also emit `0.0`, NOT NULL.
  QueryResult null_body_score =
      ExecOk(*sess,
             "SELECT id, bm25_score(body, 'running') AS s "
             "FROM articles WHERE tenant_id = 777 "
             "ORDER BY bm25_score(body, 'running') DESC LIMIT 5");
  ASSERT_EQ(null_body_score.rows.size(), 1u);
  EXPECT_EQ(null_body_score.rows[0][0].GetInt4(), 9999);
  ASSERT_FALSE(null_body_score.rows[0][1].IsNull());
  EXPECT_DOUBLE_EQ(null_body_score.rows[0][1].GetFloat8(), 0.0);

  // 2e. English stopword phrase (`"state of art"`) and CJK+ASCII phrase
  //     (`"向量检索 engine"`) match end-to-end via `Bm25IndexScan`.
  ExecOk(*sess,
         "INSERT INTO articles VALUES "
         "(9998, 778, 'Phrase', 'state of art and 向量检索 engine')");
  QueryResult sw_phrase = ExecOk(
      *sess, "SELECT id FROM articles WHERE body @@@ '\"state of art\"'");
  EXPECT_EQ(CollectInt4Col(sw_phrase), (std::vector<int32_t>{9998}));
  QueryResult cjk_phrase = ExecOk(
      *sess, "SELECT id FROM articles WHERE body @@@ '\"向量检索 engine\"'");
  EXPECT_EQ(CollectInt4Col(cjk_phrase), (std::vector<int32_t>{9998}));

  // 2d. NULL query & stopword-only query semantics:
  //     - `WHERE body @@@ NULL` -> 0 rows
  //     - `ORDER BY bm25_score(body, NULL) DESC LIMIT 3` -> 3 rows with NULL
  //     - `WHERE body @@@ 'the and of'` (all stopwords on English) -> 0 rows
  QueryResult null_match =
      ExecOk(*sess, "SELECT id FROM articles WHERE body @@@ NULL");
  EXPECT_TRUE(null_match.rows.empty());

  QueryResult null_topk =
      ExecOk(*sess,
             "SELECT id, bm25_score(body, NULL) AS s "
             "FROM articles ORDER BY bm25_score(body, NULL) DESC LIMIT 3");
  ASSERT_EQ(null_topk.rows.size(), 3u);
  for (const auto& r : null_topk.rows) {
    EXPECT_TRUE(r[1].IsNull());
  }

  QueryResult stopword_only =
      ExecOk(*sess, "SELECT id FROM articles WHERE body @@@ 'the and of'");
  EXPECT_TRUE(stopword_only.rows.empty());
}

// -----------------------------------------------------------------------------
// 3. MVCC REPEATABLE READ Snapshot Isolation & Uncommitted RYOW + SAVEPOINT
// -----------------------------------------------------------------------------
TEST_F(Bm25HybridIntegrationTest, MvccRepeatableReadAndRyowSavepointRollback) {
  auto s1 = db_->CreateSession();
  auto s2 = db_->CreateSession();

  ExecOk(*s1, "CREATE TABLE notes (id INT PRIMARY KEY, body TEXT)");
  std::string batch = "INSERT INTO notes VALUES ";
  for (int i = 1; i <= 150; ++i) {
    if (i > 1) {
      batch += ",";
    }
    const std::string txt = (i == 1) ? "quantum entanglement basics"
                            : (i == 2)
                                ? "quantum computing roadmap"
                                : fmt::format("regular status note {}", i);
    batch += fmt::format("({}, '{}')", i, txt);
  }
  ExecOk(*s1, batch);
  ExecOk(*s1, "CREATE INDEX idx_notes_bm25 ON notes USING bm25 (body)");
  ExecOk(*s1, "ANALYZE notes");

  // Open `REPEATABLE READ` snapshot in `s1` BEFORE `s2` mutates + vacuums.
  ExecOk(*s1, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  QueryResult rr_before =
      ExecOk(*s1,
             "SELECT id FROM notes WHERE body @@@ 'quantum' "
             "ORDER BY bm25_score(body, 'quantum') DESC LIMIT 10");
  auto rr_before_ids = CollectInt4Col(rr_before);
  std::sort(rr_before_ids.begin(), rr_before_ids.end());
  EXPECT_EQ(rr_before_ids, (std::vector<int32_t>{1, 2}));

  // `s2` inserts id=500, updates id=2 (removes 'quantum'), deletes id=1, and
  // triggers `VACUUM` compaction.
  ExecOk(*s2,
         "INSERT INTO notes VALUES (500, 'quantum quantum quantum supremacy')");
  ExecOk(*s2,
         "UPDATE notes SET body = 'classical algorithms only' WHERE id = 2");
  ExecOk(*s2, "DELETE FROM notes WHERE id = 1");
  ASSERT_TRUE(db_->RunVacuum().ok());

  // `s1` (still in `REPEATABLE READ` snapshot) MUST still see ONLY `{1, 2}`!
  QueryResult rr_after =
      ExecOk(*s1,
             "SELECT id FROM notes WHERE body @@@ 'quantum' "
             "ORDER BY bm25_score(body, 'quantum') DESC LIMIT 10");
  auto rr_after_ids = CollectInt4Col(rr_after);
  std::sort(rr_after_ids.begin(), rr_after_ids.end());
  EXPECT_EQ(rr_after_ids, (std::vector<int32_t>{1, 2}));
  ExecOk(*s1, "COMMIT");

  // Fresh query in `s1` now sees ONLY `{500}`!
  QueryResult committed =
      ExecOk(*s1,
             "SELECT id FROM notes WHERE body @@@ 'quantum' "
             "ORDER BY bm25_score(body, 'quantum') DESC LIMIT 10");
  EXPECT_EQ(CollectInt4Col(committed), (std::vector<int32_t>{500}));

  // Uncommitted RYOW (`INSERT`, `UPDATE`, `SET body = NULL`, `DELETE`,
  // `SAVEPOINT`, `ROLLBACK TO SAVEPOINT`, full `ROLLBACK`):
  ExecOk(*s1, "BEGIN");
  ExecOk(
      *s1,
      "INSERT INTO notes VALUES (601, 'quantum draft super high relevance')");
  ExecOk(*s1, "SAVEPOINT sp1");
  ExecOk(*s1, "UPDATE notes SET body = NULL WHERE id = 500");
  ExecOk(*s1, "INSERT INTO notes VALUES (602, 'quantum nested savepoint')");

  QueryResult ryow_sp =
      ExecOk(*s1,
             "SELECT id FROM notes WHERE body @@@ 'quantum' "
             "ORDER BY bm25_score(body, 'quantum') DESC LIMIT 10");
  auto sp_ids = CollectInt4Col(ryow_sp);
  std::sort(sp_ids.begin(), sp_ids.end());
  EXPECT_EQ(sp_ids, (std::vector<int32_t>{601, 602}));

  ExecOk(*s1, "ROLLBACK TO SAVEPOINT sp1");
  QueryResult ryow_after_sp =
      ExecOk(*s1,
             "SELECT id FROM notes WHERE body @@@ 'quantum' "
             "ORDER BY bm25_score(body, 'quantum') DESC LIMIT 10");
  auto after_sp_ids = CollectInt4Col(ryow_after_sp);
  std::sort(after_sp_ids.begin(), after_sp_ids.end());
  EXPECT_EQ(after_sp_ids, (std::vector<int32_t>{500, 601}));

  ExecOk(*s1, "ROLLBACK");
  QueryResult after_rb =
      ExecOk(*s1,
             "SELECT id FROM notes WHERE body @@@ 'quantum' "
             "ORDER BY bm25_score(body, 'quantum') DESC LIMIT 10");
  EXPECT_EQ(CollectInt4Col(after_rb), (std::vector<int32_t>{500}));
}

// -----------------------------------------------------------------------------
// 4. Online DDL under Concurrent DML, Schema Evolution, Guards & Virtual Views
// -----------------------------------------------------------------------------
TEST_F(Bm25HybridIntegrationTest,
       OnlineDdlLifecycleSchemaEvolutionAndVirtualCatalog) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE catalog_docs ("
         "  id INT PRIMARY KEY,"
         "  extra TEXT,"
         "  title TEXT,"
         "  body TEXT"
         ")");

  std::string batch = "INSERT INTO catalog_docs VALUES ";
  for (int i = 1; i <= 200; ++i) {
    if (i > 1) {
      batch += ",";
    }
    batch += fmt::format("({}, 'x{}', 'Initial {}', 'baseline content {}')", i,
                         i, i, i);
  }
  ExecOk(*sess, batch);

  // Explicit transaction block guard (`25001`) for `CREATE INDEX ... USING bm25`
  ExecOk(*sess, "BEGIN");
  Status tx_err = ExecErr(
      *sess, "CREATE INDEX idx_tx_fail ON catalog_docs USING bm25 (body)");
  EXPECT_EQ(tx_err.sql_state(), SqlState::ACTIVE_SQL_TRANSACTION);
  ExecOk(*sess, "ROLLBACK");

  // Online non-blocking `CREATE INDEX ... USING bm25` concurrent with OLTP DML!
  std::atomic<bool> ddl_done{false};
  std::atomic<int> concurrent_inserts{0};
  std::thread writer([&]() {
    auto ws = db_->CreateSession();
    for (int id = 1001; id <= 1060 && !ddl_done.load(std::memory_order_acquire);
         ++id) {
      auto r = ws->Execute(
          fmt::format("INSERT INTO catalog_docs VALUES "
                      "({}, 'live', 'Concurrent {}', 'onlinewave token {}')",
                      id, id, id));
      if (r.ok()) {
        concurrent_inserts.fetch_add(1, std::memory_order_relaxed);
      }
    }
  });

  ExecOk(*sess,
         "CREATE INDEX idx_cd_body ON catalog_docs USING bm25 (body) "
         "WITH (tokenizer = 'standard')");
  ddl_done.store(true, std::memory_order_release);
  writer.join();

  // Insert one deterministic post-DDL row and verify ALL concurrent rows are
  // searchable via the newly built BM25 index.
  ExecOk(*sess,
         "INSERT INTO catalog_docs VALUES "
         "(2000, 'live', 'Final', 'onlinewave final anchor')");
  ExecOk(*sess, "ANALYZE catalog_docs");

  QueryResult wave = ExecOk(
      *sess, "SELECT COUNT(*) FROM catalog_docs WHERE body @@@ 'onlinewave'");
  EXPECT_EQ(wave.rows[0][0].GetInt8(),
            static_cast<int64_t>(concurrent_inserts.load()) + 1);

  // Conflicting tokenizer on identical ordered column list must be rejected.
  Status tok_conflict = ExecErr(
      *sess,
      "CREATE INDEX idx_cd_body_en_conflict ON catalog_docs USING bm25 (body) "
      "WITH (tokenizer = 'english')");
  EXPECT_FALSE(tok_conflict.ok());

  // Out-of-range and float-underflow/overflow `weights` must be rejected with
  // `22023` (`INVALID_PARAMETER_VALUE`) before touching catalog metadata.
  EXPECT_EQ(
      ExecErr(*sess,
              "CREATE INDEX idx_bad_w1 ON catalog_docs USING bm25 (title) "
              "WITH (weights = '1e100')")
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(
      ExecErr(*sess,
              "CREATE INDEX idx_bad_w2 ON catalog_docs USING bm25 (title) "
              "WITH (weights = '1e-46')")
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(
      ExecErr(*sess,
              "CREATE INDEX idx_bad_w3 ON catalog_docs USING bm25 (title) "
              "WITH (weights = '100.1')")
          .sql_state(),
      SqlState::INVALID_PARAMETER_VALUE);

  // `pg_catalog.rocksql_text_indexes`, `pg_get_indexdef`, and GUC roundtrip.
  ExecOk(*sess, "SET bm25.catchup_timeout_ms = 2500");
  QueryResult show_guc = ExecOk(*sess, "SHOW bm25.catchup_timeout_ms");
  EXPECT_EQ(show_guc.rows[0][0].GetText(), "2500");

  QueryResult tel = ExecOk(*sess,
                           "SELECT index_name, tokenizer, state, lag_ts "
                           "FROM pg_catalog.rocksql_text_indexes "
                           "WHERE table_name = 'catalog_docs'");
  ASSERT_EQ(tel.rows.size(), 1u);
  EXPECT_EQ(tel.rows[0][0].GetText(), "idx_cd_body");
  EXPECT_EQ(tel.rows[0][1].GetText(), "standard");
  EXPECT_EQ(tel.rows[0][2].GetText(), "READY");
  EXPECT_EQ(tel.rows[0][3].GetInt8(), 0);

  QueryResult idxdef =
      ExecOk(*sess,
             "SELECT pg_get_indexdef(oid) FROM pg_catalog.pg_class "
             "WHERE relname = 'idx_cd_body'");
  ASSERT_EQ(idxdef.rows.size(), 1u);
  EXPECT_NE(idxdef.rows[0][0].GetText().find("USING bm25"), std::string::npos);

  // Create a second BM25 index on `extra` to verify O(1) `ALTER TABLE DROP
  // COLUMN extra`: `RESTRICT` rejects while `idx_cd_extra` depends on it, and
  // `CASCADE` retires `idx_cd_extra` while shifting `idx_cd_body` cleanly!
  ExecOk(*sess, "CREATE INDEX idx_cd_extra ON catalog_docs USING bm25 (extra)");
  EXPECT_FALSE(
      ExecErr(*sess, "ALTER TABLE catalog_docs DROP COLUMN extra").ok());
  ExecOk(*sess, "ALTER TABLE catalog_docs DROP COLUMN extra CASCADE");

  QueryResult tel_after_drop_col =
      ExecOk(*sess,
             "SELECT index_name FROM pg_catalog.rocksql_text_indexes "
             "WHERE table_name = 'catalog_docs'");
  ASSERT_EQ(tel_after_drop_col.rows.size(), 1u);
  EXPECT_EQ(tel_after_drop_col.rows[0][0].GetText(), "idx_cd_body");

  // Verify surviving shifted `idx_cd_body` STILL serves live inserts & queries!
  ExecOk(*sess,
         "INSERT INTO catalog_docs VALUES (2001, 'PostShift', 'shiftedcol')");
  QueryResult shifted =
      ExecOk(*sess, "SELECT id FROM catalog_docs WHERE body @@@ 'shiftedcol'");
  EXPECT_EQ(CollectInt4Col(shifted), (std::vector<int32_t>{2001}));

  // `ALTER COLUMN body TYPE INT` must be rejected while `idx_cd_body` depends
  // on `body` (non-TEXT type incompatible with BM25).
  Status type_err =
      ExecErr(*sess, "ALTER TABLE catalog_docs ALTER COLUMN body TYPE INT");
  EXPECT_FALSE(type_err.ok());

  // `TRUNCATE TABLE` resets BM25 index cleanly and preserves live searchability.
  ExecOk(*sess, "TRUNCATE TABLE catalog_docs");
  QueryResult after_trunc = ExecOk(
      *sess, "SELECT COUNT(*) FROM catalog_docs WHERE body @@@ 'onlinewave'");
  EXPECT_EQ(after_trunc.rows[0][0].GetInt8(), 0);

  ExecOk(*sess,
         "INSERT INTO catalog_docs VALUES (3000, 'Fresh', 'posttruncatehit')");
  QueryResult post_trunc = ExecOk(
      *sess, "SELECT id FROM catalog_docs WHERE body @@@ 'posttruncatehit'");
  EXPECT_EQ(CollectInt4Col(post_trunc), (std::vector<int32_t>{3000}));

  // `DROP INDEX` and `DROP TABLE` clean up all text index telemetry & memory.
  ExecOk(*sess, "DROP INDEX idx_cd_body");
  QueryResult empty_tel =
      ExecOk(*sess,
             "SELECT COUNT(*) FROM pg_catalog.rocksql_text_indexes "
             "WHERE table_name = 'catalog_docs'");
  EXPECT_EQ(empty_tel.rows[0][0].GetInt8(), 0);
  ExecOk(*sess, "DROP TABLE catalog_docs");
}

// -----------------------------------------------------------------------------
// 5. Cold-Reload Single-Flight, Anti-Thrash Budget Guard & Concurrent DROP
// -----------------------------------------------------------------------------
TEST_F(Bm25HybridIntegrationTest,
       ColdReloadSingleFlightAntiThrashAndConcurrentDrop) {
  // Open with a generous initial budget while building two sizable indexes,
  // then test tight budget eviction, 8-thread concurrent cold reload,
  // anti-thrash protection, and concurrent DROP INDEX.
  auto sess = db_->CreateSession();

  ExecOk(*sess, "CREATE TABLE cold_a (id INT PRIMARY KEY, body TEXT)");
  ExecOk(*sess, "CREATE TABLE cold_b (id INT PRIMARY KEY, body TEXT)");

  std::string ins_a = "INSERT INTO cold_a VALUES ";
  std::string ins_b = "INSERT INTO cold_b VALUES ";
  for (int i = 1; i <= 300; ++i) {
    if (i > 1) {
      ins_a += ",";
      ins_b += ",";
    }
    ins_a += fmt::format(
        "({}, 'alpha{} corpus document{} topic{} shard{} searchable{}')", i, i,
        i, i % 37, i % 19, (i == 77) ? " needlealpha" : "");
    ins_b += fmt::format(
        "({}, 'beta{} largepayload{} detail{} group{} searchable{}')", i, i, i,
        i % 41, i % 23, (i == 88) ? " needlebeta" : "");
  }
  ExecOk(*sess, ins_a);
  ExecOk(*sess, ins_b);

  ExecOk(*sess, "CREATE INDEX idx_cold_a ON cold_a USING bm25 (body)");
  ExecOk(*sess, "CREATE INDEX idx_cold_b ON cold_b USING bm25 (body)");
  ExecOk(*sess, "ANALYZE cold_a");
  ExecOk(*sess, "ANALYZE cold_b");

  // Query live memory bytes of both indexes before setting a tight budget.
  QueryResult sizes = ExecOk(
      *sess,
      "SELECT index_name, segment_bytes FROM pg_catalog.rocksql_text_indexes "
      "ORDER BY index_name");
  ASSERT_EQ(sizes.rows.size(), 2u);
  const int64_t bytes_a = sizes.rows[0][1].GetInt8();
  const int64_t bytes_b = sizes.rows[1][1].GetInt8();
  ASSERT_GT(bytes_a, 0);
  ASSERT_GT(bytes_b, 0);

  // Reopen DB with `text_index_memory_budget_bytes` tight enough to fit ONE
  // index cleanly (`~1.25 * max(bytes_a, bytes_b)`) so `idx_cold_a` gets
  // evicted when `idx_cold_b` loads on reopen, OR manually exercise eviction!
  const uint64_t one_index_budget =
      static_cast<uint64_t>(std::max(bytes_a, bytes_b)) +
      (static_cast<uint64_t>(std::min(bytes_a, bytes_b)) / 2u);
  DbConfig tight_cfg;
  tight_cfg.text_index_memory_budget_bytes = one_index_budget;
  sess.reset();
  OpenDb(tight_cfg);

  // Post-eviction DML on whichever index is EVICTED (or force-touch both so
  // one is EVICTED), then fire 8 concurrent reader threads to verify
  // single-flight cold reload (`reload_count == 1`) + tail replay!
  auto s_main = db_->CreateSession();
  QueryResult post_open =
      ExecOk(*s_main,
             "SELECT index_name, state FROM pg_catalog.rocksql_text_indexes "
             "ORDER BY index_name");
  ASSERT_EQ(post_open.rows.size(), 2u);

  // Determine which index is EVICTED (if neither was evicted due to compact
  // in-memory size after reopen, reopen with a smaller budget strictly <
  // `bytes_a + bytes_b` and > `max`).
  std::string evicted_table;
  std::string evicted_idx;
  std::string needle;
  int32_t expected_base_id = 0;
  for (const auto& r : post_open.rows) {
    if (r[1].GetText() == "EVICTED") {
      evicted_idx = r[0].GetText();
      if (evicted_idx == "idx_cold_a") {
        evicted_table = "cold_a";
        needle = "needlealpha";
        expected_base_id = 77;
      } else {
        evicted_table = "cold_b";
        needle = "needlebeta";
        expected_base_id = 88;
      }
      break;
    }
  }
  ASSERT_FALSE(evicted_idx.empty())
      << "Expected one index to be EVICTED under one_index_budget="
      << one_index_budget << " (a=" << bytes_a << ", b=" << bytes_b << ")";

  // Insert a post-eviction row BEFORE concurrent cold reload!
  ExecOk(*s_main, fmt::format("INSERT INTO {} VALUES (9001, '{} posteviction')",
                              evicted_table, needle));

  // Fire 8 concurrent threads querying the EVICTED index simultaneously.
  constexpr int kThreads = 8;
  std::atomic<int> ready_barrier{0};
  std::atomic<bool> go{false};
  std::vector<std::vector<int32_t>> thread_hits(kThreads);
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      auto ts = db_->CreateSession();
      ready_barrier.fetch_add(1, std::memory_order_acq_rel);
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      auto res = ts->Execute(
          fmt::format("SELECT id FROM {} WHERE body @@@ '{}' "
                      "ORDER BY bm25_score(body, '{}') DESC LIMIT 5",
                      evicted_table, needle, needle));
      ASSERT_TRUE(res.ok()) << res.status().message();
      auto ids = CollectInt4Col(res.value().back());
      std::sort(ids.begin(), ids.end());
      thread_hits[t] = std::move(ids);
    });
  }
  while (ready_barrier.load(std::memory_order_acquire) < kThreads) {
    std::this_thread::yield();
  }
  go.store(true, std::memory_order_release);
  for (auto& w : workers) {
    w.join();
  }

  const std::vector<int32_t> expected_hits = {expected_base_id, 9001};
  for (int t = 0; t < kThreads; ++t) {
    EXPECT_EQ(thread_hits[t], expected_hits) << "Thread " << t;
  }

  // Single-flight guarantee: `reload_count == 1` and state == `READY`!
  QueryResult after_reload = ExecOk(
      *s_main,
      fmt::format("SELECT state, reload_count FROM "
                  "pg_catalog.rocksql_text_indexes WHERE index_name = '{}'",
                  evicted_idx));
  ASSERT_EQ(after_reload.rows.size(), 1u);
  EXPECT_EQ(after_reload.rows[0][0].GetText(), "READY");
  EXPECT_EQ(after_reload.rows[0][1].GetInt8(), 1);

  // Anti-thrash test: reopen with budget tiny enough (`1024` bytes) that
  // NEITHER index fits -> both stay `EVICTED`, and queries transparently fall
  // back to exact scan (`fallback=exact`) with exact results!
  DbConfig tiny_cfg;
  tiny_cfg.text_index_memory_budget_bytes = 1024;
  s_main.reset();
  OpenDb(tiny_cfg);
  auto s_tiny = db_->CreateSession();

  const std::string ex_fb = ExplainText(
      *s_tiny, fmt::format("EXPLAIN (ANALYZE) SELECT id FROM {} "
                           "WHERE body @@@ '{}' "
                           "ORDER BY bm25_score(body, '{}') DESC LIMIT 5",
                           evicted_table, needle, needle));
  EXPECT_NE(ex_fb.find("fallback=exact"), std::string::npos) << ex_fb;

  QueryResult fb_res = ExecOk(
      *s_tiny, fmt::format("SELECT id FROM {} WHERE body @@@ '{}' "
                           "ORDER BY bm25_score(body, '{}') DESC LIMIT 5",
                           evicted_table, needle, needle));
  auto fb_ids = CollectInt4Col(fb_res);
  std::sort(fb_ids.begin(), fb_ids.end());
  EXPECT_EQ(fb_ids, expected_hits);

  // Reopen with one-index budget and race `DROP INDEX` concurrently with cold
  // reload readers -> must leave 0 leaked `TEXT_INDEX` bytes once both indexes
  // are dropped.
  s_tiny.reset();
  OpenDb(tight_cfg);
  auto s_drop = db_->CreateSession();
  std::thread reader_race([&]() {
    auto rs = db_->CreateSession();
    (void)rs->Execute(
        "SELECT id FROM cold_a WHERE body @@@ 'needlealpha' "
        "ORDER BY bm25_score(body, 'needlealpha') DESC LIMIT 5");
  });
  ExecOk(*s_drop, "DROP INDEX IF EXISTS idx_cold_a");
  reader_race.join();
  ExecOk(*s_drop, "DROP INDEX IF EXISTS idx_cold_b");

  EXPECT_EQ(db_->memory_pool()->TextIndexBytes(), 0u);
}

// -----------------------------------------------------------------------------
// 6. Hybrid Vector (`SQ8` HNSW) + Full-Text (`BM25F`) Reciprocal Rank Fusion
// -----------------------------------------------------------------------------
TEST_F(Bm25HybridIntegrationTest, HybridVectorSq8AndBm25FRrfEndToEnd) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE rag_docs ("
         "  id INT PRIMARY KEY,"
         "  title TEXT NOT NULL,"
         "  body TEXT NOT NULL,"
         "  embedding VECTOR(8) NOT NULL"
         ")");

  std::mt19937 rng(20261213);
  std::string batch = "INSERT INTO rag_docs VALUES ";
  for (int i = 1; i <= 250; ++i) {
    if (i > 1) {
      batch += ",";
    }
    batch += fmt::format(
        "({}, 'Background Note {}', 'ordinary archive log item {}', '{}')", i,
        i, i, MakeUnitVecLiteral(rng, 8));
  }
  ExecOk(*sess, batch);

  // Anchor 1001: matches BOTH semantic vector (`[0.98, 0.20, ...]`) AND BM25F
  //              title+body keywords (`hybrid vector bm25 retrieval`).
  // Anchor 1002: exact semantic vector match (`[1,0,0,0,0,0,0,0]`) ONLY.
  // Anchor 1003: strongest BM25F keyword match ONLY (orthogonal vector).
  ExecOk(*sess,
         "INSERT INTO rag_docs VALUES "
         "(1001, 'Hybrid Vector BM25 Retrieval', "
         " 'Reciprocal rank fusion combines vector search and BM25 ranking.', "
         " '[0.98,0.19,0.00,0.00,0.00,0.00,0.00,0.00]'),"
         "(1002, 'Semantic Embedding Only', "
         " 'Dense neural representations in latent space.', "
         " '[1.00,0.00,0.00,0.00,0.00,0.00,0.00,0.00]'),"
         "(1003, 'Hybrid Vector BM25 BM25 BM25 Keyword Heavy', "
         " 'Hybrid vector bm25 retrieval keyword dense document.', "
         " '[0.00,0.00,0.00,0.00,0.00,0.00,0.00,1.00]')");

  ExecOk(*sess,
         "CREATE INDEX idx_rag_vec_sq8 ON rag_docs USING hnsw "
         "(embedding vector_cosine_ops) "
         "WITH (m = 12, ef_construction = 48, quantization = 'sq8')");
  ExecOk(*sess,
         "CREATE INDEX idx_rag_txt_bm25f ON rag_docs USING bm25 (title, body) "
         "WITH (tokenizer = 'standard', weights = '2.0,1.0')");
  ExecOk(*sess, "ANALYZE rag_docs");

  const std::string hybrid_sql =
      "WITH vec_hits AS ("
      "  SELECT id, ROW_NUMBER() OVER () AS rk "
      "  FROM ("
      "    SELECT id FROM rag_docs "
      "    ORDER BY embedding <=> '[1,0,0,0,0,0,0,0]' "
      "    LIMIT 20"
      "  ) v"
      "), "
      "txt_hits AS ("
      "  SELECT id, ROW_NUMBER() OVER () AS rk "
      "  FROM ("
      "    SELECT id FROM rag_docs "
      "    WHERE bm25_match(title, body, 'hybrid vector bm25 retrieval') "
      "    ORDER BY bm25_score(title, body, 'hybrid vector bm25 retrieval') "
      "    DESC LIMIT 20"
      "  ) t"
      ") "
      "SELECT d.id, d.title, "
      "       rrf_score(v.rk, t.rk, 60) AS rrf, "
      "       rrf_score_weighted(v.rk, 0.6, t.rk, 0.4, 60) AS wrrf "
      "FROM rag_docs d "
      "LEFT JOIN vec_hits v ON d.id = v.id "
      "LEFT JOIN txt_hits t ON d.id = t.id "
      "WHERE v.rk IS NOT NULL OR t.rk IS NOT NULL "
      "ORDER BY rrf DESC "
      "LIMIT 5";

  // 6a. `EXPLAIN` MUST contain BOTH `VectorIndexScan` AND `Bm25IndexScan`!
  const std::string ex = ExplainText(*sess, "EXPLAIN " + hybrid_sql);
  EXPECT_NE(ex.find("VectorIndexScan on rag_docs using idx_rag_vec_sq8"),
            std::string::npos)
      << ex;
  EXPECT_NE(ex.find("Bm25IndexScan on rag_docs using idx_rag_txt_bm25f"),
            std::string::npos)
      << ex;

  // 6b. Execution: id=1001 appears in BOTH top-2 lists so RRF fuses it to #1!
  QueryResult res = ExecOk(*sess, hybrid_sql);
  ASSERT_GE(res.rows.size(), 3u);
  EXPECT_EQ(res.rows[0][0].GetInt4(), 1001);
  EXPECT_GT(res.rows[0][2].GetFloat8(), res.rows[1][2].GetFloat8());
  EXPECT_GT(res.rows[0][3].GetFloat8(), res.rows[1][3].GetFloat8());
}

TEST_F(Bm25HybridIntegrationTest,
       JiebaChineseTokenizerPrecisionRecallPhraseParityAndRecovery) {
  auto sess = db_->CreateSession();

  ExecOk(*sess,
         "CREATE TABLE zh_news ("
         "  id INT PRIMARY KEY, "
         "  title TEXT NOT NULL, "
         "  body TEXT NOT NULL"
         ")");

  // Seed enough background docs so CBO prefers `Bm25IndexScan`.
  ExecOk(*sess, "BEGIN");
  for (int i = 1; i <= 150; ++i) {
    ExecOk(*sess,
           fmt::format("INSERT INTO zh_news VALUES ({}, '日常科技简报第{}期', "
                       "'常规系统运维巡检记录与服务器监控状态摘要{}')",
                       i, i, i));
  }
  ExecOk(*sess,
         "INSERT INTO zh_news VALUES "
         "(1001, '南京市长江大桥', "
         "'南京市长江大桥是中国自主设计的双层铁路公路两用桥'),"
         "(1002, '市长专题会议', "
         "'市长主持召开城市交通与民生保障工作会议'),"
         "(1003, '中华人民共和国成立纪念', "
         "'中华人民共和国成立七十余年来的科技发展成就'),"
         "(1004, '中国科学院计算所报告', "
         "'李小福担任创新办主任并发表分布式数据库研究论文')");
  ExecOk(*sess, "COMMIT");
  ExecOk(*sess, "ANALYZE zh_news");

  // Create online BM25F index using the native Jieba Chinese tokenizer.
  ExecOk(*sess,
         "CREATE INDEX idx_zh_news_jieba ON zh_news USING bm25 (title, body) "
         "WITH (tokenizer = 'jieba', weights = '2.0,1.0')");

  // Verify `pg_catalog.rocksql_text_indexes` and `pg_get_indexdef()`.
  QueryResult tele = ExecOk(*sess,
                            "SELECT access_method, tokenizer, state FROM "
                            "pg_catalog.rocksql_text_indexes "
                            "WHERE index_name = 'idx_zh_news_jieba'");
  ASSERT_EQ(tele.rows.size(), 1u);
  EXPECT_EQ(tele.rows[0][0].GetText(), "bm25");
  EXPECT_EQ(tele.rows[0][1].GetText(), "jieba");
  EXPECT_EQ(tele.rows[0][2].GetText(), "READY");

  QueryResult def_res =
      ExecOk(*sess,
             "SELECT pg_get_indexdef(oid) FROM pg_catalog.pg_class "
             "WHERE relname = 'idx_zh_news_jieba'");
  ASSERT_EQ(def_res.rows.size(), 1u);
  EXPECT_NE(def_res.rows[0][0].GetText().find("tokenizer='jieba'"),
            std::string::npos);

  // 1. Disambiguation precision: searching "市长" MUST return ONLY id=1002
  //    (zero cross-boundary false positive on id=1001 "南京市长江大桥")!
  const std::string mayor_sql =
      "SELECT id FROM zh_news "
      "WHERE bm25_match(title, body, '市长') "
      "ORDER BY bm25_score(title, body, '市长') DESC LIMIT 5";
  EXPECT_NE(ExplainText(*sess, "EXPLAIN " + mayor_sql).find("Bm25IndexScan"),
            std::string::npos);
  QueryResult mayor_hits = ExecOk(*sess, mayor_sql);
  ASSERT_EQ(mayor_hits.rows.size(), 1u);
  EXPECT_EQ(mayor_hits.rows[0][0].GetInt4(), 1002);

  // Verify `SeqScan` fallback (`__bm25_match_tok` and `__bm25_score_tok`
  // rewrites in filter, sort/TopN, and `SELECT` projection) gives 100%
  // plan-invariant precision (zero `'市长'` false positive on id=1001!).
  QueryResult seq_mayor =
      ExecOk(*sess,
             "SELECT id FROM zh_news "
             "WHERE bm25_match(title, body, '市长') OR id = -1 ORDER BY id");
  ASSERT_EQ(seq_mayor.rows.size(), 1u);
  EXPECT_EQ(seq_mayor.rows[0][0].GetInt4(), 1002);

  QueryResult score_filter =
      ExecOk(*sess,
             "SELECT id FROM zh_news WHERE bm25_score(title, body, '市长') > 0 "
             "ORDER BY id");
  ASSERT_EQ(score_filter.rows.size(), 1u);
  EXPECT_EQ(score_filter.rows[0][0].GetInt4(), 1002);

  QueryResult proj_check =
      ExecOk(*sess,
             "SELECT id, bm25_match(title, body, '市长'), "
             "bm25_score(title, body, '市长') FROM zh_news WHERE id = 1001");
  ASSERT_EQ(proj_check.rows.size(), 1u);
  EXPECT_FALSE(proj_check.rows[0][1].GetBool());
  EXPECT_DOUBLE_EQ(proj_check.rows[0][2].GetFloat8(), 0.0);

  ExecOk(*sess, "SET enable_indexscan = off");
  QueryResult noidx_score =
      ExecOk(*sess,
             "SELECT id, bm25_score(title, body, '市长') AS s FROM zh_news "
             "ORDER BY s DESC, id ASC LIMIT 3");
  ExecOk(*sess, "SET enable_indexscan = on");
  ASSERT_EQ(noidx_score.rows.size(), 3u);
  EXPECT_EQ(noidx_score.rows[0][0].GetInt4(), 1002);
  EXPECT_GT(noidx_score.rows[0][1].GetFloat8(), 0.0);
  EXPECT_DOUBLE_EQ(noidx_score.rows[1][1].GetFloat8(), 0.0);

  // 2. Search-mode sub-word recall ("长江", "大桥", "中华", "共和国") and
  //    exact multi-word phrase queries (`"南京市 长江大桥"`, `"中华人民共和国 成立"`).
  QueryResult sub_bridge =
      ExecOk(*sess,
             "SELECT id FROM zh_news WHERE bm25_match(title, body, '长江') "
             "ORDER BY bm25_score(title, body, '长江') DESC LIMIT 5");
  ASSERT_EQ(sub_bridge.rows.size(), 1u);
  EXPECT_EQ(sub_bridge.rows[0][0].GetInt4(), 1001);

  QueryResult phrase_bridge = ExecOk(
      *sess,
      "SELECT id FROM zh_news WHERE bm25_match(title, body, '\"南京市 "
      "长江大桥\"') "
      "ORDER BY bm25_score(title, body, '\"南京市 长江大桥\"') DESC LIMIT 5");
  ASSERT_EQ(phrase_bridge.rows.size(), 1u);
  EXPECT_EQ(phrase_bridge.rows[0][0].GetInt4(), 1001);

  QueryResult phrase_prc =
      ExecOk(*sess,
             "SELECT id FROM zh_news WHERE bm25_match(title, body, "
             "'\"中华人民共和国 成立\"') "
             "ORDER BY bm25_score(title, body, '\"中华人民共和国 成立\"') DESC "
             "LIMIT 5");
  ASSERT_EQ(phrase_prc.rows.size(), 1u);
  EXPECT_EQ(phrase_prc.rows[0][0].GetInt4(), 1003);

  // 3. HMM OOV name/institution recognition (`李小福`, `计算所`).
  QueryResult oov_hits = ExecOk(
      *sess,
      "SELECT id FROM zh_news WHERE bm25_match(title, body, '李小福 计算所') "
      "ORDER BY bm25_score(title, body, '李小福 计算所') DESC LIMIT 5");
  ASSERT_EQ(oov_hits.rows.size(), 1u);
  EXPECT_EQ(oov_hits.rows[0][0].GetInt4(), 1004);

  // 4. `bm25_snippet` with explicit 6th `'jieba'` tokenizer arg highlights
  //    word boundaries cleanly and rejects unknown tokenizer names.
  QueryResult snip = ExecOk(
      *sess,
      "SELECT bm25_snippet(body, '长江大桥', 80, '<b>', '</b>', 'jieba') "
      "FROM zh_news WHERE id = 1001");
  ASSERT_EQ(snip.rows.size(), 1u);
  EXPECT_NE(snip.rows[0][0].GetText().find("<b>长江大桥</b>"),
            std::string::npos);
  EXPECT_FALSE(
      sess->Execute(
              "SELECT bm25_snippet('abc', 'abc', 80, '<b>', '</b>', 'bogus')")
          .ok());

  // 5. RYOW uncommitted writes + ROLLBACK isolation.
  ExecOk(*sess, "BEGIN");
  ExecOk(*sess,
         "INSERT INTO zh_news VALUES "
         "(2001, '量子计算突破', '未提交的量子计算实验成果')");
  QueryResult ryow_hits = ExecOk(
      *sess,
      "SELECT id FROM zh_news WHERE bm25_match(title, body, '+量子 +计算') "
      "ORDER BY bm25_score(title, body, '+量子 +计算') DESC LIMIT 5");
  ASSERT_EQ(ryow_hits.rows.size(), 1u);
  EXPECT_EQ(ryow_hits.rows[0][0].GetInt4(), 2001);
  ExecOk(*sess, "ROLLBACK");

  QueryResult post_rb = ExecOk(
      *sess,
      "SELECT id FROM zh_news WHERE bm25_match(title, body, '+量子 +计算')");
  EXPECT_TRUE(post_rb.rows.empty());

  // 6. Close & reopen persistence recovery preserves `tokenizer = 'jieba'`.
  sess.reset();
  OpenDb(DbConfig{});
  auto sess2 = db_->CreateSession();
  QueryResult after_reopen = ExecOk(*sess2, mayor_sql);
  ASSERT_EQ(after_reopen.rows.size(), 1u);
  EXPECT_EQ(after_reopen.rows[0][0].GetInt4(), 1002);

  // Alias `'zh'` works identically on DDL.
  ExecOk(*sess2, "CREATE TABLE zh_alias (id INT PRIMARY KEY, body TEXT)");
  ExecOk(*sess2,
         "CREATE INDEX idx_zh_alias ON zh_alias USING bm25 (body) "
         "WITH (tokenizer = 'zh')");
  QueryResult alias_tele =
      ExecOk(*sess2,
             "SELECT tokenizer FROM pg_catalog.rocksql_text_indexes "
             "WHERE index_name = 'idx_zh_alias'");
  ASSERT_EQ(alias_tele.rows.size(), 1u);
  EXPECT_EQ(alias_tele.rows[0][0].GetText(), "jieba");
}

}  // namespace
}  // namespace rocksql
