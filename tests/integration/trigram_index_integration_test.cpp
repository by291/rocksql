// =============================================================================
// tests/integration/trigram_index_integration_test.cpp
// =============================================================================
//
// End-to-end integration tests for Native Trigram (`USING trigram`) Inverted
// Indexes reusing `src/text_index/`:
//   1. `LIKE` / `ILIKE` exact parity (`TrigramIndexScan` vs `SeqScan`) across
//      substrings, prefixes, suffixes, 2-char anchored patterns, multi-segment
//      patterns, escapes, `AND`/`OR`, `$1` parameters, CJK 2-char bigrams
//      (`LIKE '%北京%'`), `gram_size = 2`, and B-Tree coexistence.
//   2. POSIX ERE regex (`~`, `~*`) exact parity including alternation, anchors,
//      Unicode case folding (`ſ`/`K`/`É`), and `2201B` invalid-regex parity on
//      both empty/all-NULL and non-empty tables (including RE2 backreference
//      `\1`).
//   3. `similarity()` / `show_trgm()` filter, zero-col `COUNT(*)`, Top-K WAND,
//      `cjk_bigram` score invariance, and `DESC NULLS FIRST` vs `DESC NULLS
//      LAST` / `NOT NULL` / `WHERE` gating parity.
//   4. MVCC `REPEATABLE READ` snapshot isolation, uncommitted RYOW (`INSERT`,
//      `UPDATE`, `DELETE`, `SAVEPOINT`, `ROLLBACK`), cold reload, and reopen
//      recovery.
//   5. DDL validation, online `CREATE INDEX`, `TRUNCATE`, `ALTER TABLE` (`DROP
//      COLUMN` / `ALTER COLUMN TYPE`), `DROP INDEX`, `pg_am`, `pg_get_indexdef`,
//      `pg_catalog.rocksql_text_indexes`, and `trigram.catchup_timeout_ms`.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "text_index/text_index_manager.hpp"

namespace rocksql {
namespace {

class TrigramIndexIntegrationTest : public ::testing::Test {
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
                ("rocksql_trigram_integ_" + std::string(info->name()) + "_" +
                 std::to_string(nonce));
    }
    cfg.data_dir = db_dir_.string();
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    db_ = std::move(db_res).value();
  }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  err: "
                          << (res.ok() ? "" : res.status().message());
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  std::string ExplainText(Session& sess, std::string_view sql) {
    QueryResult qr = ExecOk(sess, fmt::format("EXPLAIN {}", sql));
    std::string out;
    for (const auto& row : qr.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  }

  // Runs `sql` with `enable_indexscan = on` and `off`, asserting identical
  // sorted row sets (or identical ordered rows when `preserve_order == true`).
  void AssertExactParity(Session& sess, std::string_view sql,
                         bool expect_trigram_plan,
                         bool preserve_order = false) {
    ExecOk(sess, "SET enable_indexscan = on");
    const std::string plan = ExplainText(sess, sql);
    if (expect_trigram_plan) {
      EXPECT_NE(plan.find("TrigramIndexScan"), std::string::npos)
          << "Expected TrigramIndexScan for:\n  " << sql << "\nPlan:\n"
          << plan;
    }

    QueryResult idx_res = ExecOk(sess, sql);

    ExecOk(sess, "SET enable_indexscan = off");
    QueryResult seq_res = ExecOk(sess, sql);
    ExecOk(sess, "SET enable_indexscan = on");

    auto canonicalize = [&](const QueryResult& qr) {
      std::vector<std::string> lines;
      lines.reserve(qr.rows.size());
      for (const auto& row : qr.rows) {
        std::string line;
        for (size_t c = 0; c < row.size(); ++c) {
          if (c > 0) {
            line.push_back('|');
          }
          if (row[c].IsNull()) {
            line += "<NULL>";
          } else if (row[c].Type().id == TypeId::FLOAT8) {
            line += fmt::format("{:.9f}", row[c].GetFloat8());
          } else {
            line += row[c].ToPgText();
          }
        }
        lines.push_back(std::move(line));
      }
      if (!preserve_order) {
        std::sort(lines.begin(), lines.end());
      }
      return lines;
    };

    EXPECT_EQ(canonicalize(idx_res), canonicalize(seq_res))
        << "Parity mismatch for SQL:\n  " << sql << "\nPlan:\n"
        << plan;
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(TrigramIndexIntegrationTest, LikeIlikeCjkBigramAndGramSize2ExactParity) {
  Session sess(db_.get());
  ExecOk(sess, "CREATE TABLE logs (id INT PRIMARY KEY, msg TEXT, tag TEXT)");

  // Seed 260 rows so TrigramIndexScan beats SeqScan on CBO cost across every
  // selective pattern, mixing ASCII logs, punctuation, CJK, short strings,
  // NULLs, and empty strings.
  ExecOk(sess, "BEGIN");
  for (int i = 1; i <= 240; ++i) {
    ExecOk(sess,
           fmt::format("INSERT INTO logs VALUES ({}, 'service_worker_heartbeat "
                       "node_{} status=ok', 'hb')",
                       i, i));
  }
  ExecOk(sess,
         "INSERT INTO logs VALUES (241, 'RockSQL HTAP Engine Ready', 'e')");
  ExecOk(sess,
         "INSERT INTO logs VALUES (242, 'Fatal Error: timeout on rpc', 'e')");
  ExecOk(sess, "INSERT INTO logs VALUES (243, '/api/v2/orders_100%_ok', 'p')");
  ExecOk(sess, "INSERT INTO logs VALUES (244, 'config/settings.json', 'f')");
  ExecOk(sess, "INSERT INTO logs VALUES (245, 'kernel/main.c', 'f')");
  ExecOk(sess, "INSERT INTO logs VALUES (246, 'AB_prefix_hit', 's')");
  ExecOk(sess, "INSERT INTO logs VALUES (247, 'ab_lower_hit', 's')");
  ExecOk(sess, "INSERT INTO logs VALUES (248, '欢迎来到北京市海淀区', 'cn')");
  ExecOk(sess, "INSERT INTO logs VALUES (249, '北京', 'cn')");
  ExecOk(sess, "INSERT INTO logs VALUES (250, '上海市浦东新区', 'cn')");
  ExecOk(sess, "INSERT INTO logs VALUES (251, 'x_ab_y', 'bi')");
  ExecOk(sess, "INSERT INTO logs VALUES (252, 'a', 'one')");
  ExecOk(sess, "INSERT INTO logs VALUES (253, '', 'empty')");
  ExecOk(sess, "INSERT INTO logs VALUES (254, NULL, 'null')");
  ExecOk(sess, "INSERT INTO logs VALUES (255, 'back\\slash_test', 'esc')");
  ExecOk(sess, "COMMIT");
  ExecOk(sess, "ANALYZE logs");

  ExecOk(sess, "CREATE INDEX idx_logs_trgm ON logs USING trigram (msg)");

  // Core LIKE / ILIKE patterns accelerated by default (gram_size=3, cjk_bigram=true).
  AssertExactParity(sess, "SELECT id, msg FROM logs WHERE msg LIKE '%RockSQL%'",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(sess, "SELECT id, msg FROM logs WHERE msg ILIKE '%error%'",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(sess, "SELECT id, msg FROM logs WHERE msg LIKE '%.json'",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(sess, "SELECT id, msg FROM logs WHERE msg LIKE '%.c'",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(sess, "SELECT id, msg FROM logs WHERE msg ILIKE 'ab%'",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(sess,
                    "SELECT id, msg FROM logs WHERE msg LIKE '%Error%rpc'",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(sess,
                    "SELECT id, msg FROM logs WHERE msg LIKE '%100\\%\\_ok'",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(sess, "SELECT id, msg FROM logs WHERE msg LIKE '%北京%'",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(sess,
                    "SELECT id, msg FROM logs WHERE msg LIKE '%RockSQL%' OR "
                    "msg LIKE '%北京%'",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(sess,
                    "SELECT id, msg FROM logs WHERE msg ILIKE '%error%' AND "
                    "msg ILIKE '%timeout%'",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(sess, "SELECT id, msg FROM logs WHERE msg LIKE 'a'",
                    /*expect_trigram_plan=*/true);

  // Non-indexable / broad / negated / NULL patterns stay exact via SeqScan or
  // runtime fallback.
  AssertExactParity(sess, "SELECT id FROM logs WHERE msg LIKE '%'",
                    /*expect_trigram_plan=*/false);
  AssertExactParity(sess, "SELECT id FROM logs WHERE msg LIKE '%a%'",
                    /*expect_trigram_plan=*/false);
  AssertExactParity(sess, "SELECT id FROM logs WHERE msg NOT LIKE '%worker%'",
                    /*expect_trigram_plan=*/false);
  AssertExactParity(sess, "SELECT id FROM logs WHERE msg LIKE NULL",
                    /*expect_trigram_plan=*/false);

  // Parameterized Extended Query (`$1`) with selective, CJK, broad runtime
  // fallback, and `NULL` parameters (verifying custom/generic plan caching).
  ASSERT_TRUE(sess.Parse("q_like",
                         "SELECT id FROM logs WHERE msg ILIKE $1 ORDER BY id",
                         {})
                  .ok());
  auto run_param = [&](std::optional<std::string> p) -> PortalExecuteResult {
    EXPECT_TRUE(sess.BindText("p_like", "q_like", {std::move(p)}).ok());
    auto res = sess.ExecutePortal("p_like", 0);
    EXPECT_TRUE(res.ok()) << res.status().message();
    EXPECT_TRUE(sess.ClosePortal("p_like").ok());
    return std::move(res).value();
  };
  PortalExecuteResult p1 = run_param("%rocksql%");
  ASSERT_EQ(p1.rows.size(), 1u);
  EXPECT_EQ(p1.rows[0][0].GetInt4(), 241);
  PortalExecuteResult p2 = run_param("%北京%");
  ASSERT_EQ(p2.rows.size(), 2u);
  PortalExecuteResult p3 = run_param("%a%");
  EXPECT_GT(p3.rows.size(), 5u);
  PortalExecuteResult p4 = run_param(std::nullopt);
  EXPECT_TRUE(p4.rows.empty());
  ASSERT_TRUE(sess.CloseStatement("q_like").ok());

  // `gram_size = 2` index accelerates 2-char ASCII unanchored `LIKE '%ab%'`.
  ExecOk(sess,
         "CREATE INDEX idx_logs_trgm2 ON logs USING trigram (msg) "
         "WITH (gram_size = 2)");
  AssertExactParity(sess, "SELECT id, msg FROM logs WHERE msg ILIKE '%ab%'",
                    /*expect_trigram_plan=*/true);

  // Coexistence with B-Tree on the same column: leading-prefix `LIKE 'Rock%'`
  // remains valid and exact while infix `LIKE '%Rock%'` uses TrigramIndexScan.
  ExecOk(sess, "CREATE INDEX idx_logs_btree ON logs USING btree (msg)");
  AssertExactParity(sess, "SELECT id, msg FROM logs WHERE msg LIKE 'Rock%'",
                    /*expect_trigram_plan=*/false);
  AssertExactParity(sess, "SELECT id, msg FROM logs WHERE msg LIKE '%Rock%'",
                    /*expect_trigram_plan=*/true);
}

TEST_F(TrigramIndexIntegrationTest, RegexMatchingUnicodeFoldingAnd2201BParity) {
  Session sess(db_.get());
  ExecOk(sess, "CREATE TABLE docs (id INT PRIMARY KEY, body TEXT)");
  ExecOk(sess, "CREATE INDEX idx_docs_trgm ON docs USING trigram (body)");

  // Empty table: invalid POSIX regex must return 0 rows with NO `2201B` error
  // (exact PostgreSQL & RockSQL `SeqScan` parity).
  QueryResult empty_bad =
      ExecOk(sess, "SELECT id FROM docs WHERE body ~ '[unclosed'");
  EXPECT_TRUE(empty_bad.rows.empty());
  QueryResult empty_backref =
      ExecOk(sess, "SELECT id FROM docs WHERE body ~ 'zzzzz\\1'");
  EXPECT_TRUE(empty_backref.rows.empty());

  // All-NULL table: still 0 rows with NO `2201B` error.
  ExecOk(sess, "INSERT INTO docs VALUES (1, NULL)");
  QueryResult null_backref =
      ExecOk(sess, "SELECT id FROM docs WHERE body ~ 'zzzzz\\1'");
  EXPECT_TRUE(null_backref.rows.empty());

  // Populate 220 rows with English, regex patterns, and Unicode folding edges.
  ExecOk(sess, "BEGIN");
  for (int i = 2; i <= 210; ++i) {
    ExecOk(sess,
           fmt::format("INSERT INTO docs VALUES ({}, 'normal_log_entry_{}')", i,
                       i));
  }
  ExecOk(sess, "INSERT INTO docs VALUES (211, 'error_503_timeout_retry')");
  ExecOk(sess, "INSERT INTO docs VALUES (212, 'order_paid_2026')");
  ExecOk(sess, "INSERT INTO docs VALUES (213, 'order_shipped_2026')");
  ExecOk(sess, "INSERT INTO docs VALUES (214, 'Café Müller')");
  ExecOk(sess, "INSERT INTO docs VALUES (215, 'CAFÉ MÜLLER')");
  // U+017F long-s and U+212A Kelvin sign fold to 's' and 'k' under RE2 `~*`.
  ExecOk(sess, "INSERT INTO docs VALUES (216, 'te\xC5\xBFt_case')");
  ExecOk(sess, std::string("INSERT INTO docs VALUES (217, '\xE2\x84\xAA") +
                   "elvin_scale')");
  ExecOk(sess, "INSERT INTO docs VALUES (218, 'ab_middle_xy')");
  ExecOk(sess, "COMMIT");
  ExecOk(sess, "ANALYZE docs");

  AssertExactParity(sess,
                    "SELECT id FROM docs WHERE body ~ 'error_[0-9]+_timeout'",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(
      sess, "SELECT id FROM docs WHERE body ~ 'order_(paid|shipped)_[0-9]{4}'",
      /*expect_trigram_plan=*/true);
  AssertExactParity(sess, "SELECT id FROM docs WHERE body ~ '^ab.*xy$'",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(sess, "SELECT id FROM docs WHERE body ~* 'test_case'",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(sess, "SELECT id FROM docs WHERE body ~* 'kelvin_scale'",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(sess, "SELECT id FROM docs WHERE body ~* 'café'",
                    /*expect_trigram_plan=*/true);

  // Non-empty table with non-NULL rows: invalid regex MUST raise `2201B`
  // (including RE2-rejected backreference `\1` even when `zzzzz` has 0 trigram
  // hits!).
  auto bad1 = sess.Execute("SELECT id FROM docs WHERE body ~ '[unclosed'");
  ASSERT_FALSE(bad1.ok());
  EXPECT_EQ(bad1.status().sql_state(), SqlState::INVALID_REGULAR_EXPRESSION);

  auto bad2 = sess.Execute("SELECT id FROM docs WHERE body ~ 'zzzzz\\1'");
  ASSERT_FALSE(bad2.ok());
  EXPECT_EQ(bad2.status().sql_state(), SqlState::INVALID_REGULAR_EXPRESSION);

  // Invalid regex combined with an otherwise-selective trigram LIKE/OR atom
  // MUST still raise `2201B` (never short-circuited to 0 rows).
  auto bad3 = sess.Execute(
      "SELECT id FROM docs WHERE body ~ '[unclosed' AND body LIKE '%zzzzz%'");
  ASSERT_FALSE(bad3.ok());
  EXPECT_EQ(bad3.status().sql_state(), SqlState::INVALID_REGULAR_EXPRESSION);

  auto bad4 = sess.Execute(
      "SELECT id FROM docs WHERE (body ~ '[unclosed' AND body LIKE '%zzzzz%') "
      "OR body LIKE '%yyyyy%'");
  ASSERT_FALSE(bad4.ok());
  EXPECT_EQ(bad4.status().sql_state(), SqlState::INVALID_REGULAR_EXPRESSION);
}

TEST_F(TrigramIndexIntegrationTest,
       SimilarityFilterTopKNullsFirstSafetyAndShowTrgm) {
  Session sess(db_.get());

  // Verify `show_trgm` (including deduplication when literal `$` collides with
  // end-marker display) and standalone `similarity` NULL-strictness.
  QueryResult st = ExecOk(sess,
                          "SELECT show_trgm('Rock'), similarity('a', NULL), "
                          "show_trgm('ab$ab')");
  ASSERT_EQ(st.rows.size(), 1u);
  EXPECT_FALSE(st.rows[0][0].IsNull());
  EXPECT_TRUE(st.rows[0][1].IsNull());
  ASSERT_FALSE(st.rows[0][2].IsNull());
  {
    const auto& elems = st.rows[0][2].GetArray();
    std::vector<std::string> seen;
    seen.reserve(elems.size());
    for (const Value& e : elems) {
      seen.emplace_back(e.GetText());
    }
    EXPECT_TRUE(std::is_sorted(seen.begin(), seen.end()));
    EXPECT_EQ(std::adjacent_find(seen.begin(), seen.end()), seen.end())
        << "show_trgm('ab$ab') must not emit duplicate display elements";
  }

  ExecOk(sess, "CREATE TABLE items (id INT PRIMARY KEY, name TEXT)");
  ExecOk(sess, "BEGIN");
  for (int i = 1; i <= 200; ++i) {
    ExecOk(sess,
           fmt::format(
               "INSERT INTO items VALUES ({}, 'unrelated_catalog_item_{}')", i,
               i));
  }
  ExecOk(sess, "INSERT INTO items VALUES (201, 'rocksql_engine')");
  ExecOk(sess, "INSERT INTO items VALUES (202, 'rocksql_engines')");
  ExecOk(sess, "INSERT INTO items VALUES (203, 'rocksql_htap')");
  ExecOk(sess, "INSERT INTO items VALUES (204, '北京市海淀区')");
  ExecOk(sess, "INSERT INTO items VALUES (205, NULL)");
  ExecOk(sess, "COMMIT");
  ExecOk(sess, "ANALYZE items");

  // Capture `SeqScan` baseline similarity score for CJK before creating index.
  QueryResult cjk_seq = ExecOk(
      sess, "SELECT similarity(name, '北京市') FROM items WHERE id = 204");
  ASSERT_EQ(cjk_seq.rows.size(), 1u);
  const double expected_cjk_sim = cjk_seq.rows[0][0].GetFloat8();

  ExecOk(sess, "CREATE INDEX idx_items_trgm ON items USING trigram (name)");

  // 1. Similarity filter (`>=`, `>`, zero-col `COUNT(*)`, `NUMERIC` threshold,
  //    and narrowing `CAST(0.3 AS INT4)` threshold).
  AssertExactParity(sess,
                    "SELECT id, name FROM items WHERE similarity(name, "
                    "'rocksql_engine') >= 0.4",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(sess,
                    "SELECT COUNT(*) FROM items WHERE similarity(name, "
                    "'rocksql_engine') > 0.3",
                    /*expect_trigram_plan=*/true);
  AssertExactParity(sess,
                    "SELECT COUNT(*) FROM items WHERE similarity(name, "
                    "'rocksql_engine') >= 0.0::NUMERIC",
                    /*expect_trigram_plan=*/false);
  AssertExactParity(sess,
                    "SELECT COUNT(*) FROM items WHERE similarity(name, "
                    "'rocksql_engine') >= CAST(0.3 AS INT4)",
                    /*expect_trigram_plan=*/false);

  // 2. CRITICAL NULLS FIRST safety on nullable column: bare `DESC LIMIT 5`
  //    MUST decline `TrigramIndexScan` so row 205 (`NULL`) comes FIRST!
  {
    const std::string sql =
        "SELECT id, similarity(name, 'rocksql_engine') AS s FROM items "
        "ORDER BY s DESC LIMIT 5";
    const std::string plan = ExplainText(sess, sql);
    EXPECT_EQ(plan.find("TrigramIndexScan"), std::string::npos)
        << "Bare DESC on nullable col must NOT use TrigramIndexScan!\n"
        << plan;
    QueryResult qr = ExecOk(sess, sql);
    ASSERT_EQ(qr.rows.size(), 5u);
    EXPECT_EQ(qr.rows[0][0].GetInt4(), 205);
    EXPECT_TRUE(qr.rows[0][1].IsNull());
  }

  // 3. Explicit `DESC NULLS LAST LIMIT 5` uses `TrigramIndexScan` and preserves
  //    exact parity (including zero-similarity / NULL padding when fewer than K
  //    positive matches exist).
  AssertExactParity(
      sess,
      "SELECT id, similarity(name, 'rocksql_engine') AS s FROM items "
      "ORDER BY s DESC NULLS LAST LIMIT 3",
      /*expect_trigram_plan=*/true, /*preserve_order=*/true);
  AssertExactParity(
      sess,
      "SELECT id, similarity(name, 'rocksql_engine') AS s FROM items "
      "ORDER BY s DESC NULLS LAST LIMIT 2 OFFSET 1",
      /*expect_trigram_plan=*/true, /*preserve_order=*/true);
  AssertExactParity(
      sess,
      "SELECT id, similarity(name, 'zzz_no_match_zzz') AS s FROM items "
      "ORDER BY s DESC NULLS LAST LIMIT 5",
      /*expect_trigram_plan=*/true, /*preserve_order=*/false);

  // 4. `WHERE similarity(...) >= 0.2 ORDER BY ... DESC LIMIT 5` rejects NULLs,
  //    so `TrigramIndexScan` activates even without `NULLS LAST`!
  AssertExactParity(
      sess,
      "SELECT id, similarity(name, 'rocksql_engine') AS s FROM items "
      "WHERE similarity(name, 'rocksql_engine') >= 0.2 "
      "ORDER BY s DESC LIMIT 5",
      /*expect_trigram_plan=*/true, /*preserve_order=*/true);

  // 5. CJK similarity score is bit-identical regardless of `cjk_bigram=true`.
  QueryResult cjk_idx = ExecOk(sess,
                               "SELECT similarity(name, '北京市') FROM items "
                               "WHERE similarity(name, '北京市') > 0.1");
  ASSERT_EQ(cjk_idx.rows.size(), 1u);
  EXPECT_DOUBLE_EQ(cjk_idx.rows[0][0].GetFloat8(), expected_cjk_sim);
}

TEST_F(TrigramIndexIntegrationTest,
       MvccRepeatableReadRyowEvictionColdReloadAndReopenRecovery) {
  {
    Session s1(db_.get());
    Session s2(db_.get());

    ExecOk(s1, "CREATE TABLE notes (id INT PRIMARY KEY, body TEXT NOT NULL)");
    ExecOk(s1, "BEGIN");
    for (int i = 1; i <= 180; ++i) {
      ExecOk(s1, fmt::format(
                     "INSERT INTO notes VALUES ({}, 'filler_document_row_{}')",
                     i, i));
    }
    ExecOk(s1, "INSERT INTO notes VALUES (200, 'alpha_original_token')");
    ExecOk(s1, "INSERT INTO notes VALUES (201, 'beta_to_delete_token')");
    ExecOk(s1, "COMMIT");
    ExecOk(s1, "ANALYZE notes");
    ExecOk(s1, "CREATE INDEX idx_notes_trgm ON notes USING trigram (body)");

    // Open REPEATABLE READ snapshot BEFORE mutations.
    ExecOk(s2, "BEGIN ISOLATION LEVEL REPEATABLE READ");
    QueryResult snap_before =
        ExecOk(s2, "SELECT id FROM notes WHERE body LIKE '%original_token%'");
    ASSERT_EQ(snap_before.rows.size(), 1u);
    EXPECT_EQ(snap_before.rows[0][0].GetInt4(), 200);

    // Mutate in s1 and commit.
    ExecOk(s1, "UPDATE notes SET body = 'alpha_updated_token' WHERE id = 200");
    ExecOk(s1, "DELETE FROM notes WHERE id = 201");
    ExecOk(s1, "INSERT INTO notes VALUES (202, 'gamma_fresh_token')");

    // s2's older REPEATABLE READ snapshot must still see pre-mutation state!
    QueryResult snap_still_old =
        ExecOk(s2, "SELECT id FROM notes WHERE body LIKE '%original_token%'");
    ASSERT_EQ(snap_still_old.rows.size(), 1u);
    QueryResult snap_no_fresh =
        ExecOk(s2, "SELECT id FROM notes WHERE body LIKE '%gamma_fresh%'");
    EXPECT_TRUE(snap_no_fresh.rows.empty());
    ExecOk(s2, "COMMIT");

    // Uncommitted RYOW + SAVEPOINT rollback in s1.
    ExecOk(s1, "BEGIN");
    ExecOk(s1, "INSERT INTO notes VALUES (203, 'ryow_uncommitted_magic')");
    ExecOk(s1, "UPDATE notes SET body = 'ryow_rewritten_gamma' WHERE id = 202");
    ExecOk(s1, "SAVEPOINT sp1");
    ExecOk(s1, "INSERT INTO notes VALUES (204, 'savepoint_discarded_magic')");
    QueryResult ryow_see_sp = ExecOk(
        s1, "SELECT id FROM notes WHERE body LIKE '%_magic%' ORDER BY id");
    ASSERT_EQ(ryow_see_sp.rows.size(), 2u);
    ExecOk(s1, "ROLLBACK TO SAVEPOINT sp1");

    QueryResult ryow_after_sp = ExecOk(
        s1, "SELECT id FROM notes WHERE body LIKE '%_magic%' ORDER BY id");
    ASSERT_EQ(ryow_after_sp.rows.size(), 1u);
    EXPECT_EQ(ryow_after_sp.rows[0][0].GetInt4(), 203);

    QueryResult ryow_old_gamma =
        ExecOk(s1, "SELECT id FROM notes WHERE body LIKE '%gamma_fresh%'");
    EXPECT_TRUE(ryow_old_gamma.rows.empty());
    ExecOk(s1, "ROLLBACK");

    // After full ROLLBACK, gamma_fresh is visible again and 203 is gone.
    QueryResult post_rb =
        ExecOk(s1, "SELECT id FROM notes WHERE body LIKE '%gamma_fresh%'");
    ASSERT_EQ(post_rb.rows.size(), 1u);
    EXPECT_EQ(post_rb.rows[0][0].GetInt4(), 202);

    // Force eviction and verify single-flight on-demand cold reload.
    ASSERT_NE(db_->text_index_manager(), nullptr);
    auto stats_before = db_->text_index_manager()->GetTelemetryRows();
    ASSERT_EQ(stats_before.size(), 1u);
    EXPECT_EQ(stats_before[0].access_method, "trigram");
    auto tidx = db_->text_index_manager()->GetIndex(stats_before[0].index_id);
    ASSERT_NE(tidx, nullptr);
    ASSERT_TRUE(tidx->TryEvictFromMemory(tidx->residency_epoch()));
    EXPECT_EQ(tidx->state(), SidecarResidencyState::EVICTED);

    // Insert a post-eviction row, then query: cold reload must restore segment
    // + catch up post-eviction delta and increment `reload_count`.
    ExecOk(s1, "INSERT INTO notes VALUES (205, 'post_eviction_delta_token')");
    QueryResult reloaded_q = ExecOk(
        s1, "SELECT id FROM notes WHERE body LIKE '%post_eviction_delta%'");
    ASSERT_EQ(reloaded_q.rows.size(), 1u);
    EXPECT_EQ(reloaded_q.rows[0][0].GetInt4(), 205);

    auto stats_after = db_->text_index_manager()->GetTelemetryRows();
    ASSERT_EQ(stats_after.size(), 1u);
    EXPECT_GE(stats_after[0].reload_count, 1u);
  }

  // Reopen database from disk and verify crash/restart recovery of trigram
  // manifest + segment + telemetry.
  OpenDb(DbConfig{});
  Session s_reopen(db_.get());
  QueryResult recovered = ExecOk(
      s_reopen, "SELECT id FROM notes WHERE body LIKE '%post_eviction_delta%'");
  ASSERT_EQ(recovered.rows.size(), 1u);
  EXPECT_EQ(recovered.rows[0][0].GetInt4(), 205);

  QueryResult tel = ExecOk(s_reopen,
                           "SELECT index_name, access_method, tokenizer, state "
                           "FROM pg_catalog.rocksql_text_indexes WHERE "
                           "index_name = 'idx_notes_trgm'");
  ASSERT_EQ(tel.rows.size(), 1u);
  EXPECT_EQ(tel.rows[0][1].GetText(), "trigram");
  EXPECT_EQ(tel.rows[0][2].GetText(), "trigram(3,cjk)");
  EXPECT_EQ(tel.rows[0][3].GetText(), "READY");
}

TEST_F(TrigramIndexIntegrationTest, DdlValidationLifecycleAlterTableAndGuc) {
  Session sess(db_.get());
  ExecOk(sess, "CREATE TABLE t (id INT PRIMARY KEY, a INT, s1 TEXT, s2 TEXT)");

  // Validation error cases.
  EXPECT_FALSE(
      sess.Execute("CREATE UNIQUE INDEX i1 ON t USING trigram (s1)").ok());
  EXPECT_FALSE(
      sess.Execute("CREATE INDEX i2 ON t USING trigram (s1, s2)").ok());
  EXPECT_FALSE(sess.Execute("CREATE INDEX i3 ON t USING trigram (a)").ok());
  EXPECT_FALSE(
      sess.Execute("CREATE INDEX i4 ON t USING trigram (s1 DESC)").ok());
  EXPECT_FALSE(
      sess.Execute("CREATE INDEX i5 ON t USING trigram (s1) WITH (gram_size=4)")
          .ok());
  EXPECT_FALSE(sess.Execute("CREATE INDEX i6 ON t USING trigram (s1) "
                            "WITH (gram_size=2, cjk_bigram=true)")
                   .ok());
  EXPECT_FALSE(
      sess.Execute("CREATE INDEX i7 ON t USING trigram (s1) WITH (bogus=1)")
          .ok());

  // Reject inside explicit transaction block (`25001`).
  ExecOk(sess, "BEGIN");
  auto in_txn = sess.Execute("CREATE INDEX i_txn ON t USING trigram (s1)");
  ASSERT_FALSE(in_txn.ok());
  EXPECT_EQ(in_txn.status().sql_state(), SqlState::ACTIVE_SQL_TRANSACTION);
  ExecOk(sess, "ROLLBACK");

  // Create valid trigram index and verify `pg_am`, `pg_get_indexdef`, and GUC.
  ExecOk(sess, "CREATE INDEX idx_t_s1 ON t USING trigram (s1)");
  ExecOk(sess, "CREATE INDEX IF NOT EXISTS idx_t_s1 ON t USING trigram (s1)");

  QueryResult am_res = ExecOk(
      sess, "SELECT amname FROM pg_catalog.pg_am WHERE amname = 'trigram'");
  ASSERT_EQ(am_res.rows.size(), 1u);

  QueryResult def_res = ExecOk(sess,
                               "SELECT pg_get_indexdef(oid) "
                               "FROM pg_catalog.pg_class "
                               "WHERE relname = 'idx_t_s1'");
  ASSERT_EQ(def_res.rows.size(), 1u);
  EXPECT_NE(def_res.rows[0][0].GetText().find("USING trigram"),
            std::string::npos);

  ExecOk(sess, "SET trigram.catchup_timeout_ms = 500");
  QueryResult guc_res = ExecOk(sess, "SHOW trigram.catchup_timeout_ms");
  ASSERT_EQ(guc_res.rows.size(), 1u);
  EXPECT_EQ(guc_res.rows[0][0].GetText(), "500");

  // `ALTER COLUMN TYPE` to non-TEXT must be rejected while trigram index exists.
  EXPECT_FALSE(sess.Execute("ALTER TABLE t ALTER COLUMN s1 TYPE INT4").ok());

  // O(1) `ALTER TABLE DROP COLUMN` on an unindexed column shifts `col_idx`
  // while keeping the trigram index alive, caught-up (zero timeout stall), and
  // accurate!
  ExecOk(sess, "INSERT INTO t VALUES (1, 10, 'hello_rocksql_world', 'other')");
  ExecOk(sess, "ALTER TABLE t DROP COLUMN a");
  const auto t0 = std::chrono::steady_clock::now();
  QueryResult after_drop_a =
      ExecOk(sess, "SELECT id FROM t WHERE s1 LIKE '%rocksql%'");
  const auto drop_query_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(
          std::chrono::steady_clock::now() - t0)
          .count();
  ASSERT_EQ(after_drop_a.rows.size(), 1u);
  EXPECT_EQ(after_drop_a.rows[0][0].GetInt4(), 1);
  EXPECT_LT(drop_query_ms, 250);

  // `TRUNCATE TABLE` rotates artifact cleanly.
  ExecOk(sess, "TRUNCATE TABLE t");
  QueryResult after_trunc =
      ExecOk(sess, "SELECT id FROM t WHERE s1 LIKE '%rocksql%'");
  EXPECT_TRUE(after_trunc.rows.empty());
  ExecOk(sess, "INSERT INTO t VALUES (2, 'post_truncate_rocksql', 'x')");
  QueryResult after_reinsert =
      ExecOk(sess, "SELECT id FROM t WHERE s1 LIKE '%truncate_rocksql%'");
  ASSERT_EQ(after_reinsert.rows.size(), 1u);
  EXPECT_EQ(after_reinsert.rows[0][0].GetInt4(), 2);

  // `DROP INDEX` removes the trigram index from telemetry cleanly.
  ExecOk(sess, "DROP INDEX idx_t_s1");
  QueryResult after_drop_idx =
      ExecOk(sess,
             "SELECT COUNT(*) FROM pg_catalog.rocksql_text_indexes "
             "WHERE index_name = 'idx_t_s1'");
  ASSERT_EQ(after_drop_idx.rows.size(), 1u);
  EXPECT_EQ(after_drop_idx.rows[0][0].GetInt8(), 0);
}

}  // namespace
}  // namespace rocksql
