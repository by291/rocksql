// =============================================================================
// tests/unit/multirange_like_test.cpp — Multi-Range & LIKE Tests
// =============================================================================
//
// Verifies (unified `IndexScanSpec::ranges` for `IN`, `OR`,
// `NOT BETWEEN`, composite prefixes, bounded 2-OR cross-products, runtime
// interval coalescing/point dedup, unique `0x00`/`0x01`, `DESC`, covering)
// and (`AnalyzeLikePrefix` and prefix `LIKE` range index scans,
// including escape rules, truncated UTF-8 soundness, and CBO selectivity).
// =============================================================================

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/text_utils.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class P23TestDb {
 public:
  explicit P23TestDb(std::string_view tag) {
    const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
    dir_ = std::filesystem::temp_directory_path() /
           ("rocksql_p23_mr_" + std::string(tag) + "_" + std::to_string(ts));
    std::filesystem::remove_all(dir_);

    DbConfig cfg;
    cfg.data_dir = dir_.string();
    auto open_res = Database::Open(cfg);
    EXPECT_TRUE(open_res.ok()) << open_res.status().message();
    db_ = std::move(open_res).value();
    sess_ = db_->CreateSession();
  }

  ~P23TestDb() {
    sess_.reset();
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(dir_, ec);
  }

  QueryResult MustExec(std::string_view sql) {
    auto res = sess_->Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n"
                          << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return {};
    }
    return std::move(res.value().back());
  }

  std::string MustExplain(std::string_view sql) {
    QueryResult res = MustExec("EXPLAIN " + std::string(sql));
    std::string out;
    for (const auto& row : res.rows) {
      if (!row.empty()) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  }

  std::vector<int32_t> MustQueryInt4Col0(std::string_view sql) {
    QueryResult res = MustExec(sql);
    std::vector<int32_t> vals;
    vals.reserve(res.rows.size());
    for (const auto& row : res.rows) {
      EXPECT_FALSE(row.empty());
      vals.push_back(row[0].GetInt4());
    }
    return vals;
  }

  Result<PortalExecuteResult> ExecPrepared(
      const std::string& name, std::string_view sql,
      const std::vector<std::optional<std::string>>& params) {
    if (Status st = sess_->Parse(name, sql, {}); !st.ok()) {
      return st;
    }
    if (Status st = sess_->BindText("", name, params); !st.ok()) {
      return st;
    }
    return sess_->ExecutePortal("", 0);
  }

  std::filesystem::path dir_;
  std::unique_ptr<Database> db_;
  std::unique_ptr<Session> sess_;
};

// -----------------------------------------------------------------------------
// Unit Tests: `text_utils::AnalyzeLikePrefix`
// -----------------------------------------------------------------------------

TEST(MultiRangeLikeTest, AnalyzeLikePrefixHandlesEscapesWildcardsAndUtf8) {
  // Exact equality (no wildcards, including empty string and escaped wildcards).
  {
    auto a = text_utils::AnalyzeLikePrefix("hello");
    EXPECT_TRUE(a.is_indexable);
    EXPECT_TRUE(a.is_exact_equality);
    EXPECT_FALSE(a.is_exact_prefix);
    EXPECT_EQ(a.literal_prefix, "hello");

    auto empty = text_utils::AnalyzeLikePrefix("");
    EXPECT_TRUE(empty.is_indexable);
    EXPECT_TRUE(empty.is_exact_equality);
    EXPECT_EQ(empty.literal_prefix, "");

    auto esc = text_utils::AnalyzeLikePrefix("a\\%b\\_c\\\\");
    EXPECT_TRUE(esc.is_indexable);
    EXPECT_TRUE(esc.is_exact_equality);
    EXPECT_EQ(esc.literal_prefix, "a%b_c\\");

    // Trailing lone backslash is a literal backslash in `MatchLike`.
    auto trail = text_utils::AnalyzeLikePrefix("abc\\");
    EXPECT_TRUE(trail.is_indexable);
    EXPECT_TRUE(trail.is_exact_equality);
    EXPECT_EQ(trail.literal_prefix, "abc\\");
  }

  // Exact prefix (`%`-only suffix).
  {
    auto a = text_utils::AnalyzeLikePrefix("abc%");
    EXPECT_TRUE(a.is_indexable);
    EXPECT_FALSE(a.is_exact_equality);
    EXPECT_TRUE(a.is_exact_prefix);
    EXPECT_EQ(a.literal_prefix, "abc");

    auto multi_pct = text_utils::AnalyzeLikePrefix("a\\_b%%%");
    EXPECT_TRUE(multi_pct.is_indexable);
    EXPECT_TRUE(multi_pct.is_exact_prefix);
    EXPECT_EQ(multi_pct.literal_prefix, "a_b");

    // Valid multi-byte UTF-8 prefix (`é` = 0xC3 0xA9) stays exact.
    auto utf8_ok = text_utils::AnalyzeLikePrefix("\xC3\xA9%");
    EXPECT_TRUE(utf8_ok.is_indexable);
    EXPECT_TRUE(utf8_ok.is_exact_prefix);
    EXPECT_EQ(utf8_ok.literal_prefix, "\xC3\xA9");
  }

  // Sound superset (non-exact: `_`, mid-string wildcards, truncated UTF-8).
  {
    auto under = text_utils::AnalyzeLikePrefix("abc_def");
    EXPECT_TRUE(under.is_indexable);
    EXPECT_FALSE(under.is_exact_equality);
    EXPECT_FALSE(under.is_exact_prefix);
    EXPECT_EQ(under.literal_prefix, "abc");

    auto mid = text_utils::AnalyzeLikePrefix("abc%xyz");
    EXPECT_TRUE(mid.is_indexable);
    EXPECT_FALSE(mid.is_exact_prefix);
    EXPECT_EQ(mid.literal_prefix, "abc");

    // Truncated 2-byte UTF-8 lead before `%` MUST NOT be marked exact prefix
    // because `MatchLike("\xC3\xA9", "\xC3%")` is false!
    auto trunc = text_utils::AnalyzeLikePrefix("\xC3%");
    EXPECT_TRUE(trunc.is_indexable);
    EXPECT_FALSE(trunc.is_exact_prefix);
    EXPECT_EQ(trunc.literal_prefix, "\xC3");
    EXPECT_FALSE(text_utils::MatchLike("\xC3\xA9", "\xC3%", false));

    // Backslash splitting a 2-byte UTF-8 sequence must also stay non-exact.
    auto split = text_utils::AnalyzeLikePrefix("\xC3\\\xA9%");
    EXPECT_TRUE(split.is_indexable);
    EXPECT_FALSE(split.is_exact_prefix);
    EXPECT_FALSE(text_utils::MatchLike("\xC3\xA9", "\xC3\\\xA9%", false));
  }

  // Non-indexable patterns (leading wildcard).
  for (std::string_view pat : {"%", "%%", "_", "%abc", "_abc"}) {
    auto a = text_utils::AnalyzeLikePrefix(pat);
    EXPECT_FALSE(a.is_indexable) << pat;
    EXPECT_FALSE(a.is_exact_equality) << pat;
    EXPECT_FALSE(a.is_exact_prefix) << pat;
  }
}

// -----------------------------------------------------------------------------
// Tests: Multi-Range `IN`, `OR`, `NOT BETWEEN`, Dedup, NULL, Faults
// -----------------------------------------------------------------------------

TEST(MultiRangeLikeTest, MultiRangeInOrNotBetweenCoalescingAndNullSafety) {
  P23TestDb env("in_or_notbetween");
  env.MustExec(
      "CREATE TABLE items ("
      "id INT PRIMARY KEY, a INT, b INT, note TEXT)");
  env.MustExec("CREATE INDEX idx_a ON items (a)");
  env.MustExec("CREATE INDEX idx_ab ON items (a, b)");

  env.MustExec(
      "INSERT INTO items VALUES "
      "(1, 10, 100, 'x'), "
      "(2, 20, 200, 'y'), "
      "(3, 30, 300, 'z'), "
      "(4, 40, 100, 'x'), "
      "(5, 50, 200, 'w'), "
      "(6, NULL, 100, 'n'), "
      "(7, 10, 200, 'k'), "
      "(8, 20, 100, 'm')");

  // 1. PK `IN` with duplicate constants -> deduplicated `multi-point` IndexScan
  //    with zero residual `Filter` and zero duplicate rows.
  {
    const std::string sql =
        "SELECT id FROM items WHERE id IN (3, 1, 3, 2, 1) ORDER BY id";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("IndexScan on items using PRIMARY (multi-point"),
              std::string::npos)
        << plan;
    EXPECT_EQ(plan.find("Filter"), std::string::npos) << plan;
    EXPECT_EQ(env.MustQueryInt4Col0(sql), (std::vector<int32_t>{1, 2, 3}));
  }

  // 2. PK `IN (1, NULL, 2)` -> static NULL branch skipped, non-NULL matches kept.
  {
    const std::string sql =
        "SELECT id FROM items WHERE id IN (1, NULL, 2) ORDER BY id";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("IndexScan on items using PRIMARY (multi-point"),
              std::string::npos)
        << plan;
    EXPECT_EQ(env.MustQueryInt4Col0(sql), (std::vector<int32_t>{1, 2}));
  }

  // 3. Dynamic `IN ($1, $2, $3)` with NULL + duplicate param -> drops NULL,
  //    deduplicates runtime point keys cleanly.
  {
    auto res = env.ExecPrepared(
        "s_in_null",
        "SELECT id FROM items WHERE id IN ($1, $2, $3) ORDER BY id",
        {std::nullopt, "4", "4"});
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_EQ(res.value().rows.size(), 1u);
    EXPECT_EQ(res.value().rows[0][0].GetInt4(), 4);

    // All-NULL dynamic params -> 0 rows cleanly.
    auto res_all_null = env.ExecPrepared(
        "s_in_all_null", "SELECT id FROM items WHERE id IN ($1, $2)",
        {std::nullopt, std::nullopt});
    ASSERT_TRUE(res_all_null.ok()) << res_all_null.status().message();
    EXPECT_TRUE(res_all_null.value().rows.empty());
  }

  // 4. Fault-bearing empty OR branch MUST NOT swallow `22012` division by zero.
  {
    auto err_res = env.sess_->Execute(
        "SELECT id FROM items WHERE (id = NULL AND 1 / 0 = 1) OR id = 2");
    ASSERT_FALSE(err_res.ok());
    EXPECT_EQ(err_res.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  }

  // 5. `NOT BETWEEN` -> 2-range IndexScan excluding NULLs cleanly.
  {
    const std::string explain_sql =
        "SELECT id FROM items WHERE a NOT BETWEEN 20 AND 40";
    const std::string plan = env.MustExplain(explain_sql);
    EXPECT_NE(
        plan.find("IndexScan on items using idx_a (multi-range, covering=true"),
        std::string::npos)
        << plan;
    EXPECT_EQ(plan.find("Filter"), std::string::npos) << plan;
    EXPECT_EQ(env.MustQueryInt4Col0(explain_sql + " ORDER BY id"),
              (std::vector<int32_t>{1, 5, 7}));
  }

  // 6. Overlapping ranges + point lookup on `a` -> coalesced, zero duplicates,
  //    excludes NULL row (id=6).
  {
    const std::string explain_sql =
        "SELECT id FROM items "
        "WHERE (a >= 10 AND a <= 30) OR (a >= 20 AND a <= 40) OR a = 20";
    const std::string plan = env.MustExplain(explain_sql);
    EXPECT_NE(plan.find("IndexScan on items using idx_a (multi-range"),
              std::string::npos)
        << plan;
    EXPECT_EQ(env.MustQueryInt4Col0(explain_sql + " ORDER BY id"),
              (std::vector<int32_t>{1, 2, 3, 4, 7, 8}));
  }

  // 7. Rule A: cross-column OR with unindexed branch MUST stay SeqScan.
  {
    const std::string sql =
        "SELECT id FROM items WHERE a = 10 OR note = 'w' ORDER BY id";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("SeqScan on items"), std::string::npos) << plan;
    EXPECT_EQ(env.MustQueryInt4Col0(sql), (std::vector<int32_t>{1, 5, 7}));
  }

  // 8. Rule B: OR branches with unconsumed predicates use multi-range IndexScan
  //    as a sound superset AND retain residual `Filter`.
  {
    const std::string explain_sql =
        "SELECT id FROM items "
        "WHERE (a = 10 AND note = 'x') OR (a = 20 AND note = 'm')";
    const std::string plan = env.MustExplain(explain_sql);
    EXPECT_NE(plan.find("IndexScan on items"), std::string::npos) << plan;
    EXPECT_NE(plan.find("Filter"), std::string::npos) << plan;
    EXPECT_EQ(env.MustQueryInt4Col0(explain_sql + " ORDER BY id"),
              (std::vector<int32_t>{1, 8}));
  }

  // 9. Composite `(a, b)` multi-range & bounded 2-OR cross-product.
  {
    const std::string sql1 =
        "SELECT id FROM items "
        "WHERE (a = 10 AND b > 150) OR (a = 20 AND b < 150) ORDER BY id";
    const std::string plan1 = env.MustExplain(sql1);
    EXPECT_NE(
        plan1.find(
            "IndexScan on items using idx_ab (multi-range, covering=true"),
        std::string::npos)
        << plan1;
    EXPECT_EQ(plan1.find("Filter"), std::string::npos) << plan1;
    EXPECT_EQ(env.MustQueryInt4Col0(sql1), (std::vector<int32_t>{7, 8}));

    const std::string sql2 =
        "SELECT id FROM items WHERE a IN (10, 20) AND b IN (100, 200) "
        "ORDER BY id";
    const std::string plan2 = env.MustExplain(sql2);
    EXPECT_NE(
        plan2.find(
            "IndexScan on items using idx_ab (multi-range, covering=true"),
        std::string::npos)
        << plan2;
    EXPECT_EQ(plan2.find("Filter"), std::string::npos) << plan2;
    EXPECT_EQ(env.MustQueryInt4Col0(sql2), (std::vector<int32_t>{1, 2, 7, 8}));
  }
}

TEST(MultiRangeLikeTest, UniqueCompositePartitionsDescAndPrefixLike) {
  P23TestDb env("unique_desc_like");
  env.MustExec(
      "CREATE TABLE docs ("
      "id INT PRIMARY KEY, grp INT, tag TEXT, title TEXT)");
  env.MustExec("CREATE UNIQUE INDEX idx_u_grp_tag ON docs (grp, tag)");
  env.MustExec("CREATE INDEX idx_title_desc ON docs (title DESC)");

  env.MustExec(
      "INSERT INTO docs VALUES "
      "(1, 1, 'x', 'apple'), "
      "(2, 1, NULL, 'application'), "
      "(3, 2, NULL, 'app_store'), "
      "(4, 2, 'y', 'banana'), "
      "(5, 3, 'z', 'band'), "
      "(6, 3, NULL, NULL), "
      "(7, 4, 'w', 'a_box'), "
      "(8, 4, 'v', 'axbox')");

  // 1. Composite UNIQUE partial-prefix `grp IN (1, 2)` must scan BOTH `0x00`
  //    (NULL `tag`) and `0x01` (non-NULL `tag`) partitions without duplicates.
  {
    const std::string sql =
        "SELECT id FROM docs WHERE grp IN (1, 2) ORDER BY id";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("IndexScan on docs using idx_u_grp_tag (multi-range, "
                        "covering=true"),
              std::string::npos)
        << plan;
    EXPECT_EQ(env.MustQueryInt4Col0(sql), (std::vector<int32_t>{1, 2, 3, 4}));
  }

  // 2. Prefix `LIKE 'app%'` on DESC TEXT index -> exact consumption (no Filter),
  //    excludes NULL row (id=6).
  {
    const std::string sql =
        "SELECT id FROM docs WHERE title LIKE 'app%' ORDER BY id";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(
        plan.find(
            "IndexScan on docs using idx_title_desc (range, covering=true"),
        std::string::npos)
        << plan;
    EXPECT_EQ(plan.find("Filter"), std::string::npos) << plan;
    EXPECT_EQ(env.MustQueryInt4Col0(sql), (std::vector<int32_t>{1, 2, 3}));
  }

  // 3. Escaped underscore `LIKE 'a\_b%'` -> exact prefix `"a_b"` (matches id=7,
  //    NOT id=8 `'axbox'`).
  {
    const std::string sql =
        "SELECT id FROM docs WHERE title LIKE 'a\\_b%' ORDER BY id";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("IndexScan on docs using idx_title_desc"),
              std::string::npos)
        << plan;
    EXPECT_EQ(plan.find("Filter"), std::string::npos) << plan;
    EXPECT_EQ(env.MustQueryInt4Col0(sql), (std::vector<int32_t>{7}));
  }

  // 4. Non-exact `LIKE 'app%e'` -> sound superset IndexScan + residual Filter!
  {
    const std::string sql =
        "SELECT id FROM docs WHERE title LIKE 'app%e' ORDER BY id";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("IndexScan on docs using idx_title_desc"),
              std::string::npos)
        << plan;
    EXPECT_NE(plan.find("Filter"), std::string::npos) << plan;
    EXPECT_EQ(env.MustQueryInt4Col0(sql), (std::vector<int32_t>{1, 3}));
  }

  // 5. Wildcard-free `LIKE 'banana'` -> exact equality IndexScan, no Filter.
  {
    const std::string sql =
        "SELECT id FROM docs WHERE title LIKE 'banana' ORDER BY id";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("IndexScan on docs using idx_title_desc"),
              std::string::npos)
        << plan;
    EXPECT_EQ(plan.find("Filter"), std::string::npos) << plan;
    EXPECT_EQ(env.MustQueryInt4Col0(sql), (std::vector<int32_t>{4}));
  }

  // 6. `OR`-combined prefix `LIKE` -> multi-range IndexScan with NO Filter!
  {
    const std::string sql =
        "SELECT id FROM docs WHERE title LIKE 'app%' OR title LIKE 'ban%' "
        "ORDER BY id";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("IndexScan on docs using idx_title_desc (multi-range"),
              std::string::npos)
        << plan;
    EXPECT_EQ(plan.find("Filter"), std::string::npos) << plan;
    EXPECT_EQ(env.MustQueryInt4Col0(sql),
              (std::vector<int32_t>{1, 2, 3, 4, 5}));
  }

  // 7. `ILIKE` MUST NOT extract a binary prefix range (stays SeqScan).
  {
    const std::string sql =
        "SELECT id FROM docs WHERE title ILIKE 'APP%' ORDER BY id";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("SeqScan on docs"), std::string::npos) << plan;
    EXPECT_EQ(env.MustQueryInt4Col0(sql), (std::vector<int32_t>{1, 2, 3}));
  }

  // 8. Truncated UTF-8 lead byte `"\xC3%"` against `'é'` (`"\xC3\xA9"`):
  //    IndexScan MUST retain residual LIKE filter and return 0 rows matching
  //    `MatchLike` / `SeqScan` identically.
  {
    env.MustExec(
        "INSERT INTO docs VALUES (9, 5, 'u', '\xC3\xA9"
        "clair')");
    const std::string sql =
        "SELECT id FROM docs WHERE title LIKE '\xC3%' ORDER BY id";
    const std::string plan = env.MustExplain(sql);
    EXPECT_NE(plan.find("Filter"), std::string::npos) << plan;
    EXPECT_TRUE(env.MustQueryInt4Col0(sql).empty());
  }
}

TEST(MultiRangeLikeTest, CboCutoffFallsBackToSeqScanForBroadOr) {
  P23TestDb env("cbo_cutoff");
  env.MustExec("CREATE TABLE nums (id INT PRIMARY KEY, k INT, payload TEXT)");
  env.MustExec("CREATE INDEX idx_k ON nums (k)");

  std::string ins = "INSERT INTO nums VALUES ";
  for (int i = 1; i <= 200; ++i) {
    if (i > 1) {
      ins += ", ";
    }
    ins += "(" + std::to_string(i) + ", " + std::to_string(i) + ", 'v" +
           std::to_string(i) + "')";
  }
  env.MustExec(ins);
  env.MustExec("ANALYZE nums");

  // Selective multi-point PK lookup -> IndexScan wins easily.
  {
    const std::string plan =
        env.MustExplain("SELECT payload FROM nums WHERE id IN (5, 50, 150)");
    EXPECT_NE(plan.find("IndexScan on nums using PRIMARY (multi-point"),
              std::string::npos)
        << plan;
  }

  // Broad non-covering OR spanning ~90% of table -> CBO picks SeqScan!
  {
    const std::string plan =
        env.MustExplain("SELECT payload FROM nums WHERE k < 90 OR k > 110");
    EXPECT_NE(plan.find("SeqScan on nums"), std::string::npos) << plan;
  }
}

}  // namespace
}  // namespace rocksql
