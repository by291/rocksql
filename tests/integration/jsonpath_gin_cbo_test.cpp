// =============================================================================
// tests/integration/jsonpath_gin_cbo_test.cpp — JSONPath GIN & CBO Integration
// =============================================================================
//
// End-to-end integration tests for Stage 3 native GIN pushdown and CBO:
//   - Differential `GinIndexScan` vs `SeqScan` (`enable_indexscan = off`)
//     parity across `jsonb_ops` and `jsonb_path_ops`, including `lax` array
//     auto-unwrap (`{"a":"x"}` vs `{"a":["x"]}`), nested filters, `AND`/`OR`,
//     and numeric canonical equivalence.
//   - Exact `silent = false` error parity (`2203A` on `strict` paths),
//     `silent = true` GIN acceleration, `silent = NULL` -> 0 rows, and
//     predicate-root `@?` non-pruning soundness.
//   - Expression GIN, partial GIN (`WHERE doc IS NOT NULL` via strict
//     implication), and Extended Query `$1` `path` + `vars` pushdown.
//   - Structural CBO selectivity crossover (`rare` -> `GinIndexScan` vs
//     `common` -> `SeqScan`) for both `@@` and `jsonb_path_match(...)`.
//   - `SERIALIZABLE` SSI rw-antidependency (`40001`) over JSONPath GIN scans.
// =============================================================================

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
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

class JsonPathGinCboTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_jp_gin_cbo_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::filesystem::remove_all(db_dir_);

    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    cfg.sync_wal = false;
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  void TearDown() override {
    db_.reset();
    std::filesystem::remove_all(db_dir_);
  }

  QueryResult ExecOk(Session& s, std::string_view sql) {
    auto res = s.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  "
                          << (res.ok() ? "" : res.status().message());
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  std::string ExplainText(Session& s, std::string_view sql) {
    QueryResult qr = ExecOk(s, "EXPLAIN " + std::string(sql));
    std::string out;
    for (const auto& row : qr.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        out += row[0].GetText() + "\n";
      }
    }
    return out;
  }

  std::vector<int32_t> CollectIds(Session& s, std::string_view sql) {
    QueryResult qr = ExecOk(s, sql);
    std::vector<int32_t> ids;
    ids.reserve(qr.rows.size());
    for (const auto& r : qr.rows) {
      ids.push_back(r[0].GetInt4());
    }
    std::sort(ids.begin(), ids.end());
    return ids;
  }

  void AssertGinParity(Session& s, std::string_view sql,
                       bool expect_gin = true) {
    ExecOk(s, "SET enable_indexscan = on;");
    const std::string plan = ExplainText(s, sql);
    if (expect_gin) {
      EXPECT_NE(plan.find("GinIndexScan"), std::string::npos)
          << "Expected GinIndexScan for:\n"
          << sql << "\nActual plan:\n"
          << plan;
    }
    const std::vector<int32_t> gin_ids = CollectIds(s, sql);

    ExecOk(s, "SET enable_indexscan = off;");
    const std::vector<int32_t> seq_ids = CollectIds(s, sql);
    ExecOk(s, "SET enable_indexscan = on;");

    EXPECT_EQ(gin_ids, seq_ids) << "Parity mismatch for SQL: " << sql;
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

TEST_F(JsonPathGinCboTest, DifferentialParityBothOpClassesAndLaxAutoUnwrap) {
  Session s(db_.get());

  ExecOk(s, "CREATE TABLE docs (id int PRIMARY KEY, doc jsonb);");

  // Insert 200 background rows + targeted edge-case rows so GIN is cost-optimal.
  std::string bulk = "INSERT INTO docs VALUES ";
  for (int i = 1; i <= 200; ++i) {
    if (i > 1) {
      bulk += ",";
    }
    bulk += "(" + std::to_string(i) +
            ", '{\"kind\":\"bg\",\"n\":" + std::to_string(i) + "}')";
  }
  bulk +=
      ",(201, '{\"a\":\"gold\",\"n\":1.0,\"user\":{\"tier\":\"vip\"}}')"
      ",(202, '{\"a\":[\"gold\",\"silver\"],\"tags\":[\"rare\"]}')"
      ",(203, '{\"a\":null,\"items\":[{\"sku\":\"RARE\",\"qty\":2}]}')"
      ",(204, '{}')"
      ",(205, NULL);";
  ExecOk(s, bulk);

  for (const char* opclass : {"jsonb_ops", "jsonb_path_ops"}) {
    ExecOk(s, "DROP INDEX IF EXISTS idx_docs_gin;");
    ExecOk(s, std::string("CREATE INDEX idx_docs_gin ON docs USING gin (doc ") +
                  opclass + ");");
    ExecOk(s, "ANALYZE docs;");

    // `lax` string equality MUST match BOTH 201 (`{"a":"gold"}`) and 202
    // (`{"a":["gold","silver"]}`)!
    const std::string q_lax_unwrap =
        "SELECT id FROM docs WHERE doc @@ '$.a == \"gold\"'";
    AssertGinParity(s, q_lax_unwrap, /*expect_gin=*/true);
    EXPECT_EQ(CollectIds(s, q_lax_unwrap), (std::vector<int32_t>{201, 202}));

    AssertGinParity(
        s, "SELECT id FROM docs WHERE doc @? '$.user ? (@.tier == \"vip\")'",
        /*expect_gin=*/true);
    AssertGinParity(s,
                    "SELECT id FROM docs WHERE doc @? '$.items[*] ? (@.sku == "
                    "\"RARE\" && @.qty == 2)'",
                    /*expect_gin=*/true);
    AssertGinParity(s,
                    "SELECT id FROM docs WHERE doc @@ '$.tags[*] == \"rare\" "
                    "|| $.user.tier == \"vip\"'",
                    /*expect_gin=*/true);
    AssertGinParity(s,
                    "SELECT id FROM docs WHERE jsonb_path_exists(doc, '$.a ? "
                    "(@ == $v)', '{\"v\":\"gold\"}'::jsonb)",
                    /*expect_gin=*/true);
    AssertGinParity(s,
                    "SELECT id FROM docs WHERE jsonb_path_match(doc, '$.n == 1 "
                    "&& $.a == \"gold\"')",
                    /*expect_gin=*/true);

    // Predicate-root `@?` emits `false` on non-matching rows -> returns ALL
    // non-NULL rows (must NOT use GIN pruning!).
    const std::string q_pred_exists =
        "SELECT id FROM docs WHERE doc @? '$.a == \"gold\"'";
    AssertGinParity(s, q_pred_exists, /*expect_gin=*/false);
    EXPECT_EQ(CollectIds(s, q_pred_exists).size(), 204u);
  }
}

TEST_F(JsonPathGinCboTest, SilentErrorParityAndStrictNullSemantics) {
  Session s(db_.get());

  ExecOk(s,
         "CREATE TABLE items (id int PRIMARY KEY, doc jsonb);"
         "CREATE INDEX idx_items_gin ON items USING gin (doc);");

  std::string ins = "INSERT INTO items VALUES ";
  for (int i = 1; i <= 150; ++i) {
    if (i > 1) {
      ins += ",";
    }
    ins += "(" + std::to_string(i) + ", '{\"other\":1}')";
  }
  ins += ",(151, '{\"target\":\"hit\"}');";
  ExecOk(s, ins);
  ExecOk(s, "ANALYZE items;");

  // `strict` + `silent = false` MUST NOT prune the 150 non-matching rows; it
  // MUST raise SQLSTATE `2203A` (SQL_JSON_MEMBER_NOT_FOUND)!
  {
    auto res = s.Execute(
        "SELECT id FROM items "
        "WHERE jsonb_path_exists(doc, 'strict $.target ? (@ == \"hit\")', "
        "                        '{}'::jsonb, false)");
    ASSERT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::SQL_JSON_MEMBER_NOT_FOUND)
        << res.status().message();
  }

  // `strict` + `silent = true` pushes down cleanly to `GinIndexScan`!
  const std::string q_silent_true =
      "SELECT id FROM items "
      "WHERE jsonb_path_exists(doc, 'strict $.target ? (@ == \"hit\")', "
      "                        '{}'::jsonb, true)";
  AssertGinParity(s, q_silent_true, /*expect_gin=*/true);
  EXPECT_EQ(CollectIds(s, q_silent_true), (std::vector<int32_t>{151}));

  // `silent = NULL` -> strict NULL -> 0 rows!
  {
    auto r = ExecOk(s,
                    "SELECT id FROM items "
                    "WHERE jsonb_path_exists(doc, '$.target ? (@ == \"hit\")', "
                    "                        '{}'::jsonb, NULL::boolean)");
    EXPECT_TRUE(r.rows.empty());
  }
}

TEST_F(JsonPathGinCboTest, ExpressionPartialGinAndPreparedPathVarsPushdown) {
  Session s(db_.get());

  ExecOk(s, "CREATE TABLE ev (id int PRIMARY KEY, doc jsonb);");
  std::string ins = "INSERT INTO ev VALUES ";
  for (int i = 1; i <= 150; ++i) {
    if (i > 1) {
      ins += ",";
    }
    ins += "(" + std::to_string(i) + ", '{\"meta\":{\"tag\":\"bg\"}}')";
  }
  ins += ",(151, '{\"meta\":{\"tag\":\"needle\"}}'),(152, NULL);";
  ExecOk(s, ins);

  // 1. Expression GIN index on `(doc->'meta')`.
  ExecOk(s, "CREATE INDEX idx_ev_meta ON ev USING gin ((doc->'meta'));");
  ExecOk(s, "ANALYZE ev;");
  AssertGinParity(
      s, "SELECT id FROM ev WHERE (doc->'meta') @@ '$.tag == \"needle\"'",
      /*expect_gin=*/true);
  ExecOk(s, "DROP INDEX idx_ev_meta;");

  // 2. Partial GIN index `WHERE doc IS NOT NULL` matched by strict
  //    `jsonb_path_exists` via `SingleAtomImplies`.
  ExecOk(s,
         "CREATE INDEX idx_ev_partial ON ev USING gin (doc jsonb_path_ops) "
         "WHERE doc IS NOT NULL;");
  ExecOk(s, "ANALYZE ev;");
  AssertGinParity(
      s,
      "SELECT id FROM ev "
      "WHERE jsonb_path_exists(doc, '$.meta ? (@.tag == \"needle\")')",
      /*expect_gin=*/true);

  // 3. Prepared `$1` `vars` on `jsonb_path_ops` (both selective and fallback).
  ASSERT_TRUE(
      s.Parse("p_vars",
              "SELECT id FROM ev "
              "WHERE jsonb_path_exists(doc, '$.meta ? (@.tag == $t)', $1) "
              "ORDER BY id",
              {})
          .ok());
  {
    ASSERT_TRUE(s.BindText("pv1", "p_vars",
                           {std::optional<std::string>("{\"t\":\"needle\"}")})
                    .ok());
    auto ex = s.ExecutePortal("pv1", 0);
    ASSERT_TRUE(ex.ok()) << ex.status().message();
    ASSERT_EQ(ex.value().rows.size(), 1u);
    EXPECT_EQ(ex.value().rows[0][0].GetInt4(), 151);
  }
  ASSERT_TRUE(s.CloseStatement("p_vars").ok());

  // 4. Prepared `$1` `path` with runtime `FULL_SCAN_REQUIRED` fallback (`'$'`).
  ASSERT_TRUE(
      s.Parse("p_path", "SELECT count(*) FROM ev WHERE doc @? $1", {}).ok());
  {
    ASSERT_TRUE(
        s.BindText("pp1", "p_path", {std::optional<std::string>("$")}).ok());
    auto ex = s.ExecutePortal("pp1", 0);
    ASSERT_TRUE(ex.ok()) << ex.status().message();
    ASSERT_EQ(ex.value().rows.size(), 1u);
    EXPECT_EQ(ex.value().rows[0][0].GetInt8(), 151);
  }
  ASSERT_TRUE(s.CloseStatement("p_path").ok());
}

TEST_F(JsonPathGinCboTest, CboRareVsCommonCrossoverAndSerializableSsi) {
  Session s(db_.get());

  ExecOk(
      s,
      "CREATE TABLE events (id int PRIMARY KEY, doc jsonb);"
      "CREATE INDEX idx_events_gin ON events USING gin (doc jsonb_path_ops);");

  // 500 rows: 495 common, 5 rare.
  for (int batch = 0; batch < 5; ++batch) {
    std::string ins = "INSERT INTO events VALUES ";
    for (int i = 1; i <= 100; ++i) {
      const int id = batch * 100 + i;
      if (i > 1) {
        ins += ",";
      }
      const char* st = (id <= 5) ? "rare" : "common";
      ins += "(" + std::to_string(id) + ", '{\"status\":\"" + st + "\"}')";
    }
    ExecOk(s, ins);
  }
  ExecOk(s, "ANALYZE events;");

  // Rare (`1%`): CBO chooses `GinIndexScan` for both `@@` and `jsonb_path_match`.
  {
    const std::string p1 = ExplainText(
        s, "SELECT id FROM events WHERE doc @@ '$.status == \"rare\"'");
    EXPECT_NE(p1.find("GinIndexScan"), std::string::npos) << p1;

    const std::string p2 =
        ExplainText(s,
                    "SELECT id FROM events "
                    "WHERE jsonb_path_match(doc, '$.status == \"rare\"')");
    EXPECT_NE(p2.find("GinIndexScan"), std::string::npos) << p2;
  }

  // Common (`99%`): CBO chooses `SeqScan` for both `@@` and `jsonb_path_match`.
  {
    const std::string p1 = ExplainText(
        s, "SELECT id FROM events WHERE doc @@ '$.status == \"common\"'");
    EXPECT_NE(p1.find("SeqScan"), std::string::npos) << p1;
    EXPECT_EQ(p1.find("GinIndexScan"), std::string::npos) << p1;

    const std::string p2 =
        ExplainText(s,
                    "SELECT id FROM events "
                    "WHERE jsonb_path_match(doc, '$.status == \"common\"')");
    EXPECT_NE(p2.find("SeqScan"), std::string::npos) << p2;
    EXPECT_EQ(p2.find("GinIndexScan"), std::string::npos) << p2;
  }

  // SERIALIZABLE SSI rw-antidependency across two concurrent sessions using
  // JSONPath GIN scan on distinct keys (classic write-skew -> `40001`).
  Session s1(db_.get());
  Session s2(db_.get());
  ExecOk(s1, "BEGIN ISOLATION LEVEL SERIALIZABLE;");
  ExecOk(s2, "BEGIN ISOLATION LEVEL SERIALIZABLE;");

  auto r1 = ExecOk(
      s1, "SELECT id FROM events WHERE doc @@ '$.status == \"s1_only\"'");
  EXPECT_TRUE(r1.rows.empty());
  auto r2 = ExecOk(
      s2, "SELECT id FROM events WHERE doc @@ '$.status == \"s2_only\"'");
  EXPECT_TRUE(r2.rows.empty());

  ExecOk(s1, "INSERT INTO events VALUES (9001, '{\"status\":\"s2_only\"}');");
  ExecOk(s2, "INSERT INTO events VALUES (9002, '{\"status\":\"s1_only\"}');");

  auto c1 = s1.Execute("COMMIT;");
  auto c2 = s2.Execute("COMMIT;");
  const bool one_aborted_ssi =
      (!c1.ok() &&
       c1.status().sql_state() == SqlState::SERIALIZATION_FAILURE) ||
      (!c2.ok() && c2.status().sql_state() == SqlState::SERIALIZATION_FAILURE);
  EXPECT_TRUE(one_aborted_ssi)
      << "Expected SSI 40001 on write skew; c1="
      << (c1.ok() ? "OK" : c1.status().message())
      << " c2=" << (c2.ok() ? "OK" : c2.status().message());
}

TEST_F(JsonPathGinCboTest, StrictArrayFilterAndHardErrorParityOnGinIndex) {
  Session s(db_.get());

  ExecOk(s,
         "CREATE TABLE docs (id int PRIMARY KEY, doc jsonb);"
         "CREATE INDEX idx_docs_gin ON docs USING gin (doc);");

  std::string ins =
      "INSERT INTO docs VALUES (1, '{\"a\": [\"x\"]}'), (2, '{}')";
  for (int i = 3; i <= 150; ++i) {
    ins += ", (" + std::to_string(i) + ", '{\"other\": " + std::to_string(i) +
           "}')";
  }
  ins += ";";
  ExecOk(s, ins);
  ExecOk(s, "ANALYZE docs;");

  // C3: `strict $.a[*] ? (@ == "x")` must return row 1 via `jsonb_ops` GIN.
  {
    const std::string plan = ExplainText(
        s, R"(SELECT id FROM docs WHERE doc @? 'strict $.a[*] ? (@ == "x")')");
    EXPECT_NE(plan.find("GinIndexScan"), std::string::npos) << plan;

    auto r = ExecOk(
        s, R"(SELECT id FROM docs WHERE doc @? 'strict $.a[*] ? (@ == "x")')");
    ASSERT_EQ(r.rows.size(), 1u);
    EXPECT_EQ(r.rows[0][0].GetInt4(), 1);
  }

  // I1.1: Missing `$var` raises `22023` even when `silent = true` (falls back
  // from GIN to SeqScan so `{}` is not pruned before raising `22023`).
  {
    const std::string sql =
        "SELECT id FROM docs "
        "WHERE jsonb_path_match(doc, '$.a == $missing', '{}'::jsonb, true)";
    const std::string plan = ExplainText(s, sql);
    EXPECT_EQ(plan.find("GinIndexScan"), std::string::npos) << plan;
    auto err = s.Execute(sql);
    ASSERT_FALSE(err.ok());
    EXPECT_EQ(err.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE);
  }

  // I1.2: Argument-evaluation fault parity (`1/0` in `vars` when `path` is NULL).
  {
    const std::string sql =
        "SELECT id FROM docs "
        "WHERE jsonb_path_exists(doc, NULL::jsonpath, "
        "                        (1 / 0)::text::jsonb, false)";
    auto err = s.Execute(sql);
    ASSERT_FALSE(err.ok());
    EXPECT_EQ(err.status().sql_state(), SqlState::DIVISION_BY_ZERO);
  }
}

TEST_F(JsonPathGinCboTest, JsonExistsGinPushdownPassingCboAndSafetyGuards) {
  Session s(db_.get());

  ExecOk(s, "CREATE TABLE docs (id int PRIMARY KEY, doc jsonb);");

  // 200 background rows + 2 rare rows + 1 NULL row.
  std::string ins = "INSERT INTO docs VALUES ";
  for (int i = 1; i <= 200; ++i) {
    if (i > 1) {
      ins += ",";
    }
    ins +=
        "(" + std::to_string(i) +
        ", '{\"kind\":\"bg\",\"tags\":[\"common\"],\"n\":" + std::to_string(i) +
        "}')";
  }
  ins +=
      ",(201, '{\"kind\":\"rare\",\"tags\":[\"vip\",\"cpp\"],\"n\":999}')"
      ",(202, '{\"kind\":\"rare\",\"tags\":[\"rust\"],\"n\":1000}')"
      ",(203, NULL);";
  ExecOk(s, ins);

  // 1. Test both `jsonb_ops` and `jsonb_path_ops` GIN opclasses.
  for (const char* opclass : {"jsonb_ops", "jsonb_path_ops"}) {
    ExecOk(s, "DROP INDEX IF EXISTS idx_docs_gin;");
    ExecOk(s, std::string("CREATE INDEX idx_docs_gin ON docs USING GIN (doc ") +
                  opclass + ") WHERE doc IS NOT NULL;");
    ExecOk(s, "ANALYZE docs;");

    // Basic literal `JSON_EXISTS` pushes down to partial GIN index (via strict
    // `doc IS NOT NULL` implication) with exact differential parity.
    AssertGinParity(
        s,
        R"(SELECT id FROM docs WHERE JSON_EXISTS(doc, '$.tags[*] ? (@ == "vip")'))",
        /*expect_gin=*/true);

    // `JSON_EXISTS` with static `PASSING` pushes down to GIN.
    AssertGinParity(
        s,
        R"(SELECT id FROM docs WHERE JSON_EXISTS(doc, '$.tags[*] ? (@ == $t)' PASSING 'vip' AS t))",
        /*expect_gin=*/true);

    // CBO selectivity crossover: rare value uses GIN, ubiquitous background
    // value (>95% rows) stays on SeqScan.
    {
      const std::string rare_plan = ExplainText(
          s,
          R"(SELECT id FROM docs WHERE JSON_EXISTS(doc, '$.kind ? (@ == "rare")'))");
      EXPECT_NE(rare_plan.find("GinIndexScan"), std::string::npos)
          << "opclass=" << opclass << "\n"
          << rare_plan;

      const std::string common_plan = ExplainText(
          s,
          R"(SELECT id FROM docs WHERE JSON_EXISTS(doc, '$.kind ? (@ == "bg")'))");
      EXPECT_EQ(common_plan.find("GinIndexScan"), std::string::npos)
          << "opclass=" << opclass << "\n"
          << common_plan;
    }

    // Soundness guard: `TRUE ON ERROR` MUST NOT prune rows via GIN.
    {
      const std::string sql =
          "SELECT id FROM docs WHERE JSON_EXISTS(doc, 'strict $.missing' TRUE "
          "ON ERROR)";
      const std::string plan = ExplainText(s, sql);
      EXPECT_EQ(plan.find("GinIndexScan"), std::string::npos) << plan;
      AssertGinParity(s, sql, /*expect_gin=*/false);
      EXPECT_EQ(CollectIds(s, sql).size(), 202u);
    }

    // Error-parity guard: `strict` + `ERROR ON ERROR` raises `2203A`.
    {
      const std::string sql =
          "SELECT id FROM docs WHERE JSON_EXISTS(doc, 'strict $.missing' ERROR "
          "ON ERROR)";
      const std::string plan = ExplainText(s, sql);
      EXPECT_EQ(plan.find("GinIndexScan"), std::string::npos) << plan;
      auto err = s.Execute(sql);
      ASSERT_FALSE(err.ok());
      EXPECT_EQ(err.status().sql_state(), SqlState::SQL_JSON_MEMBER_NOT_FOUND);
    }

    // Prepared `$1` `PASSING` parameter pushdown.
    {
      ASSERT_TRUE(s.Parse("p_je_gin",
                          "SELECT id FROM docs "
                          "WHERE JSON_EXISTS(doc, '$.tags[*] ? (@ == $t)' "
                          "PASSING $1 AS t) "
                          "ORDER BY id",
                          {25u /* TEXT */})
                      .ok());
      ASSERT_TRUE(s.BindText("port_je_gin", "p_je_gin",
                             {std::optional<std::string>("vip")})
                      .ok());
      auto ex = s.ExecutePortal("port_je_gin", 0);
      ASSERT_TRUE(ex.ok()) << ex.status().message();
      ASSERT_EQ(ex.value().rows.size(), 1u);
      EXPECT_EQ(ex.value().rows[0][0].GetInt4(), 201);
      ASSERT_TRUE(s.CloseStatement("p_je_gin").ok());
    }
  }
}

}  // namespace
}  // namespace rocksql
