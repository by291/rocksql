// =============================================================================
// tests/integration/per_table_plan_cache_test.cpp
// =============================================================================
//
// Integration test suite verifying per-table versioned plan-cache validation,
// `PointPlan` & `PointDML` zero-warmup / stats-immune caching, `LIMIT $1`
// generic plan adoption, MVCC snapshot safety for newly created unique indexes,
// bounded per-session LRU plan-payload eviction, cached canonicalized MDL
// target reuse, `force_custom_plan`, and `EXPLAIN` compatibility.
// =============================================================================

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "parser/parser.hpp"
#include "server/database.hpp"
#include "server/plan_cache_manager.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class PerTablePlanCacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_per_table_pc_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::filesystem::remove_all(db_dir_);
    OpenDb();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(db_dir_, ec);
  }

  void OpenDb(const DbConfig* custom_cfg = nullptr) {
    db_.reset();
    DbConfig cfg;
    if (custom_cfg != nullptr) {
      cfg = *custom_cfg;
    }
    cfg.data_dir = db_dir_.string();
    cfg.sync_wal = false;
    cfg.gc_interval_ms = 0;
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  std::unique_ptr<Session> MakeSession() { return db_->CreateSession(); }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                          << "\n  error: " << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  PortalExecuteResult RunPrepared(
      Session& sess, const std::string& stmt_name,
      const std::vector<std::optional<std::string>>& params = {},
      uint32_t max_rows = 0, const std::string& portal_name = "") {
    Status bind_st = sess.BindText(portal_name, stmt_name, params);
    EXPECT_TRUE(bind_st.ok())
        << "Bind failed for " << stmt_name << ": " << bind_st.message();
    if (!bind_st.ok()) {
      return PortalExecuteResult{};
    }

    auto exec_res = sess.ExecutePortal(portal_name, max_rows);
    EXPECT_TRUE(exec_res.ok()) << "ExecutePortal failed for " << stmt_name
                               << ": " << exec_res.status().message();
    if (!exec_res.ok()) {
      return PortalExecuteResult{};
    }
    return std::move(exec_res).value();
  }

  std::string JoinExplainRows(const QueryResult& res) {
    std::string out;
    for (const auto& row : res.rows) {
      if (!row.empty() && !row[0].IsNull()) {
        out += row[0].GetText();
        out.push_back('\n');
      }
    }
    return out;
  }

  std::filesystem::path db_dir_;
  std::unique_ptr<Database> db_;
};

// =============================================================================
// 1. Unrelated DDL Never Invalidates OLTP Plans or Cached MDL
// =============================================================================

TEST_F(PerTablePlanCacheTest, UnrelatedTableDdlNeverInvalidatesOltpPlanOrMdl) {
  auto sess = MakeSession();

  ExecOk(*sess,
         "CREATE TABLE public.t_oltp ("
         "  id INT PRIMARY KEY,"
         "  v INT NOT NULL,"
         "  label TEXT"
         ")");
  ExecOk(*sess, "INSERT INTO public.t_oltp VALUES (1, 100, 'init')");

  ASSERT_TRUE(sess->Parse("oltp_sel",
                          "SELECT v, label FROM public.t_oltp WHERE id = $1",
                          {})
                  .ok());
  ASSERT_TRUE(
      sess->Parse(
              "oltp_ins",
              "INSERT INTO public.t_oltp (id, v, label) VALUES ($1, $2, $3)",
              {})
          .ok());
  ASSERT_TRUE(sess->Parse("oltp_upd",
                          "UPDATE public.t_oltp SET v = $2 WHERE id = $1", {})
                  .ok());
  ASSERT_TRUE(
      sess->Parse("oltp_del", "DELETE FROM public.t_oltp WHERE id = $1", {})
          .ok());

  // Execution #1 compiles & caches all 4 OLTP plans immediately (0 warmups)
  // and populates cached canonicalized MDL targets.
  auto s1 = RunPrepared(*sess, "oltp_sel", {"1"});
  ASSERT_EQ(s1.rows.size(), 1u);
  EXPECT_EQ(s1.rows[0][0].GetInt4(), 100);
  EXPECT_EQ(s1.rows[0][1].GetText(), "init");

  auto i1 = RunPrepared(*sess, "oltp_ins", {"2", "200", "two"});
  EXPECT_EQ(i1.command_tag, "INSERT 0 1");

  auto u1 = RunPrepared(*sess, "oltp_upd", {"2", "250"});
  EXPECT_EQ(u1.command_tag, "UPDATE 1");

  auto d1 = RunPrepared(*sess, "oltp_del", {"2"});
  EXPECT_EQ(d1.command_tag, "DELETE 1");

  ASSERT_EQ(sess->GetPreparedStatementStats("oltp_sel")->point_plan_executions,
            1u);

  // Execute unrelated OLAP staging DDL in the SAME `public` schema, bumping
  // global `Catalog::ddl_epoch()` multiple times.
  ExecOk(*sess,
         "CREATE TABLE public.staging_olap (k INT PRIMARY KEY, payload TEXT)");
  ExecOk(*sess, "ALTER TABLE public.staging_olap ADD COLUMN extra INT");
  ExecOk(*sess,
         "CREATE INDEX idx_staging_extra ON public.staging_olap (extra)");
  ExecOk(*sess, "DROP TABLE public.staging_olap");

  // Re-execute all 4 OLTP statements: zero invalidations, cached generic plans
  // and cached MDL targets survive intact!
  auto s2 = RunPrepared(*sess, "oltp_sel", {"1"});
  ASSERT_EQ(s2.rows.size(), 1u);
  EXPECT_EQ(s2.rows[0][0].GetInt4(), 100);

  auto i2 = RunPrepared(*sess, "oltp_ins", {"3", "300", "three"});
  EXPECT_EQ(i2.command_tag, "INSERT 0 1");

  auto u2 = RunPrepared(*sess, "oltp_upd", {"3", "350"});
  EXPECT_EQ(u2.command_tag, "UPDATE 1");

  auto d2 = RunPrepared(*sess, "oltp_del", {"3"});
  EXPECT_EQ(d2.command_tag, "DELETE 1");

  for (const char* name : {"oltp_sel", "oltp_ins", "oltp_upd", "oltp_del"}) {
    auto st = sess->GetPreparedStatementStats(name);
    ASSERT_TRUE(st.has_value()) << name;
    EXPECT_EQ(st->cache_invalidations, 0u) << name;
    EXPECT_EQ(st->custom_plan_executions, 0u) << name;
    EXPECT_EQ(st->generic_plan_executions, 2u) << name;
    EXPECT_TRUE(st->has_cached_generic_plan) << name;
    EXPECT_GE(st->mdl_cache_hits, 1u) << name;
  }

  EXPECT_EQ(sess->GetPreparedStatementStats("oltp_sel")->point_plan_executions,
            2u);
}

// =============================================================================
// 2. Target Table DDL, View DDL & Unqualified Name Shadowing Invalidate
// =============================================================================

TEST_F(PerTablePlanCacheTest,
       TargetTableDdlAndUnqualifiedNameShadowingInvalidateImmediately) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE TABLE t_oltp (id INT PRIMARY KEY, v INT NOT NULL)");
  ExecOk(*sess, "INSERT INTO t_oltp VALUES (1, 10), (2, 20)");

  ASSERT_TRUE(
      sess->Parse("q_oltp", "SELECT v FROM t_oltp WHERE id = $1", {}).ok());
  EXPECT_EQ(RunPrepared(*sess, "q_oltp", {"1"}).rows[0][0].GetInt4(), 10);
  EXPECT_EQ(RunPrepared(*sess, "q_oltp", {"2"}).rows[0][0].GetInt4(), 20);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_oltp")->cache_invalidations, 0u);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_oltp")->mdl_cache_hits, 1u);

  // (a) `ALTER TABLE t_oltp` bumps `t_oltp`'s schema_epoch -> invalidates plan
  //     and cached MDL immediately.
  ExecOk(*sess, "ALTER TABLE t_oltp ADD COLUMN note TEXT");
  EXPECT_EQ(RunPrepared(*sess, "q_oltp", {"1"}).rows[0][0].GetInt4(), 10);
  auto st_after_alter = sess->GetPreparedStatementStats("q_oltp");
  ASSERT_TRUE(st_after_alter.has_value());
  EXPECT_EQ(st_after_alter->cache_invalidations, 1u);
  EXPECT_EQ(st_after_alter->mdl_cache_hits, 1u);  // Miss on MDL after DDL

  // Next execution reuses the refreshed cached MDL.
  EXPECT_EQ(RunPrepared(*sess, "q_oltp", {"2"}).rows[0][0].GetInt4(), 20);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_oltp")->mdl_cache_hits, 2u);

  // (b) `CREATE INDEX ON t_oltp` invalidates immediately as well.
  ExecOk(*sess, "CREATE INDEX idx_t_oltp_v ON t_oltp (v)");
  EXPECT_EQ(RunPrepared(*sess, "q_oltp", {"1"}).rows[0][0].GetInt4(), 10);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_oltp")->cache_invalidations, 2u);

  // (c) View DDL invalidates plans referencing that view while unrelated DDL
  //     does not.
  ExecOk(*sess, "CREATE VIEW v_oltp AS SELECT id, v FROM t_oltp");
  ExecOk(*sess, "SET plan_cache_mode = force_generic_plan");
  ASSERT_TRUE(
      sess->Parse("q_view", "SELECT v FROM v_oltp WHERE id = $1", {}).ok());
  EXPECT_EQ(RunPrepared(*sess, "q_view", {"1"}).rows[0][0].GetInt4(), 10);

  ExecOk(*sess, "CREATE TABLE unrelated_temp (k INT PRIMARY KEY)");
  EXPECT_EQ(RunPrepared(*sess, "q_view", {"2"}).rows[0][0].GetInt4(), 20);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_view")->cache_invalidations, 0u);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_view")->mdl_cache_hits, 1u);

  ExecOk(*sess,
         "CREATE OR REPLACE VIEW v_oltp AS SELECT id, v * 2 AS v FROM t_oltp");
  EXPECT_EQ(RunPrepared(*sess, "q_view", {"1"}).rows[0][0].GetInt4(), 20);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_view")->cache_invalidations, 1u);
  ExecOk(*sess, "RESET plan_cache_mode");

  // (d) Unqualified name shadowing in an earlier `search_path` schema
  //     invalidates both cached plan and cached MDL immediately.
  ExecOk(*sess, "CREATE SCHEMA s1");
  ExecOk(*sess, "CREATE TABLE public.items (id INT PRIMARY KEY, src TEXT)");
  ExecOk(*sess, "INSERT INTO public.items VALUES (1, 'from_public')");
  ExecOk(*sess, "SET search_path = s1, public");

  ASSERT_TRUE(
      sess->Parse("q_shadow", "SELECT src FROM items WHERE id = $1", {}).ok());
  EXPECT_EQ(RunPrepared(*sess, "q_shadow", {"1"}).rows[0][0].GetText(),
            "from_public");
  EXPECT_EQ(RunPrepared(*sess, "q_shadow", {"1"}).rows[0][0].GetText(),
            "from_public");
  EXPECT_EQ(sess->GetPreparedStatementStats("q_shadow")->cache_invalidations,
            0u);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_shadow")->mdl_cache_hits, 1u);

  // Creating `s1.items` shadows `public.items` under `search_path = s1, public`.
  ExecOk(*sess, "CREATE TABLE s1.items (id INT PRIMARY KEY, src TEXT)");
  ExecOk(*sess, "INSERT INTO s1.items VALUES (1, 'from_s1')");

  auto shadowed_res = RunPrepared(*sess, "q_shadow", {"1"});
  ASSERT_EQ(shadowed_res.rows.size(), 1u);
  EXPECT_EQ(shadowed_res.rows[0][0].GetText(), "from_s1");

  auto st_shadow = sess->GetPreparedStatementStats("q_shadow");
  ASSERT_TRUE(st_shadow.has_value());
  EXPECT_EQ(st_shadow->cache_invalidations, 1u);
  EXPECT_EQ(st_shadow->mdl_cache_hits,
            1u);  // Miss on MDL -> re-locked s1.items
}

// =============================================================================
// 3. `INSERT VALUES` & Point Plans: 0 Custom Warmups & `ANALYZE`-Immune
// =============================================================================

TEST_F(PerTablePlanCacheTest, InsertValuesZeroWarmupAndStatsImmune) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE TABLE t_oltp (id INT PRIMARY KEY, v INT NOT NULL)");

  ASSERT_TRUE(
      sess->Parse("ins_val", "INSERT INTO t_oltp (id, v) VALUES ($1, $2)", {})
          .ok());
  ASSERT_TRUE(
      sess->Parse("pk_sel", "SELECT v FROM t_oltp WHERE id = $1", {}).ok());

  // Execution #1 caches immediately (`custom_plan_executions == 0`).
  auto r1 = RunPrepared(*sess, "ins_val", {"1", "10"});
  EXPECT_EQ(r1.command_tag, "INSERT 0 1");

  auto st1 = sess->GetPreparedStatementStats("ins_val");
  ASSERT_TRUE(st1.has_value());
  EXPECT_EQ(st1->custom_plan_executions, 0u);
  EXPECT_EQ(st1->generic_plan_executions, 1u);
  EXPECT_TRUE(st1->has_cached_generic_plan);

  auto sel1 = RunPrepared(*sess, "pk_sel", {"1"});
  ASSERT_EQ(sel1.rows.size(), 1u);
  EXPECT_EQ(sel1.rows[0][0].GetInt4(), 10);
  EXPECT_EQ(sess->GetPreparedStatementStats("pk_sel")->point_plan_executions,
            1u);

  // `ANALYZE t_oltp` bumps stats_version, but neither `INSERT VALUES` nor
  // `PointPlan` invalidates!
  ExecOk(*sess, "ANALYZE t_oltp");

  auto r2 = RunPrepared(*sess, "ins_val", {"2", "20"});
  EXPECT_EQ(r2.command_tag, "INSERT 0 1");
  auto sel2 = RunPrepared(*sess, "pk_sel", {"2"});
  ASSERT_EQ(sel2.rows.size(), 1u);
  EXPECT_EQ(sel2.rows[0][0].GetInt4(), 20);

  auto st2 = sess->GetPreparedStatementStats("ins_val");
  ASSERT_TRUE(st2.has_value());
  EXPECT_EQ(st2->cache_invalidations, 0u);
  EXPECT_EQ(st2->custom_plan_executions, 0u);
  EXPECT_EQ(st2->generic_plan_executions, 2u);
  EXPECT_GE(st2->mdl_cache_hits, 1u);

  auto sel_st2 = sess->GetPreparedStatementStats("pk_sel");
  ASSERT_TRUE(sel_st2.has_value());
  EXPECT_EQ(sel_st2->cache_invalidations, 0u);
  EXPECT_EQ(sel_st2->point_plan_executions, 2u);
}

// =============================================================================
// 4. Parameterized `LIMIT $1` Adopts Generic Plan After Warmup
// =============================================================================

TEST_F(PerTablePlanCacheTest, ParameterizedLimitAdoptsGenericPlan) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE TABLE t_big (id INT PRIMARY KEY, v INT NOT NULL)");
  ExecOk(
      *sess,
      "INSERT INTO t_big SELECT g, g * 5 FROM generate_series(1, 1000) AS g");
  ExecOk(*sess, "ANALYZE t_big");

  ASSERT_TRUE(
      sess->Parse("q_lim", "SELECT id, v FROM t_big ORDER BY id LIMIT $1", {})
          .ok());

  for (int run = 1; run <= 8; ++run) {
    auto res = RunPrepared(*sess, "q_lim", {"10"});
    ASSERT_EQ(res.rows.size(), 10u);
    EXPECT_EQ(res.rows.front()[0].GetInt4(), 1);
    EXPECT_EQ(res.rows.back()[0].GetInt4(), 10);
  }

  auto st = sess->GetPreparedStatementStats("q_lim");
  ASSERT_TRUE(st.has_value());
  EXPECT_TRUE(st->has_cached_generic_plan);
  EXPECT_EQ(st->custom_plan_executions, 5u);
  EXPECT_EQ(st->generic_plan_executions, 3u);
  EXPECT_GE(st->mdl_cache_hits, 7u);
}

// =============================================================================
// 5. Older RR Snapshot Does Not Reuse or Poison New Unique-Index `PointPlan`
// =============================================================================

TEST_F(PerTablePlanCacheTest,
       OldSnapshotDoesNotReuseOrPoisonNewUniqueIndexPointPlan) {
  auto sess_main = MakeSession();
  auto sess_ddl = MakeSession();

  ExecOk(*sess_main,
         "CREATE TABLE t_uq (id INT PRIMARY KEY, code INT NOT NULL, val TEXT)");
  ExecOk(*sess_main, "CREATE TABLE t_pin (id INT PRIMARY KEY)");
  ExecOk(*sess_main, "INSERT INTO t_pin VALUES (1)");
  ExecOk(*sess_main,
         "INSERT INTO t_uq SELECT g, g * 100, 'v_' || g::TEXT "
         "FROM generate_series(1, 50) AS g");

  // Pin `sess_main`'s `REPEATABLE READ` snapshot BEFORE `idx_t_uq_code` exists.
  ExecOk(*sess_main, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  EXPECT_EQ(
      ExecOk(*sess_main, "SELECT COUNT(*) FROM t_pin").rows[0][0].GetInt8(), 1);

  // Concurrent session creates a new unique secondary index (`created_commit_ts
  // > sess_main.read_ts`).
  ExecOk(*sess_ddl, "CREATE UNIQUE INDEX idx_t_uq_code ON t_uq (code)");

  // Preparing & executing inside `sess_main`'s older RR snapshot must succeed
  // via fallback SeqScan without using `idx_t_uq_code` and WITHOUT persisting
  // a degraded plan into `generic_plan`.
  ASSERT_TRUE(
      sess_main->Parse("q_code", "SELECT val FROM t_uq WHERE code = $1", {})
          .ok());
  auto old_res = RunPrepared(*sess_main, "q_code", {"700"});
  ASSERT_EQ(old_res.rows.size(), 1u);
  EXPECT_EQ(old_res.rows[0][0].GetText(), "v_7");

  auto st_old = sess_main->GetPreparedStatementStats("q_code");
  ASSERT_TRUE(st_old.has_value());
  EXPECT_FALSE(st_old->has_cached_generic_plan);
  EXPECT_EQ(st_old->point_plan_executions, 0u);

  ExecOk(*sess_main, "COMMIT");

  // Fresh transaction (`read_ts >= idx_t_uq_code.created_commit_ts`) compiles
  // and caches the unique-index `PointPlan` on execution #1!
  auto new_res1 = RunPrepared(*sess_main, "q_code", {"1200"});
  ASSERT_EQ(new_res1.rows.size(), 1u);
  EXPECT_EQ(new_res1.rows[0][0].GetText(), "v_12");

  auto st_new1 = sess_main->GetPreparedStatementStats("q_code");
  ASSERT_TRUE(st_new1.has_value());
  EXPECT_TRUE(st_new1->has_cached_generic_plan);
  EXPECT_EQ(st_new1->point_plan_executions, 1u);
  EXPECT_EQ(st_new1->generic_plan_executions, 1u);

  // Execution #2 hits the cached `PointPlan` and cached MDL cleanly.
  auto new_res2 = RunPrepared(*sess_main, "q_code", {"2500"});
  ASSERT_EQ(new_res2.rows.size(), 1u);
  EXPECT_EQ(new_res2.rows[0][0].GetText(), "v_25");

  auto st_new2 = sess_main->GetPreparedStatementStats("q_code");
  ASSERT_TRUE(st_new2.has_value());
  EXPECT_EQ(st_new2->point_plan_executions, 2u);
  EXPECT_EQ(st_new2->generic_plan_executions, 2u);
  EXPECT_GE(st_new2->mdl_cache_hits, 1u);
}

// =============================================================================
// 6. Bounded Per-Session LRU Evicts Plan Payloads Without Breaking `EXECUTE`
// =============================================================================

TEST_F(PerTablePlanCacheTest,
       BoundedLruEvictsPlanPayloadsWithoutBreakingNamedStatements) {
  DbConfig cfg;
  cfg.max_cached_plans_per_session = 8;
  OpenDb(&cfg);

  auto sess = MakeSession();
  ExecOk(*sess, "CREATE TABLE t_lru (id INT PRIMARY KEY, v INT NOT NULL)");
  ExecOk(*sess,
         "INSERT INTO t_lru SELECT g, g * 11 FROM generate_series(1, 30) AS g");

  // Prepare & execute 20 distinct named statements (`s_0 .. s_19`).
  for (int i = 0; i < 20; ++i) {
    const std::string name = "s_" + std::to_string(i);
    ASSERT_TRUE(
        sess->Parse(name, "SELECT v FROM t_lru WHERE id = $1", {}).ok());
    auto res = RunPrepared(*sess, name, {std::to_string(i + 1)});
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), (i + 1) * 11);
    EXPECT_LE(sess->CachedPlanCount(), 8u);
  }

  EXPECT_EQ(sess->CachedPlanCount(), 8u);
  EXPECT_GT(sess->CachedPlanBytes(), 0u);

  // Oldest statement `s_0` had its compiled payload evicted while `s_19` stays
  // resident in the MRU window.
  auto st0_evicted = sess->GetPreparedStatementStats("s_0");
  ASSERT_TRUE(st0_evicted.has_value());
  EXPECT_FALSE(st0_evicted->has_cached_generic_plan);
  EXPECT_EQ(st0_evicted->generic_plan_executions, 1u);
  EXPECT_EQ(st0_evicted->cache_invalidations, 0u);

  auto st19 = sess->GetPreparedStatementStats("s_19");
  ASSERT_TRUE(st19.has_value());
  EXPECT_TRUE(st19->has_cached_generic_plan);

  // Re-executing `s_0` MUST NOT fail with `26000`; it recompiles cleanly,
  // preserves cumulative stats, and stays within the 8-plan LRU cap.
  auto rerun0 = RunPrepared(*sess, "s_0", {"5"});
  ASSERT_EQ(rerun0.rows.size(), 1u);
  EXPECT_EQ(rerun0.rows[0][0].GetInt4(), 55);
  EXPECT_LE(sess->CachedPlanCount(), 8u);

  auto st0_reloaded = sess->GetPreparedStatementStats("s_0");
  ASSERT_TRUE(st0_reloaded.has_value());
  EXPECT_TRUE(st0_reloaded->has_cached_generic_plan);
  EXPECT_EQ(st0_reloaded->generic_plan_executions, 2u);
  EXPECT_EQ(st0_reloaded->point_plan_executions, 2u);
}

// =============================================================================
// 7. `force_custom_plan`, `EXPLAIN` Compatibility & Portal `max_rows` Semantics
// =============================================================================

TEST_F(PerTablePlanCacheTest, ForceCustomPlanAndExplainCompatibility) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE TABLE t_exp (id INT PRIMARY KEY, v INT NOT NULL)");
  ExecOk(*sess, "INSERT INTO t_exp VALUES (1, 100), (2, 200), (3, 300)");

  // `SET plan_cache_mode = force_custom_plan` increments custom executions
  // without caching a generic plan, while still executing via `PointExecutor`.
  ExecOk(*sess, "SET plan_cache_mode = force_custom_plan");
  ASSERT_TRUE(
      sess->Parse("q_cust", "SELECT v FROM t_exp WHERE id = $1", {}).ok());

  for (int i = 1; i <= 3; ++i) {
    auto res =
        RunPrepared(*sess, "q_cust", {std::to_string(i)}, /*max_rows=*/1);
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), i * 100);
    EXPECT_FALSE(res.suspended);
    EXPECT_EQ(res.command_tag, "SELECT 1");
  }

  auto st = sess->GetPreparedStatementStats("q_cust");
  ASSERT_TRUE(st.has_value());
  EXPECT_EQ(st->custom_plan_executions, 3u);
  EXPECT_EQ(st->generic_plan_executions, 0u);
  EXPECT_FALSE(st->has_cached_generic_plan);
  EXPECT_EQ(st->point_plan_executions, 3u);

  // Re-executing an exhausted point portal returns 0 rows + preserved tag.
  auto rerun_exhausted = sess->ExecutePortal("", /*max_rows=*/0);
  ASSERT_TRUE(rerun_exhausted.ok()) << rerun_exhausted.status().message();
  EXPECT_TRUE(rerun_exhausted.value().rows.empty());
  EXPECT_FALSE(rerun_exhausted.value().suspended);
  EXPECT_EQ(rerun_exhausted.value().command_tag, "SELECT 1");

  // `EXPLAIN` & `EXPLAIN ANALYZE` on PK point `SELECT` still emit standard
  // `IndexScan` text (unchanged by `PointPlan` fast path).
  ExecOk(*sess, "RESET plan_cache_mode");
  const std::string exp_text = JoinExplainRows(
      ExecOk(*sess, "EXPLAIN SELECT v FROM t_exp WHERE id = 2"));
  EXPECT_NE(exp_text.find("IndexScan"), std::string::npos) << exp_text;
  EXPECT_NE(exp_text.find("t_exp"), std::string::npos) << exp_text;

  const std::string exp_an_text = JoinExplainRows(
      ExecOk(*sess, "EXPLAIN ANALYZE SELECT v FROM t_exp WHERE id = 2"));
  EXPECT_NE(exp_an_text.find("IndexScan"), std::string::npos) << exp_an_text;
  EXPECT_NE(exp_an_text.find("(actual rows=1"), std::string::npos)
      << exp_an_text;
  EXPECT_NE(exp_an_text.find("Execution Time:"), std::string::npos)
      << exp_an_text;

  // Simple Query PK point `SELECT` also returns exact results on both hit &
  // miss keys.
  auto simple_hit = ExecOk(*sess, "SELECT v FROM t_exp WHERE id = 2");
  ASSERT_EQ(simple_hit.rows.size(), 1u);
  EXPECT_EQ(simple_hit.rows[0][0].GetInt4(), 200);
  EXPECT_EQ(simple_hit.command_tag, "SELECT 1");

  auto simple_miss = ExecOk(*sess, "SELECT v FROM t_exp WHERE id = 999");
  EXPECT_TRUE(simple_miss.rows.empty());
  EXPECT_EQ(simple_miss.command_tag, "SELECT 0");
}

// =============================================================================
// 8. Defense-in-Depth: `TryBuildMdlDependencySet` Rejects Shadowed Mismatch
// =============================================================================

TEST_F(PerTablePlanCacheTest,
       TryBuildMdlDependencySetRejectsShadowedTargetMismatch) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE SCHEMA s1");
  ExecOk(*sess, "CREATE TABLE public.items (id INT PRIMARY KEY, v INT)");
  ExecOk(*sess, "CREATE TABLE s1.items (id INT PRIMARY KEY, v INT)");

  auto parsed_res = Parser::Parse("SELECT v FROM items WHERE id = $1");
  ASSERT_TRUE(parsed_res.ok()) << parsed_res.status().message();
  ASSERT_EQ(parsed_res.value().size(), 1u);
  const ast::Statement& stmt = *parsed_res.value()[0];

  // Under `search_path = (s1, public)`, unqualified `items` resolves to
  // `s1.items`. A stale `locked_targets` list covering only `public.items`
  // (as could arise if `s1.items` were created concurrently right after lock
  // acquisition) MUST be rejected by `TryBuildMdlDependencySet`.
  const std::vector<std::string> search_path = {"s1", "public"};
  const CatalogView cat_view =
      db_->catalog()->View(/*txn=*/nullptr, search_path);

  const std::vector<MdlLockTarget> mismatched_targets = {
      MdlLockTarget{LockResourceKind::RELATION, "public", "public",
                    RowLockMode::SHARE, MdlObjectDomain::SCHEMA},
      MdlLockTarget{LockResourceKind::RELATION, "public", "items",
                    RowLockMode::ACCESS_SHARE, MdlObjectDomain::TABLE},
  };
  EXPECT_FALSE(PlanCacheManager::TryBuildMdlDependencySet(
                   stmt, mismatched_targets, cat_view)
                   .has_value());

  // Conversely, when `locked_targets` locks `s1.items`, `TryBuildMdlDependencySet`
  // succeeds and records the `UnqualifiedNameDep` pointing to `s1.items`.
  const std::vector<MdlLockTarget> matched_targets = {
      MdlLockTarget{LockResourceKind::RELATION, "s1", "s1", RowLockMode::SHARE,
                    MdlObjectDomain::SCHEMA},
      MdlLockTarget{LockResourceKind::RELATION, "s1", "items",
                    RowLockMode::ACCESS_SHARE, MdlObjectDomain::TABLE},
  };
  auto matched_deps = PlanCacheManager::TryBuildMdlDependencySet(
      stmt, matched_targets, cat_view);
  ASSERT_TRUE(matched_deps.has_value());
  ASSERT_EQ(matched_deps->unqualified_names.size(), 1u);
  EXPECT_EQ(matched_deps->unqualified_names[0].rel_name, "items");
  EXPECT_EQ(matched_deps->unqualified_names[0].resolved_schema, "s1");
}

// =============================================================================
// 9. `::regtype` Casts & Unowned `DEFAULT nextval(...)` Sequence Invalidation
// =============================================================================

TEST_F(PerTablePlanCacheTest,
       RegtypeAndUnownedDefaultSequenceInvalidateOnTypeOrSequenceDdl) {
  auto sess = MakeSession();

  // (a) `'my_pair_t'::regtype` must invalidate on `DROP TYPE` / `CREATE TYPE`
  //     and never return a stale type OID.
  ExecOk(*sess, "CREATE TYPE my_pair_t AS (a INT, b TEXT)");
  ASSERT_TRUE(sess->Parse("q_regtype", "SELECT 'my_pair_t'::regtype", {}).ok());

  auto rt1 = RunPrepared(*sess, "q_regtype");
  ASSERT_EQ(rt1.rows.size(), 1u);
  const int64_t old_type_oid = rt1.rows[0][0].GetInt8();
  EXPECT_GT(old_type_oid, 0);

  auto rt2 = RunPrepared(*sess, "q_regtype");
  ASSERT_EQ(rt2.rows.size(), 1u);
  EXPECT_EQ(rt2.rows[0][0].GetInt8(), old_type_oid);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_regtype")->cache_invalidations,
            0u);

  ExecOk(*sess, "DROP TYPE my_pair_t");
  ExecOk(*sess, "CREATE TYPE my_pair_t AS (a INT, b TEXT, c INT)");

  auto rt3 = RunPrepared(*sess, "q_regtype");
  ASSERT_EQ(rt3.rows.size(), 1u);
  const int64_t new_type_oid = rt3.rows[0][0].GetInt8();
  EXPECT_NE(new_type_oid, old_type_oid);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_regtype")->cache_invalidations,
            1u);

  // (b) `INSERT VALUES` targeting a table with an unowned
  //     `DEFAULT nextval('unowned_seq')` must invalidate on `DROP/CREATE
  //     SEQUENCE` and observe the newly created sequence.
  ExecOk(*sess, "CREATE SEQUENCE unowned_seq START 100");
  ExecOk(*sess,
         "CREATE TABLE t_seq_def ("
         "  id BIGINT PRIMARY KEY DEFAULT nextval('unowned_seq'),"
         "  v INT NOT NULL"
         ")");

  ASSERT_TRUE(sess->Parse("ins_seq",
                          "INSERT INTO t_seq_def (v) VALUES ($1) RETURNING id",
                          {})
                  .ok());

  auto ins1 = RunPrepared(*sess, "ins_seq", {"10"});
  ASSERT_EQ(ins1.rows.size(), 1u);
  EXPECT_EQ(ins1.rows[0][0].GetInt8(), 100);

  auto ins2 = RunPrepared(*sess, "ins_seq", {"20"});
  ASSERT_EQ(ins2.rows.size(), 1u);
  EXPECT_EQ(ins2.rows[0][0].GetInt8(), 101);
  EXPECT_EQ(sess->GetPreparedStatementStats("ins_seq")->cache_invalidations,
            0u);

  ExecOk(*sess, "DROP SEQUENCE unowned_seq");
  ExecOk(*sess, "CREATE SEQUENCE unowned_seq START 500");

  auto ins3 = RunPrepared(*sess, "ins_seq", {"30"});
  ASSERT_EQ(ins3.rows.size(), 1u);
  EXPECT_EQ(ins3.rows[0][0].GetInt8(), 500);
  EXPECT_EQ(sess->GetPreparedStatementStats("ins_seq")->cache_invalidations,
            1u);
}

// =============================================================================
// 10. Concurrency: Rapid `CREATE/DROP TABLE s1.items` Never Poisons Cached MDL
// =============================================================================

TEST_F(PerTablePlanCacheTest,
       ConcurrentShadowTableCreateDropNeverPoisonsCachedMdl) {
  auto setup = MakeSession();
  ExecOk(*setup, "CREATE SCHEMA s1");
  ExecOk(*setup,
         "CREATE TABLE public.items (id INT PRIMARY KEY, src TEXT NOT NULL)");
  ExecOk(*setup, "INSERT INTO public.items VALUES (1, 'from_public')");

  constexpr int kNumReaders = 2;
  constexpr int kDdlCycles = 40;

  std::vector<std::unique_ptr<Session>> readers;
  readers.reserve(kNumReaders);
  for (int i = 0; i < kNumReaders; ++i) {
    auto sess = MakeSession();
    ExecOk(*sess, "SET search_path = s1, public");
    ASSERT_TRUE(
        sess->Parse("q_shadow", "SELECT src FROM items WHERE id = $1", {})
            .ok());

    // Warm up each reader so both `cached_stmt_mdl` and `generic_plan` start
    // populated pointing at `public.items`.
    auto warm = RunPrepared(*sess, "q_shadow", {"1"});
    ASSERT_EQ(warm.rows.size(), 1u);
    EXPECT_EQ(warm.rows[0][0].GetText(), "from_public");
    readers.push_back(std::move(sess));
  }

  auto ddl_sess = MakeSession();

  std::atomic<bool> stop{false};
  std::atomic<uint64_t> total_reads{0};
  std::atomic<uint64_t> reader_errors{0};
  std::atomic<uint64_t> ddl_errors{0};
  std::mutex err_mu;
  std::string first_error;
  auto record_error = [&](const std::string& msg) {
    std::lock_guard<std::mutex> lk(err_mu);
    if (first_error.empty()) {
      first_error = msg;
    }
  };

  std::vector<std::thread> reader_threads;
  reader_threads.reserve(kNumReaders);
  for (int i = 0; i < kNumReaders; ++i) {
    reader_threads.emplace_back([&, i]() {
      Session& sess = *readers[static_cast<size_t>(i)];
      while (!stop.load(std::memory_order_acquire)) {
        Status bind_st = sess.BindText("", "q_shadow", {"1"});
        if (!bind_st.ok()) {
          reader_errors.fetch_add(1, std::memory_order_relaxed);
          record_error("Bind failed: " + bind_st.message());
          break;
        }

        auto exec_res = sess.ExecutePortal("", /*max_rows=*/0);
        if (!exec_res.ok()) {
          reader_errors.fetch_add(1, std::memory_order_relaxed);
          record_error("ExecutePortal failed: " + exec_res.status().message());
          break;
        }

        // When `s1.items` commits right after this reader's autocommit snapshot
        // `read_ts` was taken (while this reader held MDL on `public.items`),
        // `s1.items` is legitimately visible with 0 rows at `read_ts`. Any
        // visible row must belong strictly to either `public.items` or
        // `s1.items`.
        const auto& rows = exec_res.value().rows;
        if (rows.size() > 1u) {
          reader_errors.fetch_add(1, std::memory_order_relaxed);
          record_error("Unexpected row count: " + std::to_string(rows.size()));
          break;
        }
        if (rows.size() == 1u) {
          if (rows[0].empty() || rows[0][0].IsNull()) {
            reader_errors.fetch_add(1, std::memory_order_relaxed);
            record_error("Unexpected null src value");
            break;
          }
          const std::string& src = rows[0][0].GetText();
          if (src != "from_public" && src != "from_s1") {
            reader_errors.fetch_add(1, std::memory_order_relaxed);
            record_error("Unexpected src value: " + src);
            break;
          }
        }
        total_reads.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }

  std::thread ddl_thread([&]() {
    auto run_ddl = [&](std::string_view sql) -> bool {
      auto res = ddl_sess->Execute(sql);
      if (!res.ok()) {
        ddl_errors.fetch_add(1, std::memory_order_relaxed);
        record_error("DDL failed (" + std::string(sql) +
                     "): " + res.status().message());
        return false;
      }
      return true;
    };

    for (int cycle = 0; cycle < kDdlCycles; ++cycle) {
      if (!run_ddl("BEGIN; "
                   "CREATE TABLE s1.items ("
                   "  id INT PRIMARY KEY, src TEXT NOT NULL"
                   "); "
                   "INSERT INTO s1.items VALUES (1, 'from_s1'); "
                   "COMMIT;")) {
        break;
      }
      std::this_thread::yield();

      if (!run_ddl("DROP TABLE s1.items")) {
        break;
      }
      std::this_thread::yield();
    }

    // Leave `s1.items` present in a deterministic settled state so post-join
    // verification catches any reader holding a stale `public.items` cache.
    (void)run_ddl(
        "BEGIN; "
        "CREATE TABLE s1.items ("
        "  id INT PRIMARY KEY, src TEXT NOT NULL"
        "); "
        "INSERT INTO s1.items VALUES (1, 'from_s1'); "
        "COMMIT;");
    stop.store(true, std::memory_order_release);
  });

  ddl_thread.join();
  for (std::thread& t : reader_threads) {
    t.join();
  }

  EXPECT_EQ(ddl_errors.load(), 0u) << first_error;
  EXPECT_EQ(reader_errors.load(), 0u) << first_error;
  EXPECT_GT(total_reads.load(), 0u);

  // Settled check 1: `s1.items` exists -> every reader must resolve `s1.items`
  // AND actually lock `s1.items` (blocking `DROP TABLE s1.items` with `55P03`)
  // even when hitting `cached_stmt_mdl`.
  ExecOk(*ddl_sess, "SET lock_timeout = '40ms'");
  for (auto& sess : readers) {
    for (int run = 0; run < 2; ++run) {
      auto res = RunPrepared(*sess, "q_shadow", {"1"});
      ASSERT_EQ(res.rows.size(), 1u);
      EXPECT_EQ(res.rows[0][0].GetText(), "from_s1");
    }

    ExecOk(*sess, "BEGIN");
    auto locked_res = RunPrepared(*sess, "q_shadow", {"1"});
    ASSERT_EQ(locked_res.rows.size(), 1u);
    EXPECT_EQ(locked_res.rows[0][0].GetText(), "from_s1");

    auto drop_blocked = ddl_sess->Execute("DROP TABLE s1.items");
    ASSERT_FALSE(drop_blocked.ok());
    EXPECT_EQ(drop_blocked.status().sql_state(), SqlState::LOCK_NOT_AVAILABLE);

    ExecOk(*sess, "COMMIT");
  }

  // Settled check 2: drop `s1.items` -> every reader must resolve
  // `public.items` and hold `ACCESS SHARE` on `public.items`.
  ExecOk(*ddl_sess, "RESET lock_timeout");
  ExecOk(*ddl_sess, "DROP TABLE s1.items");
  for (auto& sess : readers) {
    for (int run = 0; run < 2; ++run) {
      auto res = RunPrepared(*sess, "q_shadow", {"1"});
      ASSERT_EQ(res.rows.size(), 1u);
      EXPECT_EQ(res.rows[0][0].GetText(), "from_public");
    }
  }

  ExecOk(*ddl_sess, "SET lock_timeout = '40ms'");
  ExecOk(*readers[0], "BEGIN");
  auto pub_locked = RunPrepared(*readers[0], "q_shadow", {"1"});
  ASSERT_EQ(pub_locked.rows.size(), 1u);
  EXPECT_EQ(pub_locked.rows[0][0].GetText(), "from_public");

  auto drop_pub_blocked = ddl_sess->Execute("DROP TABLE public.items");
  ASSERT_FALSE(drop_pub_blocked.ok());
  EXPECT_EQ(drop_pub_blocked.status().sql_state(),
            SqlState::LOCK_NOT_AVAILABLE);

  ExecOk(*readers[0], "COMMIT");
}

// =============================================================================
// 11. `CachedParseBind` Invalidates on Recreated Unowned `::regclass` Sequence
// =============================================================================

TEST_F(PerTablePlanCacheTest,
       ParseBindInvalidatesOnRecreatedUnownedRegclassDefaultSequence) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE SEQUENCE unowned_regclass_seq START 100");
  ExecOk(*sess,
         "CREATE TABLE t_regclass_seq ("
         "  id BIGINT PRIMARY KEY DEFAULT "
         "    nextval('unowned_regclass_seq'::regclass),"
         "  v INT NOT NULL"
         ")");

  ASSERT_TRUE(
      sess->Parse("ins_regclass_seq",
                  "INSERT INTO t_regclass_seq (v) VALUES ($1) RETURNING id", {})
          .ok());

  // Drop and recreate the unowned sequence strictly between `Parse()` and
  // execution #1. `Session::Parse()` cached a `CachedParseBind` containing the
  // old sequence OID; `BuildPlanDependencySet` must mark
  // `require_exact_ddl_epoch = true` via `default_seq_refs` so execution #1
  // discards the stale `CachedParseBind`, re-binds cleanly, and returns `500`
  // instead of failing with `42P01`.
  ExecOk(*sess, "DROP SEQUENCE unowned_regclass_seq");
  ExecOk(*sess, "CREATE SEQUENCE unowned_regclass_seq START 500");

  auto ins1 = RunPrepared(*sess, "ins_regclass_seq", {"10"});
  ASSERT_EQ(ins1.rows.size(), 1u);
  EXPECT_EQ(ins1.rows[0][0].GetInt8(), 500);

  auto st1 = sess->GetPreparedStatementStats("ins_regclass_seq");
  ASSERT_TRUE(st1.has_value());
  EXPECT_EQ(st1->parse_bind_reuses, 0u);

  // Subsequent execution continues seamlessly on the recreated sequence.
  auto ins2 = RunPrepared(*sess, "ins_regclass_seq", {"20"});
  ASSERT_EQ(ins2.rows.size(), 1u);
  EXPECT_EQ(ins2.rows[0][0].GetInt8(), 501);
}

}  // namespace
}  // namespace rocksql
