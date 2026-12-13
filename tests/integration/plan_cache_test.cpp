// =============================================================================
// tests/integration/plan_cache_test.cpp
// =============================================================================
//
// embedded integration test suite verifying:
//   1. `plan_cache_mode` GUC (`SET [SESSION | LOCAL]`, `RESET [ALL]`, `SHOW`,
//      case-insensitivity, invalid `22023`, transactional & savepoint rollback).
//   2. `PreparedStatement` adaptive Generic / Custom Plan selection:
//      - 0-parameter immediate Generic Plan caching
//      - 5-custom warmup -> 6th-run Generic Plan adoption on PK lookups
//      - Cost-based rejection on prefix `LIKE $1` (keeping Custom Plan `IndexScan`
//        when Generic Plan `SeqScan` is strictly more expensive)
//      - `EXPLAIN` parameter substitution strictly under `force_custom_plan`
//        (preserving `$1` placeholders under `auto` and `force_generic_plan`)
//   3. Exact cache invalidation & bypass guarantees:
//      - Committed DDL (`ddl_epoch_`) invalidation including `DROP TABLE` -> `42P01`
//      - Per-table `ANALYZE` invalidation (including constant-folded warmup
//        branches, while sparing statements on unrelated tables)
//      - `SET [LOCAL] search_path` invalidation
//      - Active transaction DDL overlay (`HasActiveTxnOverlay`) bypass
//      - `REPEATABLE READ` snapshot `max_index_created_commit_ts` bypass without
//        cache poisoning
//      - `SERIAL` / `IDENTITY` cached DML `post_bind_seq_mdl_targets` safety
//      - `Portal` AST + `PlanCacheState` snapshotting (zero aliasing after
//        `CloseStatement` or unnamed statement overwrite)
//      - `NULL` parameters, `NUMERIC` rescaling, and subquery param substitution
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

#include "common/base/status.hpp"
#include "server/database.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

class PlanCacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
    const auto* info =
        ::testing::UnitTest::GetInstance()->current_test_info();
    const auto nonce =
        std::chrono::steady_clock::now().time_since_epoch().count();
    db_dir_ = std::filesystem::temp_directory_path() /
              ("rocksql_p23_cache_" + std::string(info->name()) + "_" +
               std::to_string(nonce));
    std::filesystem::remove_all(db_dir_);
    OpenDb();
  }

  void TearDown() override {
    db_.reset();
    std::error_code ec;
    std::filesystem::remove_all(db_dir_, ec);
  }

  void OpenDb() {
    db_.reset();
    DbConfig cfg;
    cfg.data_dir = db_dir_.string();
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db_ = std::move(res).value();
  }

  std::unique_ptr<Session> MakeSession() { return db_->CreateSession(); }

  QueryResult ExecOk(Session& sess, std::string_view sql) {
    auto res = sess.Execute(sql);
    EXPECT_TRUE(res.ok()) << "SQL failed: " << sql << "\n  error: "
                          << res.status().message();
    if (!res.ok() || res.value().empty()) {
      return QueryResult{};
    }
    return std::move(res.value().back());
  }

  void ExpectError(Session& sess, std::string_view sql, SqlState expected) {
    auto res = sess.Execute(sql);
    ASSERT_FALSE(res.ok()) << "Expected error for SQL: " << sql;
    EXPECT_EQ(res.status().sql_state(), expected)
        << "SQL: " << sql << "\n  actual: " << res.status().message();
  }

  PortalExecuteResult RunPrepared(
      Session& sess, const std::string& stmt_name,
      const std::vector<std::optional<std::string>>& params = {},
      const std::string& portal_name = "") {
    Status bind_st = sess.BindText(portal_name, stmt_name, params);
    EXPECT_TRUE(bind_st.ok()) << "Bind failed for " << stmt_name << ": "
                              << bind_st.message();
    if (!bind_st.ok()) {
      return PortalExecuteResult{};
    }

    auto exec_res = sess.ExecutePortal(portal_name, /*max_rows=*/0);
    EXPECT_TRUE(exec_res.ok()) << "ExecutePortal failed for " << stmt_name
                               << ": " << exec_res.status().message();
    if (!exec_res.ok()) {
      return PortalExecuteResult{};
    }
    return std::move(exec_res).value();
  }

  std::string JoinExplainRows(const PortalExecuteResult& res) {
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
// 1. `plan_cache_mode` GUC Lifecycle, Validation & Savepoint Rollback
// =============================================================================

TEST_F(PlanCacheTest, PlanCacheModeGucAndSavepoints) {
  auto sess = MakeSession();

  // Default value is `auto`.
  auto show_def = ExecOk(*sess, "SHOW plan_cache_mode");
  ASSERT_EQ(show_def.rows.size(), 1u);
  EXPECT_EQ(show_def.rows[0][0].GetText(), "auto");

  // Case-insensitive valid values and `RESET`.
  ExecOk(*sess, "SET plan_cache_mode = FORCE_GENERIC_PLAN");
  EXPECT_EQ(ExecOk(*sess, "SHOW plan_cache_mode").rows[0][0].GetText(),
            "force_generic_plan");

  ExecOk(*sess, "SET plan_cache_mode = 'Force_Custom_Plan'");
  EXPECT_EQ(ExecOk(*sess, "SHOW plan_cache_mode").rows[0][0].GetText(),
            "force_custom_plan");

  ExecOk(*sess, "RESET plan_cache_mode");
  EXPECT_EQ(ExecOk(*sess, "SHOW plan_cache_mode").rows[0][0].GetText(), "auto");

  // Invalid value raises `22023` (`INVALID_PARAMETER_VALUE`).
  ExpectError(*sess, "SET plan_cache_mode = 'not_a_mode'",
              SqlState::INVALID_PARAMETER_VALUE);
  EXPECT_EQ(ExecOk(*sess, "SHOW plan_cache_mode").rows[0][0].GetText(), "auto");

  // Transactional `SET`, `SET LOCAL`, `SAVEPOINT`, `ROLLBACK TO`, and `COMMIT`.
  ExecOk(*sess, "BEGIN");
  ExecOk(*sess, "SET plan_cache_mode = force_generic_plan");
  ExecOk(*sess, "SAVEPOINT sp1");
  ExecOk(*sess, "SET LOCAL plan_cache_mode = force_custom_plan");
  EXPECT_EQ(ExecOk(*sess, "SHOW plan_cache_mode").rows[0][0].GetText(),
            "force_custom_plan");

  ExecOk(*sess, "ROLLBACK TO SAVEPOINT sp1");
  EXPECT_EQ(ExecOk(*sess, "SHOW plan_cache_mode").rows[0][0].GetText(),
            "force_generic_plan");

  ExecOk(*sess, "SET LOCAL plan_cache_mode = force_custom_plan");
  ExecOk(*sess, "COMMIT");

  // `SET` survives `COMMIT` while `SET LOCAL` reverts to the committed `SET`.
  EXPECT_EQ(ExecOk(*sess, "SHOW plan_cache_mode").rows[0][0].GetText(),
            "force_generic_plan");

  // `RESET ALL` restores default `auto`.
  ExecOk(*sess, "RESET ALL");
  EXPECT_EQ(ExecOk(*sess, "SHOW plan_cache_mode").rows[0][0].GetText(), "auto");

  // `ROLLBACK` discards transactional `SET` changes.
  ExecOk(*sess, "BEGIN");
  ExecOk(*sess, "SET plan_cache_mode = force_custom_plan");
  ExecOk(*sess, "ROLLBACK");
  EXPECT_EQ(ExecOk(*sess, "SHOW plan_cache_mode").rows[0][0].GetText(), "auto");

  sess.reset();
}

// =============================================================================
// 2. Adaptive Warmup, Generic Adoption, Cost Rejection & `EXPLAIN` Interaction
// =============================================================================

TEST_F(PlanCacheTest, AutoWarmupGenericAdoptionAndCostRejection) {
  auto sess = MakeSession();

  ExecOk(*sess,
         "CREATE TABLE items ("
         "  id INT PRIMARY KEY,"
         "  tag TEXT NOT NULL,"
         "  payload INT NOT NULL"
         ")");
  ExecOk(*sess, "CREATE INDEX idx_items_tag ON items (tag)");

  // Insert 400 rows with distinct prefix buckets (using `-`, not LIKE wildcard
  // `_`) so prefix `LIKE 'pfx-1001%'` is genuinely 1/400 selective via
  // `IndexScan` while generic `LIKE $1` falls back to `SeqScan`.
  ExecOk(*sess,
         "INSERT INTO items "
         "SELECT g, 'pfx-' || (1000 + g)::text || '-row', g * 10 "
         "FROM generate_series(1, 400) AS g");
  ExecOk(*sess, "ANALYZE items");

  // --- (a) 0-parameter prepared statement caches immediately on run #1 ---
  ASSERT_TRUE(
      sess->Parse("zero_p", "SELECT COUNT(*) FROM items", {}).ok());
  auto z1 = RunPrepared(*sess, "zero_p");
  ASSERT_EQ(z1.rows.size(), 1u);
  EXPECT_EQ(z1.rows[0][0].GetInt8(), 400);

  auto z_stats1 = sess->GetPreparedStatementStats("zero_p");
  ASSERT_TRUE(z_stats1.has_value());
  EXPECT_EQ(z_stats1->custom_plan_executions, 0u);
  EXPECT_EQ(z_stats1->generic_plan_executions, 1u);
  EXPECT_TRUE(z_stats1->has_cached_generic_plan);

  auto z2 = RunPrepared(*sess, "zero_p");
  EXPECT_EQ(z2.rows[0][0].GetInt8(), 400);
  auto z_stats2 = sess->GetPreparedStatementStats("zero_p");
  ASSERT_TRUE(z_stats2.has_value());
  EXPECT_EQ(z_stats2->generic_plan_executions, 2u);

  // --- (b1) Parameterized unique-PK equality adopts Generic Plan on run #1 ---
  // (a full-PK equality predicate has an invariant point-lookup
  // plan regardless of parameter value, skipping the 5-run custom warmup.)
  ASSERT_TRUE(
      sess->Parse("pk_lookup", "SELECT payload FROM items WHERE id = $1", {})
          .ok());

  for (int i = 1; i <= 5; ++i) {
    auto res = RunPrepared(*sess, "pk_lookup", {std::to_string(i)});
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), i * 10);
  }

  auto pk_after_5 = sess->GetPreparedStatementStats("pk_lookup");
  ASSERT_TRUE(pk_after_5.has_value());
  EXPECT_EQ(pk_after_5->custom_plan_executions, 0u);
  EXPECT_EQ(pk_after_5->generic_plan_executions, 5u);
  EXPECT_TRUE(pk_after_5->has_cached_generic_plan);

  // --- (b2) Non-PK equality: 5 custom warmups -> 6th generic adoption ---
  ASSERT_TRUE(
      sess->Parse("nonpk_lookup", "SELECT id FROM items WHERE payload = $1", {})
          .ok());

  for (int i = 1; i <= 5; ++i) {
    auto res = RunPrepared(*sess, "nonpk_lookup", {std::to_string(i * 10)});
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), i);
  }

  auto nonpk_after_5 = sess->GetPreparedStatementStats("nonpk_lookup");
  ASSERT_TRUE(nonpk_after_5.has_value());
  EXPECT_EQ(nonpk_after_5->custom_plan_executions, 5u);
  EXPECT_EQ(nonpk_after_5->generic_plan_executions, 0u);
  EXPECT_FALSE(nonpk_after_5->has_cached_generic_plan);

  // Runs 6..10 adopt and reuse the cached Generic Plan.
  for (int i = 6; i <= 10; ++i) {
    auto res = RunPrepared(*sess, "nonpk_lookup", {std::to_string(i * 10)});
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), i);
  }

  auto nonpk_after_10 = sess->GetPreparedStatementStats("nonpk_lookup");
  ASSERT_TRUE(nonpk_after_10.has_value());
  EXPECT_EQ(nonpk_after_10->custom_plan_executions, 5u);
  EXPECT_EQ(nonpk_after_10->generic_plan_executions, 5u);
  EXPECT_TRUE(nonpk_after_10->has_cached_generic_plan);
  EXPECT_LE(nonpk_after_10->cached_generic_cost,
            nonpk_after_10->avg_custom_cost + 1e-9);

  // --- (c) Prefix `LIKE $1`: Generic `SeqScan` rejected -> stays Custom ---
  ASSERT_TRUE(
      sess->Parse("like_q", "SELECT id FROM items WHERE tag LIKE $1", {}).ok());

  for (int i = 1; i <= 8; ++i) {
    std::string pat = "pfx-" + std::to_string(1000 + i) + "%";
    auto res = RunPrepared(*sess, "like_q", {pat});
    ASSERT_EQ(res.rows.size(), 1u);
    EXPECT_EQ(res.rows[0][0].GetInt4(), i);
  }

  auto like_stats = sess->GetPreparedStatementStats("like_q");
  ASSERT_TRUE(like_stats.has_value());
  EXPECT_EQ(like_stats->custom_plan_executions, 8u);
  EXPECT_EQ(like_stats->generic_plan_executions, 0u);
  EXPECT_TRUE(like_stats->has_cached_generic_plan);
  EXPECT_GT(like_stats->cached_generic_cost, like_stats->avg_custom_cost);

  // `force_generic_plan` overrides cost rejection and still returns exact rows.
  ExecOk(*sess, "SET plan_cache_mode = force_generic_plan");
  auto forced_gen = RunPrepared(*sess, "like_q", {"pfx-1009%"});
  ASSERT_EQ(forced_gen.rows.size(), 1u);
  EXPECT_EQ(forced_gen.rows[0][0].GetInt4(), 9);
  EXPECT_EQ(sess->GetPreparedStatementStats("like_q")->generic_plan_executions,
            1u);

  // --- (d) `EXPLAIN` substitutes params strictly under `force_custom_plan` ---
  ASSERT_TRUE(
      sess->Parse("exp_like",
                  "EXPLAIN SELECT id FROM items WHERE tag LIKE $1", {})
          .ok());

  // `force_generic_plan`: preserves `$1` and uses `SeqScan`.
  const std::string exp_gen =
      JoinExplainRows(RunPrepared(*sess, "exp_like", {"pfx-1001%"}));
  EXPECT_NE(exp_gen.find("SeqScan"), std::string::npos) << exp_gen;
  EXPECT_NE(exp_gen.find("$1"), std::string::npos) << exp_gen;

  // `auto`: preserves `$1` for backward compatibility.
  ExecOk(*sess, "SET plan_cache_mode = auto");
  const std::string exp_auto =
      JoinExplainRows(RunPrepared(*sess, "exp_like", {"pfx-1001%"}));
  EXPECT_NE(exp_auto.find("$1"), std::string::npos) << exp_auto;

  // `force_custom_plan`: substitutes `'pfx-1001%'` -> `IndexScan`!
  ExecOk(*sess, "SET plan_cache_mode = force_custom_plan");
  const std::string exp_cust =
      JoinExplainRows(RunPrepared(*sess, "exp_like", {"pfx-1001%"}));
  EXPECT_NE(exp_cust.find("IndexScan"), std::string::npos) << exp_cust;
  EXPECT_NE(exp_cust.find("idx_items_tag"), std::string::npos) << exp_cust;

  sess.reset();
}

// =============================================================================
// 3. Invalidation on DDL, `ANALYZE`, `search_path` & Active Txn Overlay Bypass
// =============================================================================

TEST_F(PlanCacheTest, InvalidationOnDdlAnalyzeSearchPathAndOverlayBypass) {
  auto sess = MakeSession();

  ExecOk(*sess, "CREATE TABLE t_main (id INT PRIMARY KEY, v INT)");
  ExecOk(*sess, "CREATE TABLE t_other (id INT PRIMARY KEY, v INT)");
  ExecOk(*sess,
         "INSERT INTO t_main SELECT g, g FROM generate_series(1, 50) AS g");
  ExecOk(*sess,
         "INSERT INTO t_other SELECT g, g FROM generate_series(1, 50) AS g");

  ExecOk(*sess, "SET plan_cache_mode = force_generic_plan");

  // Use non-PK predicates (`v = $1`) so these Generic Plans are stats-sensitive
  // (unlike PK `PointPlan` lookups, which are intentionally stats-immune).
  ASSERT_TRUE(
      sess->Parse("q_main", "SELECT id FROM t_main WHERE v = $1", {}).ok());
  ASSERT_TRUE(
      sess->Parse("q_other", "SELECT id FROM t_other WHERE v = $1", {}).ok());

  EXPECT_EQ(RunPrepared(*sess, "q_main", {"5"}).rows[0][0].GetInt4(), 5);
  EXPECT_EQ(RunPrepared(*sess, "q_other", {"5"}).rows[0][0].GetInt4(), 5);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_main")->cache_invalidations, 0u);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_other")->cache_invalidations,
            0u);

  // --- (a) `ANALYZE t_main` invalidates `q_main` ONLY, sparing `q_other` ---
  ExecOk(*sess, "ANALYZE t_main");
  EXPECT_EQ(RunPrepared(*sess, "q_main", {"6"}).rows[0][0].GetInt4(), 6);
  EXPECT_EQ(RunPrepared(*sess, "q_other", {"6"}).rows[0][0].GetInt4(), 6);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_main")->cache_invalidations, 1u);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_other")->cache_invalidations,
            0u);

  // --- (b) Constant-folded warmup branch still invalidates on `ANALYZE` ---
  ExecOk(*sess, "SET plan_cache_mode = auto");
  ASSERT_TRUE(
      sess->Parse("q_fold",
                  "SELECT id FROM t_main WHERE ($1 = 1 AND v = 1)", {})
          .ok());

  // Warm up with `$1 = 0` so constant folding collapses `WHERE FALSE`.
  auto folded_res = RunPrepared(*sess, "q_fold", {"0"});
  EXPECT_TRUE(folded_res.rows.empty());
  EXPECT_EQ(sess->GetPreparedStatementStats("q_fold")->cache_invalidations, 0u);

  // `ANALYZE t_main` must still invalidate the warmup tracker because
  // `CollectBoundStatementTables` inspected the pre-folding `BoundStatement`.
  ExecOk(*sess, "ANALYZE t_main");
  auto folded_res2 = RunPrepared(*sess, "q_fold", {"1"});
  ASSERT_EQ(folded_res2.rows.size(), 1u);
  EXPECT_EQ(folded_res2.rows[0][0].GetInt4(), 1);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_fold")->cache_invalidations, 1u);

  // --- (c) Committed DDL bumps `ddl_epoch_` and invalidates cached plans ---
  ExecOk(*sess, "SET plan_cache_mode = force_generic_plan");
  ExecOk(*sess, "CREATE INDEX idx_t_main_v ON t_main (v)");
  EXPECT_EQ(RunPrepared(*sess, "q_main", {"7"}).rows[0][0].GetInt4(), 7);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_main")->cache_invalidations, 2u);

  // --- (d) Active transaction catalog overlay bypasses cache cleanly ---
  const uint64_t inv_before_overlay =
      sess->GetPreparedStatementStats("q_main")->cache_invalidations;
  const uint64_t gen_before_overlay =
      sess->GetPreparedStatementStats("q_main")->generic_plan_executions;

  ExecOk(*sess, "BEGIN");
  ExecOk(*sess, "CREATE INDEX idx_uncommitted ON t_main (id, v)");
  auto in_overlay = RunPrepared(*sess, "q_main", {"8"});
  ASSERT_EQ(in_overlay.rows.size(), 1u);
  EXPECT_EQ(in_overlay.rows[0][0].GetInt4(), 8);
  // Persistent cache was neither invalidated nor mutated inside the overlay.
  EXPECT_EQ(sess->GetPreparedStatementStats("q_main")->cache_invalidations,
            inv_before_overlay);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_main")->generic_plan_executions,
            gen_before_overlay);
  ExecOk(*sess, "ROLLBACK");

  // After `ROLLBACK`, the pre-existing cached Generic Plan hits immediately.
  auto after_rb = RunPrepared(*sess, "q_main", {"9"});
  ASSERT_EQ(after_rb.rows.size(), 1u);
  EXPECT_EQ(after_rb.rows[0][0].GetInt4(), 9);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_main")->cache_invalidations,
            inv_before_overlay);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_main")->generic_plan_executions,
            gen_before_overlay + 1);

  // --- (e) `search_path` change invalidates & rebinds to the new schema ---
  ExecOk(*sess, "CREATE SCHEMA s1");
  ExecOk(*sess, "CREATE SCHEMA s2");
  ExecOk(*sess, "CREATE TABLE s1.cfg (id INT PRIMARY KEY, val TEXT)");
  ExecOk(*sess, "CREATE TABLE s2.cfg (id INT PRIMARY KEY, val TEXT)");
  ExecOk(*sess, "INSERT INTO s1.cfg VALUES (1, 'from_s1')");
  ExecOk(*sess, "INSERT INTO s2.cfg VALUES (1, 'from_s2')");

  ExecOk(*sess, "SET search_path = s1");
  ASSERT_TRUE(
      sess->Parse("q_cfg", "SELECT val FROM cfg WHERE id = $1", {}).ok());
  EXPECT_EQ(RunPrepared(*sess, "q_cfg", {"1"}).rows[0][0].GetText(), "from_s1");
  EXPECT_EQ(sess->GetPreparedStatementStats("q_cfg")->cache_invalidations, 0u);

  ExecOk(*sess, "SET search_path = s2");
  EXPECT_EQ(RunPrepared(*sess, "q_cfg", {"1"}).rows[0][0].GetText(), "from_s2");
  EXPECT_EQ(sess->GetPreparedStatementStats("q_cfg")->cache_invalidations, 1u);

  // --- (f) `DROP TABLE` invalidates and returns `42P01` cleanly ---
  ExecOk(*sess, "SET search_path = public");
  ExecOk(*sess, "DROP TABLE t_other");
  ASSERT_TRUE(sess->BindText("", "q_other", {"1"}).ok());
  auto drop_exec = sess->ExecutePortal("", 0);
  ASSERT_FALSE(drop_exec.ok());
  EXPECT_EQ(drop_exec.status().sql_state(), SqlState::UNDEFINED_TABLE);
  EXPECT_EQ(sess->GetPreparedStatementStats("q_other")->cache_invalidations,
            1u);

  sess.reset();
}

// =============================================================================
// 4. RR Snapshot Bypass, `SERIAL` Cached MDL, Portal Aliasing & Edge Cases
// =============================================================================

TEST_F(PlanCacheTest, RepeatableReadSnapshotBypassSerialMdlAndPortalAliasing) {
  auto sess_main = MakeSession();
  auto sess_ddl = MakeSession();

  ExecOk(*sess_main,
         "CREATE TABLE rr_t (id INT PRIMARY KEY, v INT NOT NULL)");
  ExecOk(*sess_main, "CREATE TABLE rr_pin (id INT PRIMARY KEY)");
  ExecOk(*sess_main, "INSERT INTO rr_pin VALUES (1)");
  ExecOk(*sess_main,
         "INSERT INTO rr_t SELECT g, g * 3 FROM generate_series(1, 200) AS g");
  ExecOk(*sess_main, "ANALYZE rr_t");

  // --- (a) `REPEATABLE READ` started before `CREATE INDEX` never poisons ---
  ExecOk(*sess_main, "SET plan_cache_mode = force_generic_plan");
  ExecOk(*sess_main, "BEGIN ISOLATION LEVEL REPEATABLE READ");
  // Pin `sess_main`'s snapshot `read_ts` on an unrelated table `rr_pin` so
  // `sess_main` holds zero MDL on `rr_t` while `sess_ddl` creates `idx_rr_v`.
  EXPECT_EQ(
      ExecOk(*sess_main, "SELECT COUNT(*) FROM rr_pin").rows[0][0].GetInt8(),
      1);

  // Concurrent DDL creates a secondary index with `created_commit_ts > read_ts`.
  ExecOk(*sess_ddl, "CREATE INDEX idx_rr_v ON rr_t (v)");

  // Preparing and running in `sess_main`'s older RR snapshot sees
  // `any_index_hidden_by_snapshot == true`, so it executes safely via SeqScan
  // WITHOUT persisting a degraded plan into `generic_plan`.
  ASSERT_TRUE(
      sess_main->Parse("rr_q", "SELECT id FROM rr_t WHERE v = $1", {}).ok());
  auto rr_old = RunPrepared(*sess_main, "rr_q", {"30"});
  ASSERT_EQ(rr_old.rows.size(), 1u);
  EXPECT_EQ(rr_old.rows[0][0].GetInt4(), 10);
  EXPECT_FALSE(
      sess_main->GetPreparedStatementStats("rr_q")->has_cached_generic_plan);

  ExecOk(*sess_main, "COMMIT");

  // Fresh transaction sees `idx_rr_v` and caches the indexed Generic Plan.
  auto rr_new = RunPrepared(*sess_main, "rr_q", {"60"});
  ASSERT_EQ(rr_new.rows.size(), 1u);
  EXPECT_EQ(rr_new.rows[0][0].GetInt4(), 20);
  EXPECT_TRUE(
      sess_main->GetPreparedStatementStats("rr_q")->has_cached_generic_plan);

  // --- (b) `SERIAL` / `IDENTITY` cached `INSERT` re-acquires sequence MDL ---
  ExecOk(*sess_main,
         "CREATE TABLE seq_items ("
         "  id SERIAL PRIMARY KEY,"
         "  label TEXT NOT NULL"
         ")");
  ASSERT_TRUE(
      sess_main
          ->Parse("ins_seq",
                  "INSERT INTO seq_items (label) VALUES ($1) RETURNING id", {})
          .ok());

  for (int i = 1; i <= 3; ++i) {
    auto ins_res = RunPrepared(*sess_main, "ins_seq", {"lbl_" + std::to_string(i)});
    ASSERT_EQ(ins_res.rows.size(), 1u);
    EXPECT_EQ(ins_res.rows[0][0].GetInt4(), i);
  }
  auto seq_stats = sess_main->GetPreparedStatementStats("ins_seq");
  ASSERT_TRUE(seq_stats.has_value());
  EXPECT_EQ(seq_stats->generic_plan_executions, 3u);
  EXPECT_TRUE(seq_stats->has_cached_generic_plan);

  // --- (c) Portal AST + PlanCacheState snapshotting (zero aliasing) ---
  ASSERT_TRUE(
      sess_main->Parse("alias_s", "SELECT id FROM rr_t WHERE id = $1", {})
          .ok());
  ASSERT_TRUE(sess_main->BindText("p_keep", "alias_s", {"7"}).ok());

  // Close and re-define `"alias_s"` with completely different SQL BEFORE
  // executing `"p_keep"`.
  ASSERT_TRUE(sess_main->CloseStatement("alias_s").ok());
  ASSERT_TRUE(sess_main->Parse("alias_s", "SELECT 999", {}).ok());

  auto p_keep_res = sess_main->ExecutePortal("p_keep", 0);
  ASSERT_TRUE(p_keep_res.ok()) << p_keep_res.status().message();
  ASSERT_EQ(p_keep_res.value().rows.size(), 1u);
  EXPECT_EQ(p_keep_res.value().rows[0][0].GetInt4(), 7);

  // Overwriting the unnamed statement `""` after binding `"p_unnamed"` also
  // executes strictly against the snapshotted AST.
  ASSERT_TRUE(
      sess_main->Parse("", "SELECT id FROM rr_t WHERE id = $1", {}).ok());
  ASSERT_TRUE(sess_main->BindText("p_unnamed", "", {"11"}).ok());
  ASSERT_TRUE(sess_main->Parse("", "SELECT 888", {}).ok());

  auto p_un_res = sess_main->ExecutePortal("p_unnamed", 0);
  ASSERT_TRUE(p_un_res.ok()) << p_un_res.status().message();
  ASSERT_EQ(p_un_res.value().rows.size(), 1u);
  EXPECT_EQ(p_un_res.value().rows[0][0].GetInt4(), 11);

  // --- (d) Custom-plan param substitution: NULLs, NUMERIC & Subqueries ---
  ExecOk(*sess_main, "SET plan_cache_mode = force_custom_plan");
  ExecOk(*sess_main,
         "CREATE TABLE num_t (id INT PRIMARY KEY, price NUMERIC(10, 2))");
  ExecOk(*sess_main, "INSERT INTO num_t VALUES (1, 12.50), (2, 25.00)");

  ASSERT_TRUE(
      sess_main
          ->Parse("sub_q",
                  "SELECT id FROM rr_t WHERE id IN ($1, $2) AND EXISTS ("
                  "  SELECT 1 FROM num_t WHERE num_t.id = rr_t.id "
                  "    AND num_t.price = $3"
                  ")",
                  {})
          .ok());

  // `$1 = NULL`, `$2 = 1`, `$3 = 12.5` (rescaled to `NUMERIC(10, 2)`).
  auto sub_res = RunPrepared(*sess_main, "sub_q", {std::nullopt, "1", "12.5"});
  ASSERT_EQ(sub_res.rows.size(), 1u);
  EXPECT_EQ(sub_res.rows[0][0].GetInt4(), 1);

  sess_ddl.reset();
  sess_main.reset();
}

}  // namespace
}  // namespace rocksql
