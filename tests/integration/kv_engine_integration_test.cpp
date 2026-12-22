// =============================================================================
// tests/integration/kv_engine_integration_test.cpp — End-to-End KV Integration
// =============================================================================
//
// Verifies end-to-end integration of RockSQL's low-latency KV engine:
//   1. Hybrid SQL + KV queries (`LEFT JOIN` relational table with streaming
//      `rocksql_kv_scan(...)` and scalar `rocksql_kv_get(...)`).
//   2. Persistence & TTL survival across clean `Database` reopen.
//   3. `cf_kv` inclusion in `pg_catalog.rocksql_storage_stats` &
//      `pg_catalog.rocksql_kv_stats`.
//   4. Concurrent multi-session Extended Protocol KV + SQL workload.
// =============================================================================

#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/base/config.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/kv_store.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

struct KvIntegrationEnv {
  fs::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit KvIntegrationEnv(const std::string& tag) {
    dir = fs::temp_directory_path() /
          ("rocksql_kv_integ_" + tag + "_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    Open();
  }

  void Open(bool sync_wal = true) {
    session.reset();
    db.reset();
    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.sync_wal = sync_wal;
    auto res = Database::Open(cfg);
    ASSERT_TRUE(res.ok()) << res.status().message();
    db = std::move(res).value();
    session = db->CreateSession();
  }

  ~KvIntegrationEnv() {
    session.reset();
    db.reset();
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

QueryResult MustExec(Session* sess, std::string_view sql) {
  auto res = sess->Execute(sql);
  EXPECT_TRUE(res.ok()) << "SQL failed: " << sql
                        << "\n  error: " << res.status().message();
  if (!res.ok() || res.value().empty()) {
    return QueryResult{};
  }
  return std::move(res.value().back());
}

TEST(KvEngineIntegrationTest, HybridSqlJoinReopenPersistenceAndStorageStats) {
  KvIntegrationEnv env("hybrid_reopen");

  MustExec(env.session.get(),
           "CREATE TABLE accounts (id INT PRIMARY KEY, name TEXT NOT NULL)");
  MustExec(env.session.get(),
           "INSERT INTO accounts VALUES (1, 'Alice'), (2, 'Bob'), (3, 'Cara')");

  // Populate KV via both embedded C++ API and SQL.
  ASSERT_TRUE(env.db->kv()->Put("profile", "u:1", "tier=gold").ok());
  MustExec(env.session.get(),
           "SELECT rocksql_kv_put('profile', 'u:2', 'tier=silver', 600000)");
  MustExec(env.session.get(),
           "SELECT rocksql_kv_incr('metrics', 'logins', 42)");

  // Join relational table with streaming `rocksql_kv_scan('profile', 'u:')`.
  QueryResult joined = MustExec(env.session.get(),
                                "SELECT a.id, a.name, kv.value, kv.ttl_ms "
                                "FROM accounts a "
                                "LEFT JOIN rocksql_kv_scan('profile', 'u:') kv "
                                "  ON kv.key = 'u:' || a.id::text "
                                "ORDER BY a.id");
  ASSERT_EQ(joined.rows.size(), 3u);
  EXPECT_EQ(joined.rows[0][2].GetText(), "tier=gold");
  EXPECT_EQ(joined.rows[0][3].GetInt8(), -1);
  EXPECT_EQ(joined.rows[1][2].GetText(), "tier=silver");
  EXPECT_GT(joined.rows[1][3].GetInt8(), 0);
  EXPECT_TRUE(joined.rows[2][2].IsNull());

  // Force `cf_kv` compaction so SST bytes are reflected in both
  // `rocksql_kv_stats` and global `rocksql_storage_stats`.
  MustExec(env.session.get(), "SELECT rocksql_kv_compact()");
  QueryResult kv_st = MustExec(
      env.session.get(), "SELECT sst_bytes FROM pg_catalog.rocksql_kv_stats");
  QueryResult db_st =
      MustExec(env.session.get(),
               "SELECT total_sst_bytes FROM pg_catalog.rocksql_storage_stats");
  ASSERT_EQ(kv_st.rows.size(), 1u);
  ASSERT_EQ(db_st.rows.size(), 1u);
  EXPECT_GT(kv_st.rows[0][0].GetInt8(), 0);
  EXPECT_GE(db_st.rows[0][0].GetInt8(), kv_st.rows[0][0].GetInt8());

  // Clean reopen: both SQL rows and KV entries survive intact.
  env.Open(/*sync_wal=*/true);
  EXPECT_EQ(*env.db->kv()->Get("profile", "u:1").value(), "tier=gold");
  EXPECT_EQ(*env.db->kv()->Get("profile", "u:2").value(), "tier=silver");
  EXPECT_GT(env.db->kv()->TtlMs("profile", "u:2").value(), 0);
  EXPECT_EQ(
      MustExec(env.session.get(), "SELECT rocksql_kv_get('metrics', 'logins')")
          .rows[0][0]
          .GetText(),
      "42");
}

TEST(KvEngineIntegrationTest, ConcurrentMultiSessionExtendedKvAndSqlStress) {
  KvIntegrationEnv env("concurrent_sessions");
  MustExec(env.session.get(),
           "CREATE TABLE kv_audit (id INT PRIMARY KEY, v INT)");

  constexpr int kThreads = 4;
  constexpr int kOps = 100;
  std::atomic<int> errors{0};

  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      auto s = env.db->CreateSession();
      if (!s->Parse("inc", "SELECT rocksql_kv_incr($1, $2)", {}).ok() ||
          !s->Parse("get", "SELECT rocksql_kv_get($1, $2)", {}).ok()) {
        ++errors;
        return;
      }
      for (int i = 0; i < kOps; ++i) {
        if (!s->BindValues("p_i", "inc",
                           {Value::MakeText("mt"), Value::MakeText("shared")})
                 .ok()) {
          ++errors;
          break;
        }
        auto ex = s->ExecutePortal("p_i", 0);
        if (!ex.ok()) {
          ++errors;
          break;
        }
        (void)s->ClosePortal("p_i");

        if (i % 20 == 0) {
          const int row_id = t * 1000 + i;
          auto ins = s->Execute("INSERT INTO kv_audit VALUES (" +
                                std::to_string(row_id) + ", " +
                                std::to_string(i) + ")");
          if (!ins.ok()) {
            ++errors;
            break;
          }
        }
      }
    });
  }

  for (auto& th : threads) {
    th.join();
  }

  EXPECT_EQ(errors.load(), 0);
  EXPECT_EQ(MustExec(env.session.get(), "SELECT rocksql_kv_get('mt', 'shared')")
                .rows[0][0]
                .GetText(),
            std::to_string(kThreads * kOps));
  EXPECT_GE(env.db->kv()->SnapshotStats().direct_plan_hits,
            static_cast<uint64_t>(kThreads * kOps));
}

TEST(KvEngineIntegrationTest, WalkthroughExampleExecutesCleanly) {
  KvIntegrationEnv env("walkthrough_example");

  const fs::path sql_path =
      fs::path(__FILE__).parent_path().parent_path().parent_path() /
      "examples" / "19_low_latency_kv_store.sql";
  std::ifstream in(sql_path);
  ASSERT_TRUE(in.is_open()) << "Could not open " << sql_path.string();
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string script = ss.str();
  ASSERT_FALSE(script.empty());

  auto res = env.session->Execute(script);
  ASSERT_TRUE(res.ok()) << "examples/19_low_latency_kv_store.sql failed: "
                        << res.status().message();
  EXPECT_GT(res.value().size(), 20u);
}

}  // namespace
}  // namespace rocksql
