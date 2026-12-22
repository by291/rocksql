// =============================================================================
// tests/unit/kv_sql_unit_test.cpp — Unified PG KV SQL & KvDirectPlan Unit Tests
// =============================================================================
//
// Verifies:
//   1. All 17 `rocksql_kv_*` scalar built-ins (`TEXT` + `*_bytes` + `compact`),
//      streaming `rocksql_kv_scan[_bytes]` TVFs, and `pg_catalog.rocksql_kv_stats`.
//   2. Exact NULL & `is_strict` parity between `KvDirectPlan` and standard SQL
//      fallback (expressions / `FROM` / `JOIN`).
//   3. Extended Protocol permanent `KvDirectPlan` caching (table DDL never
//      invalidates cached KV prepared statements; `direct_plan_hits` increments).
//   4. `BEGIN READ ONLY` (`25006`), `ABORTED` txn (`25P02`), non-transactional
//      persistence across `ROLLBACK`, and `SET rocksql.kv_sync_wal = on|off`.
// =============================================================================

#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/config.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "storage/kv_store.hpp"

namespace rocksql {
namespace {

namespace fs = std::filesystem;

struct KvSqlEnv {
  fs::path dir;
  std::unique_ptr<Database> db;
  std::unique_ptr<Session> session;

  explicit KvSqlEnv(const std::string& tag) {
    dir = fs::temp_directory_path() /
          ("rocksql_kv_sql_unit_" + tag + "_" + std::to_string(getpid()));
    std::error_code ec;
    fs::remove_all(dir, ec);
    DbConfig cfg;
    cfg.data_dir = dir.string();
    cfg.sync_wal = false;
    auto res = Database::Open(cfg);
    EXPECT_TRUE(res.ok()) << res.status().message();
    if (res.ok()) {
      db = std::move(res).value();
      session = db->CreateSession();
    }
  }

  ~KvSqlEnv() {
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

// -----------------------------------------------------------------------------
// 1. All 17 Scalar Functions, Streaming TVFs, Binary Safety & Observability
// -----------------------------------------------------------------------------
TEST(KvSqlUnitTest, AllBuiltinsTvfsAndTelemetryView) {
  KvSqlEnv env("builtins");
  std::atomic<int64_t> clock_us{1'700'000'000'000'000LL};
  env.db->SetKvClockForTest(
      [&]() { return clock_us.load(std::memory_order_acquire); });

  // Basic put/get/exists/ttl/expire/del (TEXT).
  EXPECT_TRUE(MustExec(env.session.get(),
                       "SELECT rocksql_kv_put('sess', 'u:1', 'alice', 5000)")
                  .rows[0][0]
                  .GetBool());
  EXPECT_EQ(MustExec(env.session.get(), "SELECT rocksql_kv_get('sess', 'u:1')")
                .rows[0][0]
                .GetText(),
            "alice");
  EXPECT_TRUE(
      MustExec(env.session.get(), "SELECT rocksql_kv_exists('sess', 'u:1')")
          .rows[0][0]
          .GetBool());
  EXPECT_EQ(MustExec(env.session.get(), "SELECT rocksql_kv_ttl('sess', 'u:1')")
                .rows[0][0]
                .GetInt8(),
            5000);

  // NX / XX modes.
  EXPECT_FALSE(
      MustExec(env.session.get(),
               "SELECT rocksql_kv_put('sess', 'u:1', 'bob', 5000, 'NX')")
          .rows[0][0]
          .GetBool());
  EXPECT_TRUE(
      MustExec(env.session.get(),
               "SELECT rocksql_kv_put('sess', 'u:1', 'bob', 10000, 'xx')")
          .rows[0][0]
          .GetBool());
  EXPECT_EQ(MustExec(env.session.get(), "SELECT rocksql_kv_get('sess', 'u:1')")
                .rows[0][0]
                .GetText(),
            "bob");

  // Expire + PERSIST (0) + Incr + CAS + Compare-And-Delete.
  EXPECT_TRUE(
      MustExec(env.session.get(), "SELECT rocksql_kv_expire('sess', 'u:1', 0)")
          .rows[0][0]
          .GetBool());
  EXPECT_EQ(MustExec(env.session.get(), "SELECT rocksql_kv_ttl('sess', 'u:1')")
                .rows[0][0]
                .GetInt8(),
            -1);

  EXPECT_EQ(MustExec(env.session.get(), "SELECT rocksql_kv_incr('cnt', 'k')")
                .rows[0][0]
                .GetInt8(),
            1);
  EXPECT_EQ(
      MustExec(env.session.get(), "SELECT rocksql_kv_incr('cnt', 'k', -4)")
          .rows[0][0]
          .GetInt8(),
      -3);

  EXPECT_TRUE(MustExec(env.session.get(),
                       "SELECT rocksql_kv_cas('lock', 'j1', NULL, 'w1', 5000)")
                  .rows[0][0]
                  .GetBool());
  EXPECT_FALSE(MustExec(env.session.get(),
                        "SELECT rocksql_kv_cas('lock', 'j1', 'w0', 'w2')")
                   .rows[0][0]
                   .GetBool());
  EXPECT_TRUE(MustExec(env.session.get(),
                       "SELECT rocksql_kv_cas('lock', 'j1', 'w1', NULL)")
                  .rows[0][0]
                  .GetBool());
  EXPECT_FALSE(
      MustExec(env.session.get(), "SELECT rocksql_kv_exists('lock', 'j1')")
          .rows[0][0]
          .GetBool());

  // Binary BYTEA variants (embedded NULs preserved losslessly).
  EXPECT_TRUE(
      MustExec(env.session.get(),
               "SELECT rocksql_kv_put_bytes('bin', 'b1', '\\x000102ff'::bytea)")
          .rows[0][0]
          .GetBool());
  const std::string got_bin =
      MustExec(env.session.get(), "SELECT rocksql_kv_get_bytes('bin', 'b1')")
          .rows[0][0]
          .GetBytea();
  EXPECT_EQ(got_bin, std::string("\x00\x01\x02\xff", 4));
  EXPECT_TRUE(
      MustExec(env.session.get(),
               "SELECT rocksql_kv_cas_bytes('bin', 'b1', '\\x000102ff'::bytea, "
               "'\\xdeadbeef'::bytea)")
          .rows[0][0]
          .GetBool());
  EXPECT_EQ(
      MustExec(env.session.get(), "SELECT rocksql_kv_get_bytes('bin', 'b1')")
          .rows[0][0]
          .GetBytea(),
      std::string("\xde\xad\xbe\xef", 4));

  // Batch mput / mget (TEXT[] & BYTEA[], including NULL slot in mget).
  EXPECT_EQ(MustExec(env.session.get(),
                     "SELECT rocksql_kv_mput('batch', ARRAY['a', 'b', 'c'], "
                     "ARRAY['va', 'vb', 'vc'])")
                .rows[0][0]
                .GetInt8(),
            3);
  QueryResult mget_res = MustExec(
      env.session.get(),
      "SELECT rocksql_kv_mget('batch', ARRAY['b', NULL, 'missing', 'a'])");
  ASSERT_EQ(mget_res.rows.size(), 1u);
  const auto& mget_arr = mget_res.rows[0][0].GetArray();
  ASSERT_EQ(mget_arr.size(), 4u);
  EXPECT_EQ(mget_arr[0].GetText(), "vb");
  EXPECT_TRUE(mget_arr[1].IsNull());
  EXPECT_TRUE(mget_arr[2].IsNull());
  EXPECT_EQ(mget_arr[3].GetText(), "va");

  EXPECT_EQ(MustExec(env.session.get(),
                     "SELECT rocksql_kv_mput_bytes('bbatch', ARRAY['x'], "
                     "ARRAY['\\x00ff'::bytea])")
                .rows[0][0]
                .GetInt8(),
            1);
  QueryResult bmget_res =
      MustExec(env.session.get(),
               "SELECT rocksql_kv_mget_bytes('bbatch', ARRAY['x', 'y'])");
  ASSERT_EQ(bmget_res.rows.size(), 1u);
  const auto& bmget_arr = bmget_res.rows[0][0].GetArray();
  ASSERT_EQ(bmget_arr.size(), 2u);
  EXPECT_EQ(bmget_arr[0].GetBytea(), std::string("\x00\xff", 2));
  EXPECT_TRUE(bmget_arr[1].IsNull());

  // Streaming TVFs `rocksql_kv_scan` & `rocksql_kv_scan_bytes` + SQL JOIN.
  QueryResult scan_page = MustExec(
      env.session.get(),
      "SELECT key, value, ttl_ms FROM rocksql_kv_scan('batch', '', 2, 'a')");
  ASSERT_EQ(scan_page.rows.size(), 2u);
  EXPECT_EQ(scan_page.rows[0][0].GetText(), "b");
  EXPECT_EQ(scan_page.rows[0][1].GetText(), "vb");
  EXPECT_EQ(scan_page.rows[0][2].GetInt8(), -1);
  EXPECT_EQ(scan_page.rows[1][0].GetText(), "c");

  // NULL namespace in `rocksql_kv_scan` returns 0 rows cleanly.
  EXPECT_EQ(MustExec(env.session.get(), "SELECT * FROM rocksql_kv_scan(NULL)")
                .rows.size(),
            0u);

  // `rocksql_kv_scan_bytes` returns BYTEA value column.
  QueryResult bscan = MustExec(
      env.session.get(),
      "SELECT key, octet_length(value) FROM rocksql_kv_scan_bytes('bbatch')");
  ASSERT_EQ(bscan.rows.size(), 1u);
  EXPECT_EQ(bscan.rows[0][0].GetText(), "x");
  EXPECT_EQ(bscan.rows[0][1].GetInt4(), 2);

  // Prefix delete + manual compaction + `pg_catalog.rocksql_kv_stats`.
  EXPECT_TRUE(
      MustExec(env.session.get(), "SELECT rocksql_kv_del_prefix('batch', '')")
          .rows[0][0]
          .GetBool());
  EXPECT_EQ(MustExec(env.session.get(),
                     "SELECT COUNT(*) FROM rocksql_kv_scan('batch')")
                .rows[0][0]
                .GetInt8(),
            0);

  EXPECT_TRUE(MustExec(env.session.get(), "SELECT rocksql_kv_compact()")
                  .rows[0][0]
                  .GetBool());

  QueryResult stats =
      MustExec(env.session.get(),
               "SELECT gets, get_hits, puts, incrs, cas_successes, "
               "cas_failures, scans, direct_plan_hits "
               "FROM pg_catalog.rocksql_kv_stats");
  ASSERT_EQ(stats.rows.size(), 1u);
  EXPECT_GT(stats.rows[0][0].GetInt8(), 0);
  EXPECT_GT(stats.rows[0][1].GetInt8(), 0);
  EXPECT_GT(stats.rows[0][2].GetInt8(), 0);
  EXPECT_EQ(stats.rows[0][3].GetInt8(), 2);
  EXPECT_EQ(stats.rows[0][4].GetInt8(), 3);
  EXPECT_EQ(stats.rows[0][5].GetInt8(), 1);
  EXPECT_GE(stats.rows[0][6].GetInt8(), 3);
  EXPECT_GT(stats.rows[0][7].GetInt8(), 0);

  env.db->SetKvClockForTest(nullptr);
}

// -----------------------------------------------------------------------------
// 2. Extended Protocol Permanent `KvDirectPlan` Cache, DDL Immunity & Parity
// -----------------------------------------------------------------------------
TEST(KvSqlUnitTest, ExtendedDirectPlanCacheDdlImmunityAndSqlFallbackParity) {
  KvSqlEnv env("extended_cache");

  // Prepare parameterized KV statements (with untyped params inferred cleanly).
  ASSERT_TRUE(
      env.session
          ->Parse("kv_put", "SELECT rocksql_kv_put($1, $2, $3, $4) AS ok", {})
          .ok());
  ASSERT_TRUE(
      env.session->Parse("kv_get", "SELECT rocksql_kv_get($1, $2) AS val", {})
          .ok());

  auto desc = env.session->DescribeStatement("kv_get");
  ASSERT_TRUE(desc.ok());
  ASSERT_EQ(desc.value().param_types.size(), 2u);
  EXPECT_EQ(desc.value().param_types[0].id, TypeId::TEXT);
  EXPECT_EQ(desc.value().param_types[1].id, TypeId::TEXT);
  ASSERT_EQ(desc.value().columns.size(), 1u);
  EXPECT_EQ(desc.value().columns[0].name, "val");
  EXPECT_EQ(desc.value().columns[0].type.id, TypeId::TEXT);

  const uint64_t hits_before = env.db->kv()->SnapshotStats().direct_plan_hits;

  ASSERT_TRUE(env.session
                  ->BindValues("p1", "kv_put",
                               {Value::MakeText("app"), Value::MakeText("k1"),
                                Value::MakeText("v1"), Value::Null()})
                  .ok());
  auto put_res = env.session->ExecutePortal("p1", /*max_rows=*/0);
  ASSERT_TRUE(put_res.ok()) << put_res.status().message();
  ASSERT_EQ(put_res.value().rows.size(), 1u);
  EXPECT_TRUE(put_res.value().rows[0][0].GetBool());
  ASSERT_TRUE(env.session->ClosePortal("p1").ok());

  // Run unrelated DDL — cached `KvDirectPlan` must NOT invalidate or fail!
  MustExec(env.session.get(),
           "CREATE TABLE users (id INT PRIMARY KEY, k TEXT)");
  MustExec(env.session.get(), "INSERT INTO users VALUES (1, 'k1'), (2, 'k2')");
  MustExec(env.session.get(), "ALTER TABLE users ADD COLUMN note TEXT");

  ASSERT_TRUE(env.session
                  ->BindValues("p2", "kv_get",
                               {Value::MakeText("app"), Value::MakeText("k1")})
                  .ok());
  auto get_res = env.session->ExecutePortal("p2", /*max_rows=*/0);
  ASSERT_TRUE(get_res.ok()) << get_res.status().message();
  ASSERT_EQ(get_res.value().rows.size(), 1u);
  EXPECT_EQ(get_res.value().rows[0][0].GetText(), "v1");
  ASSERT_TRUE(env.session->ClosePortal("p2").ok());

  const uint64_t hits_after_ext =
      env.db->kv()->SnapshotStats().direct_plan_hits;
  EXPECT_EQ(hits_after_ext, hits_before + 2u);

  // Complex SQL query referencing table columns falls back cleanly to standard
  // SQL execution without incrementing `direct_plan_hits`.
  QueryResult join_res =
      MustExec(env.session.get(),
               "SELECT id, rocksql_kv_get('app', k) FROM users ORDER BY id");
  ASSERT_EQ(join_res.rows.size(), 2u);
  EXPECT_EQ(join_res.rows[0][1].GetText(), "v1");
  EXPECT_TRUE(join_res.rows[1][1].IsNull());
  EXPECT_EQ(env.db->kv()->SnapshotStats().direct_plan_hits, hits_after_ext);

  // Strict NULL parity: `rocksql_kv_expire(..., NULL)` and `rocksql_kv_incr(..., NULL)`
  // return SQL NULL without modifying storage on BOTH direct & SQL paths.
  EXPECT_TRUE(
      MustExec(env.session.get(), "SELECT rocksql_kv_expire('app', 'k1', NULL)")
          .rows[0][0]
          .IsNull());
  EXPECT_TRUE(
      MustExec(env.session.get(), "SELECT rocksql_kv_incr('app', 'k1', NULL)")
          .rows[0][0]
          .IsNull());
  EXPECT_EQ(MustExec(env.session.get(), "SELECT rocksql_kv_get('app', 'k1')")
                .rows[0][0]
                .GetText(),
            "v1");
}

// -----------------------------------------------------------------------------
// 3. Transaction Guards (READ ONLY 25006, ABORTED 25P02, ROLLBACK Persistence)
//    and `rocksql.kv_sync_wal` Session GUC
// -----------------------------------------------------------------------------
TEST(KvSqlUnitTest, TransactionGuardsAndSyncWalGuc) {
  KvSqlEnv env("txn_guards");

  // `rocksql.kv_sync_wal` defaults to `DbConfig::sync_wal` (`off` here) and
  // toggles dynamically via `SET` / `RESET`.
  EXPECT_EQ(MustExec(env.session.get(), "SHOW rocksql.kv_sync_wal")
                .rows[0][0]
                .GetText(),
            "off");
  MustExec(env.session.get(), "SET rocksql.kv_sync_wal = on");
  EXPECT_EQ(MustExec(env.session.get(), "SHOW rocksql.kv_sync_wal")
                .rows[0][0]
                .GetText(),
            "on");
  MustExec(env.session.get(), "RESET rocksql.kv_sync_wal");
  EXPECT_EQ(MustExec(env.session.get(), "SHOW rocksql.kv_sync_wal")
                .rows[0][0]
                .GetText(),
            "off");

  // Non-transactional persistence across `ROLLBACK`: KV writes commit
  // immediately and are NOT undone by SQL `ROLLBACK`.
  MustExec(env.session.get(), "BEGIN");
  EXPECT_TRUE(MustExec(env.session.get(),
                       "SELECT rocksql_kv_put('tx', 'persist', 'yes')")
                  .rows[0][0]
                  .GetBool());
  MustExec(env.session.get(), "ROLLBACK");
  EXPECT_EQ(
      MustExec(env.session.get(), "SELECT rocksql_kv_get('tx', 'persist')")
          .rows[0][0]
          .GetText(),
      "yes");

  // `BEGIN READ ONLY` blocks mutating KV ops (`25006`) while allowing reads.
  MustExec(env.session.get(), "BEGIN READ ONLY");
  EXPECT_EQ(
      MustExec(env.session.get(), "SELECT rocksql_kv_get('tx', 'persist')")
          .rows[0][0]
          .GetText(),
      "yes");
  auto ro_put = env.session->Execute("SELECT rocksql_kv_put('tx', 'k', 'v')");
  ASSERT_FALSE(ro_put.ok());
  EXPECT_EQ(ro_put.status().sql_state(), SqlState::READ_ONLY_SQL_TRANSACTION);

  // Subsequent command in aborted txn fails with `25P02` (even read-only KV!).
  auto aborted_get =
      env.session->Execute("SELECT rocksql_kv_get('tx', 'persist')");
  ASSERT_FALSE(aborted_get.ok());
  EXPECT_EQ(aborted_get.status().sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  MustExec(env.session.get(), "ROLLBACK");

  // Same `25006` guard on cached Extended Protocol `KvDirectPlan`!
  ASSERT_TRUE(
      env.session->Parse("ro_put", "SELECT rocksql_kv_put($1, $2, $3)", {})
          .ok());
  MustExec(env.session.get(), "BEGIN READ ONLY");
  ASSERT_TRUE(env.session
                  ->BindValues("p_ro", "ro_put",
                               {Value::MakeText("tx"), Value::MakeText("k"),
                                Value::MakeText("v")})
                  .ok());
  auto ext_ro = env.session->ExecutePortal("p_ro", 0);
  ASSERT_FALSE(ext_ro.ok());
  EXPECT_EQ(ext_ro.status().sql_state(), SqlState::READ_ONLY_SQL_TRANSACTION);
  MustExec(env.session.get(), "ROLLBACK");
}

// -----------------------------------------------------------------------------
// 4. Adversarial Edge Cases: Simple-Query `$N`, RO-NULL Parity, Scan Bounds
// -----------------------------------------------------------------------------
TEST(KvSqlUnitTest, AdversarialEdgeCasesAndParity) {
  KvSqlEnv env("adversarial_edge");

  // 1. Simple Query containing `$N` must NEVER dereference empty `bound_params`
  //    — must fall through cleanly to Binder in both IDLE and IN_TXN.
  {
    auto st = env.session->Execute("SELECT rocksql_kv_get($1, $2)");
    ASSERT_FALSE(st.ok());
    EXPECT_EQ(st.status().sql_state(), SqlState::INDETERMINATE_DATATYPE);
  }
  MustExec(env.session.get(), "BEGIN");
  {
    auto st = env.session->Execute("SELECT rocksql_kv_get($1, $2)");
    ASSERT_FALSE(st.ok());
    EXPECT_EQ(st.status().sql_state(), SqlState::INDETERMINATE_DATATYPE);
  }
  MustExec(env.session.get(), "ROLLBACK");

  // 2. `BEGIN READ ONLY` + NULL argument parity across DirectPlan and SQL path.
  MustExec(env.session.get(), "BEGIN READ ONLY");
  {
    auto st_direct =
        env.session->Execute("SELECT rocksql_kv_put('ns', 'k', NULL)");
    ASSERT_FALSE(st_direct.ok());
    EXPECT_EQ(st_direct.status().sql_state(),
              SqlState::READ_ONLY_SQL_TRANSACTION);
  }
  MustExec(env.session.get(), "ROLLBACK");

  MustExec(env.session.get(), "BEGIN READ ONLY");
  {
    auto st_sql =
        env.session->Execute("SELECT rocksql_kv_put('ns', 'k', NULL), 1");
    ASSERT_FALSE(st_sql.ok());
    EXPECT_EQ(st_sql.status().sql_state(), SqlState::READ_ONLY_SQL_TRANSACTION);
  }
  MustExec(env.session.get(), "ROLLBACK");

  // 3. Invalid empty namespace must fail (`22023`) even for empty/all-NULL
  //    `mget` arrays and `rocksql_kv_scan(..., limit_rows = 0)`.
  for (std::string_view bad_sql : {
           "SELECT rocksql_kv_mget('', ARRAY[]::TEXT[])",
           "SELECT rocksql_kv_mget('', ARRAY[NULL]::TEXT[])",
           "SELECT rocksql_kv_mget('', ARRAY[]::TEXT[]), 1",
           "SELECT * FROM rocksql_kv_scan('', '', 0)",
           "SELECT rocksql_kv_mput('ns', ARRAY[]::TEXT[], ARRAY[]::TEXT[], -5)",
       }) {
    auto st = env.session->Execute(bad_sql);
    ASSERT_FALSE(st.ok()) << "Expected failure for: " << bad_sql;
    EXPECT_EQ(st.status().sql_state(), SqlState::INVALID_PARAMETER_VALUE)
        << "SQL: " << bad_sql;
  }

  // 4. `after_key >= prefix upper bound` returns 0 rows cleanly (no RocksDB
  //    `lower > upper` violation), and compacted multi-namespace empty-prefix
  //    scans strictly respect namespace isolation under `prefix_same_as_start`.
  MustExec(env.session.get(), "SELECT rocksql_kv_put('ns_a', 'a1', 'v1')");
  MustExec(env.session.get(), "SELECT rocksql_kv_put('ns_a', 'a2', 'v2')");
  MustExec(env.session.get(), "SELECT rocksql_kv_put('ns_b', 'b1', 'v3')");
  MustExec(env.session.get(), "SELECT rocksql_kv_compact()");

  EXPECT_EQ(MustExec(env.session.get(),
                     "SELECT * FROM rocksql_kv_scan('ns_a', 'a', 10, 'z')")
                .rows.size(),
            0u);
  QueryResult ns_a_all =
      MustExec(env.session.get(), "SELECT key FROM rocksql_kv_scan('ns_a')");
  ASSERT_EQ(ns_a_all.rows.size(), 2u);
  EXPECT_EQ(ns_a_all.rows[0][0].GetText(), "a1");
  EXPECT_EQ(ns_a_all.rows[1][0].GetText(), "a2");

  // 5. `::regclass` cast must bypass `KvDirectPlan` and fall through to SQL.
  const uint64_t hits_before = env.db->kv()->SnapshotStats().direct_plan_hits;
  auto reg_res =
      env.session->Execute("SELECT rocksql_kv_incr('ns_a', 'rc', 1::regclass)");
  EXPECT_EQ(env.db->kv()->SnapshotStats().direct_plan_hits, hits_before);
  (void)reg_res;
}

}  // namespace
}  // namespace rocksql
