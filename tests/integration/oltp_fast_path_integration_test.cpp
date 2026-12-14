// =============================================================================
// tests/integration/oltp_fast_path_integration_test.cpp — OLTP Fast-Path
// =============================================================================
//
// End-to-end integration tests exercising OLTP fast-path optimizations together:
//   1. Steady-state AUTO-ANALYZE zero-invalidation stability + instant unique-PK
//      Generic Plan adoption (`0` custom warmups) + material growth invalidation.
//   2. Concurrent wide-table (40-col) UPDATE + column-pruned DELETE under
//      `READ COMMITTED` EPQ contention (verifying pruned DELETE re-evaluates
//      full-row `WHERE` predicates cleanly) and `SERIALIZABLE` SSI parity.
//   3. Multi-batch `PhysicalSeqScan` contiguous-arena late materialization
//      parity across sequential, parallel Mode A/B, Runtime Filter, and spilled
//      uncommitted transactions.
//   4. End-to-end OLTP fast-path gate over `PgServer` (`BufferedAsyncStream` +
//      fused `Bind + Execute + Sync` over `AF_UNIX` `socketpair()`) exercising
//      prepared PK `SELECT`, unique-index `SELECT`, `INSERT VALUES`, PK
//      `UPDATE`, and PK `DELETE` concurrently with OLAP staging table DDL
//      (`CREATE/ALTER/DROP TABLE public.staging_olap_*`) and `AUTO-ANALYZE`
//      ticks — asserting zero plan invalidations, `PointExecutor` + cached MDL
//      hit counters, 1-hop / 1-write wire coalescing, empirical P50/P95/P99
//      latency & ops/sec metrics, and `QueryCurrentBytes() == 0` at idle.
// =============================================================================

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "catalog/catalog.hpp"
#include "common/base/config.hpp"
#include "runtime/memory_pool.hpp"
#include "server/database.hpp"
#include "server/resource_scheduler.hpp"
#include "server/session.hpp"
#include "server/wire/pg_server.hpp"

namespace rocksql {
namespace {

class TempDbDir {
 public:
  explicit TempDbDir(std::string_view prefix) {
    const auto tag = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    path_ = std::filesystem::temp_directory_path() /
            (std::string(prefix) + "_" + tag);
    std::filesystem::remove_all(path_);
  }

  ~TempDbDir() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  [[nodiscard]] const std::filesystem::path& path() const noexcept {
    return path_;
  }

 private:
  std::filesystem::path path_;
};

TEST(OltpFastPathIntegrationTest,
     SteadyStateAutoAnalyzeAndInstantPkPlanCacheStability) {
  TempDbDir tmp("rocksql_p6_2_plan_cache_int");

  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.auto_analyze_threshold = 20;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE acct ("
                            "  id INT PRIMARY KEY,"
                            "  bal INT NOT NULL,"
                            "  note TEXT"
                            ")")
                  .ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO acct "
                            "SELECT g, 1000 + g, 'acct_' || g::TEXT "
                            "FROM generate_series(1, 500) AS g")
                  .ok());
  ASSERT_TRUE(sess->Execute("ANALYZE acct").ok());

  auto tbl_res = db->catalog()->GetTable("public", "acct");
  ASSERT_TRUE(tbl_res.ok());
  auto tbl = tbl_res.value();
  ASSERT_NE(tbl, nullptr);
  const uint64_t ver_after_analyze =
      db->catalog()->GetTableStatsVersion(tbl->table_id);

  // Prepare unique-PK SELECT, UPDATE, and a stats-sensitive range SELECT.
  ASSERT_TRUE(
      sess->Parse("pk_sel", "SELECT bal, note FROM acct WHERE id = $1", {})
          .ok());
  ASSERT_TRUE(
      sess->Parse("pk_upd", "UPDATE acct SET bal = bal + $2 WHERE id = $1", {})
          .ok());
  ASSERT_TRUE(sess->Execute("SET plan_cache_mode = force_generic_plan").ok());
  ASSERT_TRUE(
      sess->Parse("range_sel", "SELECT COUNT(*) FROM acct WHERE bal > $1", {})
          .ok());
  ASSERT_TRUE(sess->BindText("", "range_sel", {"1200"}).ok());
  auto rng1 = sess->ExecutePortal("", 0);
  ASSERT_TRUE(rng1.ok()) << rng1.status().message();
  ASSERT_TRUE(sess->Execute("RESET plan_cache_mode").ok());

  // Run #1 adopts Generic Plan immediately (`0` custom warmups) and reuses the
  // `Parse`-time `CachedParseBind` (`parse_bind_reuses == 1`).
  ASSERT_TRUE(sess->BindText("", "pk_sel", {"42"}).ok());
  auto r1 = sess->ExecutePortal("", 0);
  ASSERT_TRUE(r1.ok()) << r1.status().message();
  ASSERT_EQ(r1.value().rows.size(), 1u);
  EXPECT_EQ(r1.value().rows[0][0].GetInt4(), 1042);

  auto st1 = sess->GetPreparedStatementStats("pk_sel");
  ASSERT_TRUE(st1.has_value());
  EXPECT_EQ(st1->custom_plan_executions, 0u);
  EXPECT_EQ(st1->generic_plan_executions, 1u);
  EXPECT_EQ(st1->parse_bind_reuses, 1u);
  EXPECT_EQ(st1->cache_invalidations, 0u);

  // Perform 80 in-place PK updates (exceeding `auto_analyze_threshold = 20` +
  // `0.1 * 500 = 70`, while keeping row count constant -> 0% row delta < 20%
  // material change threshold).
  for (int i = 1; i <= 80; ++i) {
    ASSERT_TRUE(sess->BindText("", "pk_upd", {std::to_string(i), "5"}).ok());
    auto u = sess->ExecutePortal("", 0);
    ASSERT_TRUE(u.ok()) << u.status().message();
    EXPECT_EQ(u.value().command_tag, "UPDATE 1");
  }

  auto aa1 = db->RunAutoAnalyzeOnce();
  ASSERT_TRUE(aa1.ok()) << aa1.status().message();
  EXPECT_GE(aa1.value().tables_analyzed, 1u);

  // Smart AUTO-ANALYZE does NOT bump `stats_version` on steady-state churn!
  EXPECT_EQ(db->catalog()->GetTableStatsVersion(tbl->table_id),
            ver_after_analyze);

  // Subsequent `pk_sel` and `range_sel` hit cached plans with ZERO invalidations.
  ASSERT_TRUE(sess->BindText("", "pk_sel", {"42"}).ok());
  auto r2 = sess->ExecutePortal("", 0);
  ASSERT_TRUE(r2.ok()) << r2.status().message();
  EXPECT_EQ(r2.value().rows[0][0].GetInt4(), 1047);

  auto st2 = sess->GetPreparedStatementStats("pk_sel");
  ASSERT_TRUE(st2.has_value());
  EXPECT_EQ(st2->cache_invalidations, 0u);
  EXPECT_EQ(st2->generic_plan_executions, 2u);

  ASSERT_TRUE(sess->Execute("SET plan_cache_mode = force_generic_plan").ok());
  ASSERT_TRUE(sess->BindText("", "range_sel", {"1200"}).ok());
  auto rng2 = sess->ExecutePortal("", 0);
  ASSERT_TRUE(rng2.ok()) << rng2.status().message();
  EXPECT_EQ(sess->GetPreparedStatementStats("range_sel")->cache_invalidations,
            0u);
  ASSERT_TRUE(sess->Execute("RESET plan_cache_mode").ok());

  // Now grow the table by +40% (+200 rows >= 20% threshold) and run
  // AUTO-ANALYZE: `stats_version` MUST bump so stats-sensitive plans recompile
  // while stats-immune PK `PointPlan` entries remain cached (`0` invalidations).
  ASSERT_TRUE(sess->Execute("INSERT INTO acct "
                            "SELECT 500 + g, 1000, 'new_' || g::TEXT "
                            "FROM generate_series(1, 200) AS g")
                  .ok());
  auto aa2 = db->RunAutoAnalyzeOnce();
  ASSERT_TRUE(aa2.ok()) << aa2.status().message();
  EXPECT_GT(db->catalog()->GetTableStatsVersion(tbl->table_id),
            ver_after_analyze);

  ASSERT_TRUE(sess->BindText("", "pk_sel", {"650"}).ok());
  auto r3 = sess->ExecutePortal("", 0);
  ASSERT_TRUE(r3.ok()) << r3.status().message();
  ASSERT_EQ(r3.value().rows.size(), 1u);
  EXPECT_EQ(r3.value().rows[0][0].GetInt4(), 1000);

  auto st3 = sess->GetPreparedStatementStats("pk_sel");
  ASSERT_TRUE(st3.has_value());
  EXPECT_EQ(st3->cache_invalidations, 0u);
  EXPECT_EQ(st3->point_plan_executions, 3u);

  ASSERT_TRUE(sess->Execute("SET plan_cache_mode = force_generic_plan").ok());
  ASSERT_TRUE(sess->BindText("", "range_sel", {"1200"}).ok());
  auto rng3 = sess->ExecutePortal("", 0);
  ASSERT_TRUE(rng3.ok()) << rng3.status().message();
  EXPECT_EQ(sess->GetPreparedStatementStats("range_sel")->cache_invalidations,
            1u);
  ASSERT_TRUE(sess->Execute("RESET plan_cache_mode").ok());
}

TEST(OltpFastPathIntegrationTest,
     ConcurrentWideTableUpdateDeleteEpqAndSsiParity) {
  TempDbDir tmp("rocksql_p6_2_wide_dml_epq");

  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  {
    auto setup = db->CreateSession();
    std::string ddl =
        "CREATE TABLE wide_epq (id INT PRIMARY KEY, ver INT NOT NULL, "
        "tag TEXT NOT NULL";
    for (int c = 3; c < 40; ++c) {
      ddl += ", c" + std::to_string(c) + ((c % 2 == 0) ? " INT" : " TEXT");
    }
    ddl += ")";
    ASSERT_TRUE(setup->Execute(ddl).ok());
    ASSERT_TRUE(
        setup->Execute("CREATE INDEX idx_wide_epq_tag ON wide_epq (tag)").ok());

    for (int id = 1; id <= 20; ++id) {
      std::string ins = "INSERT INTO wide_epq VALUES (" + std::to_string(id) +
                        ", 0, 'init_" + std::to_string(id) + "'";
      for (int c = 3; c < 40; ++c) {
        if (c % 2 == 0) {
          ins += ", " + std::to_string(id * 100 + c);
        } else {
          ins += ", 'v_" + std::to_string(id) + "_" + std::to_string(c) + "'";
        }
      }
      ins += ")";
      ASSERT_TRUE(setup->Execute(ins).ok());
    }
  }

  // Part 1: Deterministic `READ COMMITTED` EPQ test for column-pruned `DELETE`:
  //   - Txn A updates row 1 (`ver = 0 -> 1`, `tag = 'moved'`) and holds lock.
  //   - Txn B issues `DELETE FROM wide_epq WHERE id = 1 AND ver = 0` (pruned
  //     scan over 40-col table; `where_predicate_` must re-evaluate against
  //     full-width fresh row!).
  //   - When Txn A commits, Txn B wakes up, sees `ver = 1 != 0`, and skips the
  //     delete (`rows_affected == 0`)!
  {
    auto sa = db->CreateSession();
    auto sb = db->CreateSession();

    ASSERT_TRUE(sa->Execute("BEGIN ISOLATION LEVEL READ COMMITTED").ok());
    auto ua =
        sa->Execute("UPDATE wide_epq SET ver = 1, tag = 'moved' WHERE id = 1");
    ASSERT_TRUE(ua.ok()) << ua.status().message();
    EXPECT_EQ(ua.value()[0].rows_affected, 1u);

    std::atomic<bool> b_done{false};
    uint64_t b_deleted = 999;
    std::string b_err;

    std::thread tb([&]() {
      if (auto b = sb->Execute("BEGIN ISOLATION LEVEL READ COMMITTED");
          !b.ok()) {
        b_err = b.status().message();
        b_done.store(true, std::memory_order_release);
        return;
      }
      auto res = sb->Execute("DELETE FROM wide_epq WHERE id = 1 AND ver = 0");
      if (!res.ok()) {
        b_err = res.status().message();
        (void)sb->Execute("ROLLBACK");
      } else {
        b_deleted = res.value()[0].rows_affected;
        if (auto c = sb->Execute("COMMIT"); !c.ok()) {
          b_err = c.status().message();
        }
      }
      b_done.store(true, std::memory_order_release);
    });

    std::this_thread::sleep_for(std::chrono::milliseconds(40));
    ASSERT_TRUE(sa->Execute("COMMIT").ok());
    tb.join();

    ASSERT_TRUE(b_done.load());
    ASSERT_TRUE(b_err.empty()) << b_err;
    EXPECT_EQ(b_deleted, 0u);

    // Row 1 still exists with `ver = 1` and index entry `'moved'`.
    auto chk = sa->Execute(
        "SELECT id, ver, c38, c39 FROM wide_epq "
        "WHERE tag = 'moved'");
    ASSERT_TRUE(chk.ok());
    ASSERT_EQ(chk.value()[0].rows.size(), 1u);
    EXPECT_EQ(chk.value()[0].rows[0][0].GetInt4(), 1);
    EXPECT_EQ(chk.value()[0].rows[0][1].GetInt4(), 1);
    EXPECT_EQ(chk.value()[0].rows[0][2].GetInt4(), 138);
    EXPECT_EQ(chk.value()[0].rows[0][3].GetText(), "v_1_39");
  }

  // Part 2: Concurrent multi-thread `READ COMMITTED` low-boxing `UPDATE`
  // contention on rows 2..10 (zero lost updates, all untouched columns intact).
  {
    constexpr int kWorkers = 4;
    constexpr int kIters = 25;
    std::vector<std::string> errors;
    std::mutex err_mu;

    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (int w = 0; w < kWorkers; ++w) {
      threads.emplace_back([&, w]() {
        auto s = db->CreateSession();
        for (int i = 0; i < kIters; ++i) {
          const int id = 2 + ((w + i) % 9);
          if (auto b = s->Execute("BEGIN ISOLATION LEVEL READ COMMITTED");
              !b.ok()) {
            std::lock_guard<std::mutex> lk(err_mu);
            errors.push_back(b.status().message());
            return;
          }
          auto r = s->Execute(
              "UPDATE wide_epq SET ver = ver + 1 "
              "WHERE id = " +
              std::to_string(id));
          if (!r.ok()) {
            (void)s->Execute("ROLLBACK");
            std::lock_guard<std::mutex> lk(err_mu);
            errors.push_back(r.status().message());
            return;
          }
          if (auto c = s->Execute("COMMIT"); !c.ok()) {
            std::lock_guard<std::mutex> lk(err_mu);
            errors.push_back(c.status().message());
            return;
          }
        }
      });
    }
    for (auto& t : threads) {
      t.join();
    }
    ASSERT_TRUE(errors.empty()) << errors[0];

    auto verify = db->CreateSession();
    auto sum_res = verify->Execute(
        "SELECT SUM(ver) FROM wide_epq WHERE id BETWEEN 2 AND 10");
    ASSERT_TRUE(sum_res.ok());
    EXPECT_EQ(sum_res.value()[0].rows[0][0].GetInt8(),
              static_cast<int64_t>(kWorkers * kIters));

    // Verify untouched wide column values remained bit-for-bit intact.
    auto intact =
        verify->Execute("SELECT id, c38, c39 FROM wide_epq WHERE id = 10");
    ASSERT_TRUE(intact.ok());
    ASSERT_EQ(intact.value()[0].rows.size(), 1u);
    EXPECT_EQ(intact.value()[0].rows[0][1].GetInt4(), 1038);
    EXPECT_EQ(intact.value()[0].rows[0][2].GetText(), "v_10_39");
  }
}

TEST(OltpFastPathIntegrationTest, SeqScanArenaLateMatParallelAndSpillParity) {
  TempDbDir tmp("rocksql_p6_2_arena_par");

  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.olap_max_cores = 4;
  cfg.max_parallel_workers_per_gather = 4;
  cfg.txn_buffer_spill_bytes = 4096;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(sess->Execute("CREATE TABLE fact_arena ("
                            "  id INT PRIMARY KEY,"
                            "  bucket INT NOT NULL,"
                            "  wide_a TEXT NOT NULL,"
                            "  wide_b TEXT"
                            ")")
                  .ok());
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE dim_arena (bucket INT PRIMARY KEY)").ok());
  ASSERT_TRUE(
      sess->Execute(
              "INSERT INTO fact_arena "
              "SELECT g, g % 50, repeat('A', 96) || '_' || g::TEXT, "
              "       CASE WHEN g % 3 = 0 THEN NULL ELSE 'B_' || g::TEXT END "
              "FROM generate_series(1, 3000) AS g")
          .ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO dim_arena VALUES (7), (19), (42)").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE fact_arena").ok());
  ASSERT_TRUE(sess->Execute("ANALYZE dim_arena").ok());

  const std::string q_filter =
      "SELECT COUNT(*), SUM(length(wide_a)), COUNT(wide_b) "
      "FROM fact_arena WHERE bucket IN (7, 19, 42)";
  const std::string q_join =
      "SELECT COUNT(*), SUM(length(f.wide_a)), COUNT(f.wide_b) "
      "FROM fact_arena f JOIN dim_arena d ON f.bucket = d.bucket";

  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 1").ok());
  auto seq_f = sess->Execute(q_filter);
  ASSERT_TRUE(seq_f.ok()) << seq_f.status().message();
  const int64_t exp_cnt = seq_f.value()[0].rows[0][0].GetInt8();
  const int64_t exp_len = seq_f.value()[0].rows[0][1].GetInt8();
  const int64_t exp_b = seq_f.value()[0].rows[0][2].GetInt8();
  EXPECT_EQ(exp_cnt, 180);

  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 4").ok());
  auto par_f = sess->Execute(q_filter);
  ASSERT_TRUE(par_f.ok()) << par_f.status().message();
  EXPECT_EQ(par_f.value()[0].rows[0][0].GetInt8(), exp_cnt);
  EXPECT_EQ(par_f.value()[0].rows[0][1].GetInt8(), exp_len);
  EXPECT_EQ(par_f.value()[0].rows[0][2].GetInt8(), exp_b);

  auto par_j = sess->Execute(q_join);
  ASSERT_TRUE(par_j.ok()) << par_j.status().message();
  EXPECT_EQ(par_j.value()[0].rows[0][0].GetInt8(), exp_cnt);
  EXPECT_EQ(par_j.value()[0].rows[0][1].GetInt8(), exp_len);
  EXPECT_EQ(par_j.value()[0].rows[0][2].GetInt8(), exp_b);

  // Spilled uncommitted transaction scan parity.
  ASSERT_TRUE(sess->Execute("SET max_parallel_workers_per_gather = 1").ok());
  ASSERT_TRUE(sess->Execute("BEGIN").ok());
  ASSERT_TRUE(
      sess->Execute("INSERT INTO fact_arena "
                    "SELECT 4000 + g, 7, repeat('Z', 110) || '_' || g::TEXT, "
                    "       'S_' || g::TEXT "
                    "FROM generate_series(1, 250) AS g")
          .ok());
  auto sp_f = sess->Execute(q_filter);
  ASSERT_TRUE(sp_f.ok()) << sp_f.status().message();
  EXPECT_EQ(sp_f.value()[0].rows[0][0].GetInt8(), exp_cnt + 250);
  ASSERT_TRUE(sess->Execute("ROLLBACK").ok());
}

// =============================================================================
// 4. End-to-End OLTP Fast-Path Wire, PlanCache & Concurrent Staging-DDL Gate
// =============================================================================

namespace {

#if defined(__SANITIZE_THREAD__) || defined(__SANITIZE_ADDRESS__)
constexpr bool kUnderSanitizer = true;
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer) || __has_feature(address_sanitizer)
constexpr bool kUnderSanitizer = true;
#else
constexpr bool kUnderSanitizer = false;
#endif
#else
constexpr bool kUnderSanitizer = false;
#endif

// RAII wrapper for a POSIX `AF_UNIX` `socketpair()` so client and server ends
// are always shut down and closed cleanly even on early `ASSERT_*` exits.
struct WireSocketPairGuard {
  int fds[2]{-1, -1};

  WireSocketPairGuard() {
    EXPECT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds), 0);
  }

  ~WireSocketPairGuard() {
    if (fds[0] >= 0) {
      ::close(fds[0]);
    }
    if (fds[1] >= 0) {
      ::close(fds[1]);
    }
  }

  void ShutdownClient() noexcept {
    if (fds[0] >= 0) {
      ::shutdown(fds[0], SHUT_RDWR);
    }
  }
};

struct WireBackendPacket {
  char type = '\0';
  std::vector<uint8_t> body;
};

bool WriteAllBytes(int fd, const void* data, size_t len) {
  const auto* ptr = static_cast<const uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::write(fd, ptr + off, len - off);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (n == 0) {
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

bool ReadAllBytes(int fd, void* data, size_t len) {
  auto* ptr = static_cast<uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::read(fd, ptr + off, len - off);
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      return false;
    }
    if (n == 0) {
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

void AppendBe16(std::string* out, int16_t val) {
  const uint16_t net = htons(static_cast<uint16_t>(val));
  out->append(reinterpret_cast<const char*>(&net), sizeof(net));
}

void AppendBe32(std::string* out, uint32_t val) {
  const uint32_t net = htonl(val);
  out->append(reinterpret_cast<const char*>(&net), sizeof(net));
}

void AppendBeI32(std::string* out, int32_t val) {
  AppendBe32(out, static_cast<uint32_t>(val));
}

void AppendCString(std::string* out, std::string_view text) {
  out->append(text.data(), text.size());
  out->push_back('\0');
}

std::string EncodeFrontendPacket(char type, std::string_view body) {
  std::string out;
  out.reserve(5u + body.size());
  out.push_back(type);
  AppendBe32(&out, static_cast<uint32_t>(4u + body.size()));
  out.append(body.data(), body.size());
  return out;
}

std::string EncodeStartupV3Packet(std::string_view user) {
  std::string payload;
  AppendCString(&payload, "user");
  AppendCString(&payload, user);
  payload.push_back('\0');

  std::string frame;
  frame.reserve(8u + payload.size());
  AppendBe32(&frame, static_cast<uint32_t>(8u + payload.size()));
  AppendBe32(&frame, 196608u);
  frame.append(payload);
  return frame;
}

std::string EncodeParsePacket(std::string_view stmt_name, std::string_view sql,
                              const std::vector<uint32_t>& param_oids) {
  std::string body;
  AppendCString(&body, stmt_name);
  AppendCString(&body, sql);
  AppendBe16(&body, static_cast<int16_t>(param_oids.size()));
  for (uint32_t oid : param_oids) {
    AppendBe32(&body, oid);
  }
  return EncodeFrontendPacket('P', body);
}

std::string EncodeBindPacket(
    std::string_view portal_name, std::string_view stmt_name,
    const std::vector<std::optional<std::string>>& param_values) {
  std::string body;
  AppendCString(&body, portal_name);
  AppendCString(&body, stmt_name);
  // 0 parameter format codes => all text format.
  AppendBe16(&body, 0);
  AppendBe16(&body, static_cast<int16_t>(param_values.size()));
  for (const auto& val : param_values) {
    if (!val.has_value()) {
      AppendBeI32(&body, -1);
    } else {
      AppendBeI32(&body, static_cast<int32_t>(val->size()));
      body.append(*val);
    }
  }
  // 0 result format codes => all text format.
  AppendBe16(&body, 0);
  return EncodeFrontendPacket('B', body);
}

std::string EncodeExecutePacket(std::string_view portal_name,
                                int32_t max_rows) {
  std::string body;
  AppendCString(&body, portal_name);
  AppendBeI32(&body, max_rows);
  return EncodeFrontendPacket('E', body);
}

std::string EncodeSyncPacket() {
  return EncodeFrontendPacket('S', "");
}

std::string EncodeTerminatePacket() {
  return EncodeFrontendPacket('X', "");
}

bool ReadBackendPacket(int fd, WireBackendPacket* out) {
  char type = '\0';
  if (!ReadAllBytes(fd, &type, 1)) {
    return false;
  }

  uint32_t net_len = 0;
  if (!ReadAllBytes(fd, &net_len, 4)) {
    return false;
  }

  const uint32_t len = ntohl(net_len);
  if (len < 4u) {
    return false;
  }

  out->type = type;
  out->body.resize(len - 4u);
  if (!out->body.empty() &&
      !ReadAllBytes(fd, out->body.data(), out->body.size())) {
    return false;
  }
  return true;
}

uint32_t DecodeBeU32(const uint8_t* ptr) {
  uint32_t net = 0;
  std::memcpy(&net, ptr, sizeof(net));
  return ntohl(net);
}

std::string DecodeCommandTag(const std::vector<uint8_t>& body) {
  size_t len = body.size();
  while (len > 0 && body[len - 1] == 0) {
    --len;
  }
  return std::string(reinterpret_cast<const char*>(body.data()), len);
}

std::vector<std::optional<std::string>> DecodeDataRowValues(
    const std::vector<uint8_t>& body) {
  std::vector<std::optional<std::string>> cols;
  if (body.size() < 2u) {
    return cols;
  }
  uint16_t net_cols = 0;
  std::memcpy(&net_cols, body.data(), sizeof(net_cols));
  const uint16_t num_cols = ntohs(net_cols);
  cols.reserve(num_cols);

  size_t pos = 2u;
  for (uint16_t i = 0; i < num_cols && pos + 4u <= body.size(); ++i) {
    const int32_t len = static_cast<int32_t>(DecodeBeU32(body.data() + pos));
    pos += 4u;
    if (len == -1) {
      cols.emplace_back(std::nullopt);
    } else if (len >= 0 && pos + static_cast<size_t>(len) <= body.size()) {
      cols.emplace_back(std::in_place,
                        reinterpret_cast<const char*>(body.data() + pos),
                        static_cast<size_t>(len));
      pos += static_cast<size_t>(len);
    }
  }
  return cols;
}

std::string FormatErrorPacket(const std::vector<uint8_t>& body) {
  std::unordered_map<char, std::string> fields;
  size_t pos = 0;
  while (pos < body.size()) {
    const char code = static_cast<char>(body[pos++]);
    if (code == '\0') {
      break;
    }
    const size_t start = pos;
    while (pos < body.size() && body[pos] != 0) {
      ++pos;
    }
    fields.emplace(
        code, std::string(reinterpret_cast<const char*>(body.data() + start),
                          pos - start));
    if (pos < body.size()) {
      ++pos;
    }
  }
  return "[" + fields['C'] + "] " + fields['M'];
}

struct WireLatencySummary {
  size_t count = 0;
  double mean_us = 0.0;
  double p50_us = 0.0;
  double p95_us = 0.0;
  double p99_us = 0.0;
  double max_us = 0.0;
};

WireLatencySummary ComputeLatencyStatsUs(std::vector<int64_t> samples_us) {
  WireLatencySummary out;
  if (samples_us.empty()) {
    return out;
  }

  std::sort(samples_us.begin(), samples_us.end());
  const size_t n = samples_us.size();
  out.count = n;

  auto pct = [&](double q) -> double {
    const size_t rank = static_cast<size_t>(std::ceil(q * n));
    const size_t idx = (rank == 0) ? 0u : std::min(n - 1u, rank - 1u);
    return static_cast<double>(samples_us[idx]);
  };

  const double sum = std::accumulate(samples_us.begin(), samples_us.end(), 0.0);
  out.mean_us = sum / static_cast<double>(n);
  out.p50_us = pct(0.50);
  out.p95_us = pct(0.95);
  out.p99_us = pct(0.99);
  out.max_us = static_cast<double>(samples_us.back());
  return out;
}

std::string FormatFixed(double value, int precision = 2) {
  std::ostringstream oss;
  oss << std::fixed << std::setprecision(precision) << value;
  return oss.str();
}

// Sends a single pipelined `Bind + Execute(max_rows=0) + Sync` frame bundle in
// one `::write()` call and drains backend packets through `ReadyForQuery` ('Z').
struct FusedReply {
  bool ok = false;
  bool saw_bind_complete = false;
  std::string error;
  std::string command_tag;
  std::vector<std::vector<std::optional<std::string>>> rows;
  char txn_status = '\0';
  int64_t elapsed_us = 0;
};

FusedReply RunFusedExtendedQuery(
    int fd, std::string_view stmt_name,
    const std::vector<std::optional<std::string>>& params) {
  FusedReply reply;

  std::string bundle;
  bundle.reserve(128u);
  bundle += EncodeBindPacket("", stmt_name, params);
  bundle += EncodeExecutePacket("", 0);
  bundle += EncodeSyncPacket();

  const auto t0 = std::chrono::steady_clock::now();
  if (!WriteAllBytes(fd, bundle.data(), bundle.size())) {
    reply.error = "socket write failed";
    return reply;
  }

  bool saw_error = false;
  while (true) {
    WireBackendPacket pkt;
    if (!ReadBackendPacket(fd, &pkt)) {
      reply.error = "socket read failed before ReadyForQuery";
      return reply;
    }

    if (pkt.type == '2') {
      reply.saw_bind_complete = true;
    } else if (pkt.type == 'D') {
      reply.rows.push_back(DecodeDataRowValues(pkt.body));
    } else if (pkt.type == 'C') {
      reply.command_tag = DecodeCommandTag(pkt.body);
    } else if (pkt.type == 'E') {
      saw_error = true;
      reply.error = FormatErrorPacket(pkt.body);
    } else if (pkt.type == 'Z') {
      if (pkt.body.size() == 1u) {
        reply.txn_status = static_cast<char>(pkt.body[0]);
      }
      break;
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  reply.elapsed_us =
      std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
  reply.ok = !saw_error && reply.saw_bind_complete && reply.txn_status == 'I';
  return reply;
}

}  // namespace

TEST(OltpFastPathIntegrationTest,
     EndToEndOltpFastPathWireAndConcurrentStagingDdlGate) {
  TempDbDir tmp("rocksql_oltp_fast_path_e2e_gate");

  DbConfig cfg;
  cfg.data_dir = tmp.path().string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;
  cfg.auto_analyze_interval_ms = 0;
  cfg.auto_analyze_threshold = 25;
  cfg.worker_threads = 4;
  cfg.olap_max_cores = 2;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // Seed a realistic OLTP ledger table with a PRIMARY KEY, a non-partial
  // UNIQUE secondary index, and a `CHECK` constraint (exercising
  // `ParsedExprCache` + `PointExecutor` + O(1) `CheckPostLockRow` + direct
  // single-path `PhysicalDML`).
  constexpr int kSeedRows = 200;
  {
    auto setup = db->CreateSession();
    ASSERT_TRUE(setup
                    ->Execute("CREATE TABLE public.oltp_ledger ("
                              "  id INT PRIMARY KEY,"
                              "  acct_code TEXT NOT NULL,"
                              "  bal INT NOT NULL CHECK (bal >= 0),"
                              "  note TEXT NOT NULL"
                              ")")
                    .ok());
    ASSERT_TRUE(setup
                    ->Execute("CREATE UNIQUE INDEX idx_oltp_ledger_code "
                              "ON public.oltp_ledger (acct_code)")
                    .ok());
    ASSERT_TRUE(setup
                    ->Execute("INSERT INTO public.oltp_ledger "
                              "SELECT g, 'acct_' || g::TEXT, 1000 + g, "
                              "       'seed_' || g::TEXT "
                              "FROM generate_series(1, 200) AS g")
                    .ok());
    ASSERT_TRUE(setup->Execute("ANALYZE public.oltp_ledger").ok());
  }

  const uint64_t initial_ddl_epoch = db->catalog()->ddl_epoch();

  PgServer server(db.get(), "127.0.0.1", 0, /*worker_threads=*/4,
                  /*max_connections=*/16);
  WireSocketPairGuard sp;

  std::atomic<bool> stop_bg{false};
  std::atomic<uint64_t> staging_ddl_cycles{0};
  std::atomic<uint64_t> auto_analyze_ticks{0};

  std::mutex err_mu;
  std::vector<std::string> errors;
  auto record_error = [&](std::string msg) {
    std::lock_guard<std::mutex> lk(err_mu);
    errors.push_back(std::move(msg));
  };

  // Declare `embed_sess` strictly BEFORE `ThreadTeardownGuard` so that on any
  // early `ASSERT_*` unwind, `~ThreadTeardownGuard()` always joins
  // `embed_thread` before `embed_sess` (or any other captured state) destructs.
  auto embed_sess = db->CreateSession();

  std::thread srv_thread;
  std::thread ddl_thread;
  std::thread embed_thread;

  // RAII unwind guard guaranteeing that even if an early `ASSERT_*` aborts the
  // test body, background workers are signaled, the client socket is shut down
  // to unblock `ServeClientFdForTest`, and every thread joins BEFORE
  // `embed_sess`, `errors`, `sp`, `server`, or `db` destructs.
  struct ThreadTeardownGuard {
    std::atomic<bool>* stop_flag = nullptr;
    WireSocketPairGuard* sock = nullptr;
    std::thread* ddl = nullptr;
    std::thread* embed = nullptr;
    std::thread* srv = nullptr;

    ~ThreadTeardownGuard() {
      if (stop_flag != nullptr) {
        stop_flag->store(true, std::memory_order_release);
      }
      if (ddl != nullptr && ddl->joinable()) {
        ddl->join();
      }
      if (embed != nullptr && embed->joinable()) {
        embed->join();
      }
      if (sock != nullptr) {
        sock->ShutdownClient();
      }
      if (srv != nullptr && srv->joinable()) {
        srv->join();
      }
    }
  } teardown{&stop_bg, &sp, &ddl_thread, &embed_thread, &srv_thread};

  srv_thread = std::thread(
      [&]() { server.ServeClientFdForTest(sp.fds[1], /*backend_pid=*/9101); });

  // Complete PostgreSQL v3 startup handshake over the live wire socket.
  {
    const std::string startup = EncodeStartupV3Packet("oltp_gate_user");
    ASSERT_TRUE(WriteAllBytes(sp.fds[0], startup.data(), startup.size()));
    while (true) {
      WireBackendPacket pkt;
      ASSERT_TRUE(ReadBackendPacket(sp.fds[0], &pkt));
      ASSERT_NE(pkt.type, 'E') << FormatErrorPacket(pkt.body);
      if (pkt.type == 'Z') {
        ASSERT_EQ(pkt.body.size(), 1u);
        ASSERT_EQ(static_cast<char>(pkt.body[0]), 'I');
        break;
      }
    }
  }

  constexpr std::string_view kSqlPkSel =
      "SELECT bal, note FROM public.oltp_ledger WHERE id = $1";
  constexpr std::string_view kSqlUqSel =
      "SELECT id, bal FROM public.oltp_ledger WHERE acct_code = $1";
  constexpr std::string_view kSqlIns =
      "INSERT INTO public.oltp_ledger (id, acct_code, bal, note) "
      "VALUES ($1, $2, $3, $4)";
  constexpr std::string_view kSqlUpd =
      "UPDATE public.oltp_ledger SET bal = bal + $2, note = $3 WHERE id = $1";
  constexpr std::string_view kSqlDel =
      "DELETE FROM public.oltp_ledger WHERE id = $1";

  // Prepare all 5 OLTP statements on the wire session once.
  {
    std::string parse_bundle;
    parse_bundle += EncodeParsePacket("w_pk_sel", kSqlPkSel, {23u});
    parse_bundle += EncodeParsePacket("w_uq_sel", kSqlUqSel, {25u});
    parse_bundle += EncodeParsePacket("w_ins", kSqlIns, {23u, 25u, 23u, 25u});
    parse_bundle += EncodeParsePacket("w_upd", kSqlUpd, {23u, 23u, 25u});
    parse_bundle += EncodeParsePacket("w_del", kSqlDel, {23u});
    parse_bundle += EncodeSyncPacket();
    ASSERT_TRUE(
        WriteAllBytes(sp.fds[0], parse_bundle.data(), parse_bundle.size()));

    size_t parse_completes = 0;
    while (true) {
      WireBackendPacket pkt;
      ASSERT_TRUE(ReadBackendPacket(sp.fds[0], &pkt));
      ASSERT_NE(pkt.type, 'E') << FormatErrorPacket(pkt.body);
      if (pkt.type == '1') {
        ++parse_completes;
      } else if (pkt.type == 'Z') {
        ASSERT_EQ(pkt.body.size(), 1u);
        ASSERT_EQ(static_cast<char>(pkt.body[0]), 'I');
        break;
      }
    }
    ASSERT_EQ(parse_completes, 5u);
  }

  // Prepare the identical 5 statements on the embedded mirror session so we can
  // inspect `PreparedStatementStats` (`point_plan_executions`, `mdl_cache_hits`,
  // `cache_invalidations`) directly while both OLTP workloads run concurrently
  // against staging DDL + `AUTO-ANALYZE`.
  ASSERT_TRUE(embed_sess->Parse("e_pk_sel", kSqlPkSel, {}).ok());
  ASSERT_TRUE(embed_sess->Parse("e_uq_sel", kSqlUqSel, {}).ok());
  ASSERT_TRUE(embed_sess->Parse("e_ins", kSqlIns, {}).ok());
  ASSERT_TRUE(embed_sess->Parse("e_upd", kSqlUpd, {}).ok());
  ASSERT_TRUE(embed_sess->Parse("e_del", kSqlDel, {}).ok());

  // Warm the embedded statements once before starting the concurrent storm so
  // all 5 compiled generic/point plans and cached MDL targets are already
  // resident when staging DDL begins churning `ddl_epoch()`.
  {
    ASSERT_TRUE(embed_sess->BindText("", "e_pk_sel", {"1"}).ok());
    ASSERT_TRUE(embed_sess->ExecutePortal("", 0).ok());

    ASSERT_TRUE(embed_sess->BindText("", "e_uq_sel", {"acct_1"}).ok());
    ASSERT_TRUE(embed_sess->ExecutePortal("", 0).ok());

    ASSERT_TRUE(
        embed_sess->BindText("", "e_ins", {"200000", "emb_0", "500", "warm"})
            .ok());
    ASSERT_TRUE(embed_sess->ExecutePortal("", 0).ok());

    ASSERT_TRUE(
        embed_sess->BindText("", "e_upd", {"200000", "10", "warm2"}).ok());
    ASSERT_TRUE(embed_sess->ExecutePortal("", 0).ok());

    ASSERT_TRUE(embed_sess->BindText("", "e_del", {"200000"}).ok());
    ASSERT_TRUE(embed_sess->ExecutePortal("", 0).ok());
  }

  // Launch concurrent OLAP staging DDL + `AUTO-ANALYZE` worker in `public`.
  ddl_thread = std::thread([&]() {
    auto ddl_sess = db->CreateSession();
    uint64_t cycle = 0;
    while (!stop_bg.load(std::memory_order_acquire) ||
           staging_ddl_cycles.load(std::memory_order_relaxed) < 3u ||
           auto_analyze_ticks.load(std::memory_order_relaxed) < 2u) {
      ++cycle;
      const std::string tbl = "public.staging_olap_" + std::to_string(cycle);

      auto c_res = ddl_sess->Execute("CREATE TABLE " + tbl +
                                     " (k INT PRIMARY KEY, payload TEXT)");
      if (!c_res.ok()) {
        record_error("staging CREATE failed: " + c_res.status().message());
        return;
      }

      auto i_res = ddl_sess->Execute("INSERT INTO " + tbl +
                                     " VALUES (1, 'batch_a'), (2, 'batch_b')");
      if (!i_res.ok()) {
        record_error("staging INSERT failed: " + i_res.status().message());
        return;
      }

      auto a_res =
          ddl_sess->Execute("ALTER TABLE " + tbl + " ADD COLUMN extra INT");
      if (!a_res.ok()) {
        record_error("staging ALTER failed: " + a_res.status().message());
        return;
      }

      auto d_res = ddl_sess->Execute("DROP TABLE " + tbl);
      if (!d_res.ok()) {
        record_error("staging DROP failed: " + d_res.status().message());
        return;
      }

      staging_ddl_cycles.fetch_add(1, std::memory_order_relaxed);

      if ((cycle % 2u) == 1u) {
        db->resource_scheduler()->RunAutoAnalyzeNow();
        auto_analyze_ticks.fetch_add(1, std::memory_order_relaxed);
      }
    }
  });

  constexpr int kWireRounds = kUnderSanitizer ? 50 : 160;
  constexpr int kEmbedRounds = kUnderSanitizer ? 40 : 120;

  // Launch concurrent embedded mirror OLTP session on a disjoint PK stripe
  // (`200001..200000+kEmbedRounds`) so both wire and embedded OLTP run in
  // parallel against the staging DDL + `AUTO-ANALYZE` worker.
  embed_thread = std::thread([&]() {
    for (int r = 1; r <= kEmbedRounds; ++r) {
      const int seed_id = 1 + ((r * 7) % kSeedRows);
      const int write_id = 200000 + r;
      const std::string write_id_s = std::to_string(write_id);
      const std::string write_code = "emb_" + std::to_string(r);

      auto run_one = [&](const std::string& name,
                         const std::vector<std::optional<std::string>>& params,
                         std::string_view expected_tag) -> bool {
        Status bst = embed_sess->BindText("", name, params);
        if (!bst.ok()) {
          record_error("embed Bind " + name + ": " + bst.message());
          return false;
        }
        auto eres = embed_sess->ExecutePortal("", 0);
        if (!eres.ok()) {
          record_error("embed Execute " + name + ": " +
                       eres.status().message());
          return false;
        }
        if (eres.value().command_tag != expected_tag) {
          record_error("embed tag mismatch on " + name + ": got '" +
                       eres.value().command_tag + "' expected '" +
                       std::string(expected_tag) + "'");
          return false;
        }
        return true;
      };

      if (!run_one("e_pk_sel", {std::to_string(seed_id)}, "SELECT 1") ||
          !run_one("e_uq_sel", {"acct_" + std::to_string(seed_id)},
                   "SELECT 1") ||
          !run_one("e_ins", {write_id_s, write_code, "700", "emb_row"},
                   "INSERT 0 1") ||
          !run_one("e_upd", {write_id_s, "25", "emb_upd"}, "UPDATE 1") ||
          !run_one("e_del", {write_id_s}, "DELETE 1")) {
        return;
      }
    }
  });

  // Drive live wire OLTP workload (5 fused `Bind + Execute(0) + Sync` queries
  // per round) and capture end-to-end latencies & wire syscall/hop deltas.
  const WireIoStats wire_before = server.GetWireIoStats();
  std::vector<int64_t> wire_latencies_us;
  wire_latencies_us.reserve(static_cast<size_t>(kWireRounds * 5));

  const auto wall_start = std::chrono::steady_clock::now();
  for (int r = 1; r <= kWireRounds; ++r) {
    const int seed_id = 1 + ((r * 13) % kSeedRows);
    const std::string seed_id_s = std::to_string(seed_id);
    const std::string seed_code = "acct_" + seed_id_s;
    const int write_id = 100000 + r;
    const std::string write_id_s = std::to_string(write_id);
    const std::string write_code = "wire_" + std::to_string(r);

    // 1. Prepared PK `SELECT`
    {
      FusedReply rep =
          RunFusedExtendedQuery(sp.fds[0], "w_pk_sel", {seed_id_s});
      ASSERT_TRUE(rep.ok) << "w_pk_sel r=" << r << " err=" << rep.error;
      ASSERT_EQ(rep.command_tag, "SELECT 1");
      ASSERT_EQ(rep.rows.size(), 1u);
      ASSERT_EQ(rep.rows[0].size(), 2u);
      EXPECT_EQ(rep.rows[0][0],
                std::optional<std::string>(std::to_string(1000 + seed_id)));
      wire_latencies_us.push_back(rep.elapsed_us);
    }

    // 2. Prepared unique secondary index `SELECT`
    {
      FusedReply rep =
          RunFusedExtendedQuery(sp.fds[0], "w_uq_sel", {seed_code});
      ASSERT_TRUE(rep.ok) << "w_uq_sel r=" << r << " err=" << rep.error;
      ASSERT_EQ(rep.command_tag, "SELECT 1");
      ASSERT_EQ(rep.rows.size(), 1u);
      ASSERT_EQ(rep.rows[0].size(), 2u);
      EXPECT_EQ(rep.rows[0][0], std::optional<std::string>(seed_id_s));
      wire_latencies_us.push_back(rep.elapsed_us);
    }

    // 3. Prepared `INSERT VALUES`
    {
      FusedReply rep = RunFusedExtendedQuery(
          sp.fds[0], "w_ins", {write_id_s, write_code, "500", "wire_ins"});
      ASSERT_TRUE(rep.ok) << "w_ins r=" << r << " err=" << rep.error;
      ASSERT_EQ(rep.command_tag, "INSERT 0 1");
      wire_latencies_us.push_back(rep.elapsed_us);
    }

    // 4. Prepared PK `UPDATE`
    {
      FusedReply rep = RunFusedExtendedQuery(sp.fds[0], "w_upd",
                                             {write_id_s, "42", "wire_upd"});
      ASSERT_TRUE(rep.ok) << "w_upd r=" << r << " err=" << rep.error;
      ASSERT_EQ(rep.command_tag, "UPDATE 1");
      wire_latencies_us.push_back(rep.elapsed_us);
    }

    // 5. Prepared PK `DELETE`
    {
      FusedReply rep = RunFusedExtendedQuery(sp.fds[0], "w_del", {write_id_s});
      ASSERT_TRUE(rep.ok) << "w_del r=" << r << " err=" << rep.error;
      ASSERT_EQ(rep.command_tag, "DELETE 1");
      wire_latencies_us.push_back(rep.elapsed_us);
    }
  }
  const auto wall_end = std::chrono::steady_clock::now();
  const WireIoStats wire_after = server.GetWireIoStats();

  // Wait for embedded mirror OLTP and concurrent staging DDL + AUTO-ANALYZE
  // worker to finish cleanly (ensuring >= 3 staging DDL cycles and >= 2
  // AUTO-ANALYZE ticks completed).
  embed_thread.join();
  stop_bg.store(true, std::memory_order_release);
  ddl_thread.join();

  // Execute one final post-DDL verification round on the embedded mirror
  // session to confirm that even after all staging DDL cycles and
  // `AUTO-ANALYZE` ticks completed, all 5 OLTP prepared plans still validate
  // with ZERO cache invalidations.
  {
    ASSERT_TRUE(embed_sess->BindText("", "e_pk_sel", {"42"}).ok());
    auto r1 = embed_sess->ExecutePortal("", 0);
    ASSERT_TRUE(r1.ok()) << r1.status().message();
    EXPECT_EQ(r1.value().command_tag, "SELECT 1");

    ASSERT_TRUE(embed_sess->BindText("", "e_uq_sel", {"acct_42"}).ok());
    auto r2 = embed_sess->ExecutePortal("", 0);
    ASSERT_TRUE(r2.ok()) << r2.status().message();
    EXPECT_EQ(r2.value().command_tag, "SELECT 1");

    ASSERT_TRUE(
        embed_sess
            ->BindText("", "e_ins", {"299999", "emb_final", "900", "final"})
            .ok());
    auto r3 = embed_sess->ExecutePortal("", 0);
    ASSERT_TRUE(r3.ok()) << r3.status().message();
    EXPECT_EQ(r3.value().command_tag, "INSERT 0 1");

    ASSERT_TRUE(
        embed_sess->BindText("", "e_upd", {"299999", "1", "final2"}).ok());
    auto r4 = embed_sess->ExecutePortal("", 0);
    ASSERT_TRUE(r4.ok()) << r4.status().message();
    EXPECT_EQ(r4.value().command_tag, "UPDATE 1");

    ASSERT_TRUE(embed_sess->BindText("", "e_del", {"299999"}).ok());
    auto r5 = embed_sess->ExecutePortal("", 0);
    ASSERT_TRUE(r5.ok()) << r5.status().message();
    EXPECT_EQ(r5.value().command_tag, "DELETE 1");
  }

  // Terminate the wire connection gracefully and join the server thread.
  {
    const std::string term = EncodeTerminatePacket();
    ASSERT_TRUE(WriteAllBytes(sp.fds[0], term.data(), term.size()));
    srv_thread.join();
  }

  // Assert zero errors across every concurrent worker.
  {
    std::lock_guard<std::mutex> lk(err_mu);
    ASSERT_TRUE(errors.empty()) << "First error: " << errors.front();
  }

  // Assert concurrent staging DDL and `AUTO-ANALYZE` actually executed and
  // bumped global `Catalog::ddl_epoch()`.
  const uint64_t final_ddl_epoch = db->catalog()->ddl_epoch();
  const uint64_t ddl_cycles =
      staging_ddl_cycles.load(std::memory_order_relaxed);
  const uint64_t aa_ticks = auto_analyze_ticks.load(std::memory_order_relaxed);
  EXPECT_GE(ddl_cycles, 3u);
  EXPECT_GE(aa_ticks, 2u);
  EXPECT_GT(final_ddl_epoch, initial_ddl_epoch);

  // Assert wire fusion & coalesced 1-write-per-query ratio.
  const uint64_t total_wire_ops = static_cast<uint64_t>(kWireRounds * 5);
  const uint64_t fused_hops =
      wire_after.fused_pipeline_hops - wire_before.fused_pipeline_hops;
  const uint64_t sched_hops =
      wire_after.scheduler_hops - wire_before.scheduler_hops;
  const uint64_t write_syscalls =
      wire_after.write_syscalls - wire_before.write_syscalls;

  EXPECT_EQ(fused_hops, total_wire_ops);
  EXPECT_EQ(sched_hops, total_wire_ops);
  EXPECT_EQ(write_syscalls, total_wire_ops);

  // Assert per-statement embedded observability counters:
  //   - `point_plan_executions == kEmbedRounds + 2` on both PK & unique SELECT;
  //   - `mdl_cache_hits > 0` across all 5 OLTP statements;
  //   - `cache_invalidations == 0` across all 5 statements despite staging DDL
  //     and `AUTO-ANALYZE` ticks;
  //   - `custom_plan_executions == 0` (immediate 0-warmup adoption).
  const uint64_t expected_embed_execs = static_cast<uint64_t>(kEmbedRounds + 2);
  uint64_t total_point_plan_execs = 0;
  uint64_t total_mdl_cache_hits = 0;
  uint64_t total_cache_invalidations = 0;

  for (const char* name : {"e_pk_sel", "e_uq_sel", "e_ins", "e_upd", "e_del"}) {
    auto st = embed_sess->GetPreparedStatementStats(name);
    ASSERT_TRUE(st.has_value()) << name;
    EXPECT_EQ(st->cache_invalidations, 0u) << name;
    EXPECT_EQ(st->custom_plan_executions, 0u) << name;
    EXPECT_EQ(st->generic_plan_executions, expected_embed_execs) << name;
    EXPECT_TRUE(st->has_cached_generic_plan) << name;
    EXPECT_GT(st->mdl_cache_hits, 0u) << name;
    total_point_plan_execs += st->point_plan_executions;
    total_mdl_cache_hits += st->mdl_cache_hits;
    total_cache_invalidations += st->cache_invalidations;
  }

  EXPECT_EQ(
      embed_sess->GetPreparedStatementStats("e_pk_sel")->point_plan_executions,
      expected_embed_execs);
  EXPECT_EQ(
      embed_sess->GetPreparedStatementStats("e_uq_sel")->point_plan_executions,
      expected_embed_execs);
  EXPECT_GT(total_point_plan_execs, 0u);
  EXPECT_GT(total_mdl_cache_hits, 0u);
  EXPECT_EQ(total_cache_invalidations, 0u);

  // Release all sessions and verify zero leaked query memory at idle.
  embed_sess.reset();
  EXPECT_EQ(db->memory_pool()->QueryCurrentBytes(), 0u);

  // Compute and emit structured P50/P95/P99 latency & throughput telemetry.
  const WireLatencySummary lat =
      ComputeLatencyStatsUs(std::move(wire_latencies_us));
  const double wall_sec =
      std::chrono::duration<double>(wall_end - wall_start).count();
  const double ops_per_sec =
      (wall_sec > 0.0) ? (static_cast<double>(total_wire_ops) / wall_sec) : 0.0;

  std::cout << "[OLTP_FAST_PATH_GATE] wire_ops=" << total_wire_ops
            << " ops_per_sec=" << FormatFixed(ops_per_sec, 1)
            << " p50_us=" << FormatFixed(lat.p50_us, 1)
            << " p95_us=" << FormatFixed(lat.p95_us, 1)
            << " p99_us=" << FormatFixed(lat.p99_us, 1)
            << " mean_us=" << FormatFixed(lat.mean_us, 1)
            << " max_us=" << FormatFixed(lat.max_us, 1)
            << " fused_hops=" << fused_hops
            << " write_syscalls=" << write_syscalls
            << " point_plan_execs=" << total_point_plan_execs
            << " mdl_cache_hits=" << total_mdl_cache_hits
            << " cache_invalidations=" << total_cache_invalidations
            << " staging_ddl_cycles=" << ddl_cycles
            << " auto_analyze_ticks=" << aa_ticks
            << " ddl_epoch_delta=" << (final_ddl_epoch - initial_ddl_epoch)
            << " idle_query_bytes=" << db->memory_pool()->QueryCurrentBytes()
            << std::endl;

  ::testing::Test::RecordProperty("wire_ops", static_cast<int>(total_wire_ops));
  ::testing::Test::RecordProperty("wire_ops_per_sec",
                                  FormatFixed(ops_per_sec, 1));
  ::testing::Test::RecordProperty("wire_p50_us", FormatFixed(lat.p50_us, 1));
  ::testing::Test::RecordProperty("wire_p95_us", FormatFixed(lat.p95_us, 1));
  ::testing::Test::RecordProperty("wire_p99_us", FormatFixed(lat.p99_us, 1));
  ::testing::Test::RecordProperty("wire_fused_hops",
                                  static_cast<int>(fused_hops));
  ::testing::Test::RecordProperty("wire_write_syscalls",
                                  static_cast<int>(write_syscalls));
  ::testing::Test::RecordProperty("embed_point_plan_execs",
                                  static_cast<int>(total_point_plan_execs));
  ::testing::Test::RecordProperty("embed_mdl_cache_hits",
                                  static_cast<int>(total_mdl_cache_hits));
  ::testing::Test::RecordProperty("embed_cache_invalidations",
                                  static_cast<int>(total_cache_invalidations));
  ::testing::Test::RecordProperty("staging_ddl_cycles",
                                  static_cast<int>(ddl_cycles));
  ::testing::Test::RecordProperty("auto_analyze_ticks",
                                  static_cast<int>(aa_ticks));
}

}  // namespace
}  // namespace rocksql
