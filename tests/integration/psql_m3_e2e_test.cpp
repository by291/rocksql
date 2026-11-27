// =============================================================================
// tests/integration/psql_m3_e2e_test.cpp — Live `psql` & Wire M3 E2E Tests
// =============================================================================

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "server/database.hpp"
#include "server/pg_server.hpp"

using namespace rocksql;

namespace {

// RAII socket file descriptor guard so early ASSERT_* exits never leak FDs.
struct ScopedFd {
  int fd = -1;

  explicit ScopedFd(int f) noexcept : fd(f) {}
  ~ScopedFd() { Close(); }

  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;

  void Close() noexcept {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
};

std::string FindPsqlBinary() {
  const std::vector<std::string> candidates = {
      "/opt/homebrew/opt/postgresql@18/bin/psql",
      "/usr/local/opt/postgresql@18/bin/psql",
      "/opt/homebrew/bin/psql",
      "/usr/local/bin/psql",
      "/usr/bin/psql",
  };
  for (const auto& path : candidates) {
    if (::access(path.c_str(), X_OK) == 0) {
      return path;
    }
  }

  const char* path_env = std::getenv("PATH");
  if (path_env != nullptr) {
    std::stringstream ss(path_env);
    std::string dir;
    while (std::getline(ss, dir, ':')) {
      if (dir.empty()) continue;
      std::filesystem::path candidate = std::filesystem::path(dir) / "psql";
      if (::access(candidate.c_str(), X_OK) == 0) {
        return candidate.string();
      }
    }
  }
  return "";
}

std::pair<int, std::string> RunPsql(uint16_t port, const std::string& sql) {
  static std::atomic<uint64_t> seq{0};
  const std::string psql = FindPsqlBinary();
  if (psql.empty()) {
    return {-1, "psql binary not found"};
  }

  std::filesystem::path sql_file =
      std::filesystem::temp_directory_path() /
      ("rocksql_psql_m3_in_" + std::to_string(::getpid()) + "_" +
       std::to_string(seq.fetch_add(1)) + ".sql");
  {
    std::ofstream ofs(sql_file, std::ios::binary);
    ofs << sql << "\n";
  }

  std::string cmd = "\"" + psql + "\" -X -h 127.0.0.1 -p " +
                    std::to_string(port) + " -At -F '|' < \"" +
                    sql_file.string() + "\" 2>&1";

  FILE* pipe = ::popen(cmd.c_str(), "r");
  if (pipe == nullptr) {
    std::error_code ec;
    std::filesystem::remove(sql_file, ec);
    return {-1, "popen failed"};
  }

  std::string output;
  std::array<char, 4096> buf{};
  while (true) {
    size_t n = std::fread(buf.data(), 1, buf.size(), pipe);
    if (n > 0) {
      output.append(buf.data(), n);
    }
    if (n < buf.size()) {
      break;
    }
  }

  int status = ::pclose(pipe);
  std::error_code ec;
  std::filesystem::remove(sql_file, ec);

  int exit_code = -1;
  if (WIFEXITED(status)) {
    exit_code = WEXITSTATUS(status);
  }
  return {exit_code, output};
}

struct ScopedTempDir {
  std::filesystem::path path;

  explicit ScopedTempDir(const std::string& name)
      : path(std::filesystem::temp_directory_path() / name) {
    std::filesystem::remove_all(path);
  }

  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

}  // namespace

TEST(PsqlM3E2ETest, AnalyticalJoinAggSortLimitAnalyzeExplainAnalyzeViaPsql) {
  ASSERT_FALSE(FindPsqlBinary().empty()) << "psql must be installed";

  ScopedTempDir tmp("rocksql_psql_m3_e2e");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  PgServer srv(db.get(), "127.0.0.1", 0);
  ASSERT_TRUE(srv.Start().ok());
  const uint16_t port = srv.bound_port();
  ASSERT_NE(port, 0);

  // 1. Create M3 typed tables (NUMERIC(10,2), DATE, TIMESTAMP), insert rows
  //    including NULLs, and verify exact PG wire text formatting.
  auto [rc1, out1] = RunPsql(
      port,
      "CREATE TABLE customers ("
      "  id INT PRIMARY KEY,"
      "  name TEXT,"
      "  tier TEXT,"
      "  signup_ts TIMESTAMP"
      ");\n"
      "CREATE TABLE orders ("
      "  id INT PRIMARY KEY,"
      "  cust_id INT,"
      "  amount NUMERIC(10, 2),"
      "  order_date DATE"
      ");\n"
      "INSERT INTO customers VALUES "
      "  (1, 'Alice', 'gold', '2025-01-15 09:30:00'),"
      "  (2, 'Bob', NULL, '2025-02-20 14:15:30.5'),"
      "  (3, 'Charlie', 'silver', '2025-03-10 08:00:00'),"
      "  (4, 'Diana', 'gold', '2025-04-01 18:45:00'),"
      "  (5, 'eve', 'bronze', NULL);\n"
      "INSERT INTO orders VALUES "
      "  (101, 1, 120.50, '2026-01-05'),"
      "  (102, 1, 79.50, '2026-01-10'),"
      "  (103, 2, NULL, '2026-02-01'),"
      "  (104, 2, 50.00, '2026-02-15'),"
      "  (105, 3, 15.00, '2026-03-01'),"
      "  (106, 4, 300.00, '2026-03-20'),"
      "  (107, 4, 100.00, '2026-03-21');\n"
      "SELECT id, name, tier, signup_ts FROM customers ORDER BY id;\n"
      "SELECT id, cust_id, amount, order_date FROM orders WHERE id IN (101, 103) ORDER BY id;");
  EXPECT_EQ(rc1, 0) << out1;
  EXPECT_NE(out1.find("1|Alice|gold|2025-01-15 09:30:00\n"
                      "2|Bob||2025-02-20 14:15:30.5\n"
                      "3|Charlie|silver|2025-03-10 08:00:00\n"
                      "4|Diana|gold|2025-04-01 18:45:00\n"
                      "5|eve|bronze|\n"),
            std::string::npos)
      << out1;
  EXPECT_NE(out1.find("101|1|120.50|2026-01-05\n"
                      "103|2||2026-02-01\n"),
            std::string::npos)
      << out1;

  // 2. Run ANALYZE and verify Catalog stats + CBO-aware EXPLAIN estimates.
  auto [rc2, out2] = RunPsql(
      port,
      "ANALYZE;\n"
      "EXPLAIN SELECT id FROM customers;\n"
      "EXPLAIN SELECT id FROM orders;");
  EXPECT_EQ(rc2, 0) << out2;
  EXPECT_NE(out2.find("ANALYZE"), std::string::npos) << out2;
  EXPECT_NE(out2.find("SeqScan on customers"), std::string::npos) << out2;
  EXPECT_NE(out2.find("rows=5)"), std::string::npos) << out2;
  EXPECT_NE(out2.find("SeqScan on orders"), std::string::npos) << out2;
  EXPECT_NE(out2.find("rows=7)"), std::string::npos) << out2;

  const uint32_t cust_tid =
      db->catalog()->GetTable("public", "customers").value()->table_id;
  const uint32_t ord_tid =
      db->catalog()->GetTable("public", "orders").value()->table_id;
  auto cust_stats = db->catalog()->GetTableStats(cust_tid);
  auto ord_stats = db->catalog()->GetTableStats(ord_tid);
  ASSERT_TRUE(cust_stats.has_value());
  ASSERT_TRUE(ord_stats.has_value());
  EXPECT_EQ(cust_stats->row_count, 5u);
  EXPECT_EQ(ord_stats->row_count, 7u);

  // 3. Multi-table LEFT JOIN + GROUP BY + HAVING + ORDER BY + LIMIT + OFFSET +
  //    CASE WHEN + COALESCE + LIKE / ILIKE + DISTINCT matching PG18 semantics.
  const std::string analytical_sql =
      "SELECT "
      "  c.name,"
      "  COALESCE(c.tier, 'none') AS tier_label,"
      "  CASE WHEN SUM(o.amount) >= 200 THEN 'vip' ELSE 'std' END AS bucket,"
      "  COUNT(*) AS order_rows,"
      "  COALESCE(SUM(o.amount), 0) AS total_amt,"
      "  MAX(o.order_date) AS latest_dt "
      "FROM customers c "
      "LEFT JOIN orders o ON c.id = o.cust_id "
      "WHERE c.name ILIKE 'a%' OR c.name LIKE 'B%' OR c.name LIKE 'D%' OR c.name = 'eve' "
      "GROUP BY c.id, c.name, c.tier "
      "HAVING COUNT(*) >= 1 "
      "ORDER BY total_amt DESC NULLS LAST, c.name ASC "
      "LIMIT 3 OFFSET 1";

  const std::string distinct_sql =
      "SELECT DISTINCT COALESCE(c.tier, 'none') AS tier_label "
      "FROM customers c LEFT JOIN orders o ON c.id = o.cust_id "
      "ORDER BY tier_label ASC";

  auto [rc3, out3] =
      RunPsql(port, analytical_sql + ";\n" + distinct_sql + ";");
  EXPECT_EQ(rc3, 0) << out3;
  EXPECT_NE(out3.find("Alice|gold|vip|2|200.00|2026-01-10\n"
                      "Bob|none|std|2|50.00|2026-02-15\n"
                      "eve|bronze|std|1|0.00|\n"),
            std::string::npos)
      << out3;
  EXPECT_NE(out3.find("bronze\ngold\nnone\nsilver\n"), std::string::npos)
      << out3;

  // 4. EXPLAIN ANALYZE over multi-pipeline M3 query (Limit -> Sort -> Distinct ->
  //    Projection -> Filter(HAVING) -> HashAgg -> HashJoin) reports actual rows
  //    and per-node + total timing.
  const std::string explain_analyze_sql =
      "EXPLAIN ANALYZE "
      "SELECT DISTINCT "
      "  COALESCE(c.tier, 'none') AS tier_label,"
      "  COUNT(*) AS cnt,"
      "  COALESCE(SUM(o.amount), 0) AS total_amt "
      "FROM customers c "
      "LEFT JOIN orders o ON c.id = o.cust_id "
      "GROUP BY COALESCE(c.tier, 'none') "
      "HAVING COUNT(*) >= 1 "
      "ORDER BY total_amt DESC NULLS LAST, tier_label ASC "
      "LIMIT 3;";

  auto [rc4, out4] = RunPsql(port, explain_analyze_sql);
  EXPECT_EQ(rc4, 0) << out4;
  EXPECT_NE(out4.find("Limit"), std::string::npos) << out4;
  EXPECT_NE(out4.find("Sort"), std::string::npos) << out4;
  EXPECT_NE(out4.find("Distinct"), std::string::npos) << out4;
  EXPECT_NE(out4.find("HashAgg"), std::string::npos) << out4;
  EXPECT_NE(out4.find("HashJoin"), std::string::npos) << out4;
  EXPECT_NE(out4.find("actual rows="), std::string::npos) << out4;
  EXPECT_NE(out4.find("time="), std::string::npos) << out4;
  EXPECT_NE(out4.find("Execution Time:"), std::string::npos) << out4;
  EXPECT_NE(out4.find("actual rows=3 "), std::string::npos) << out4;

  // 5. Verify ANALYZE CBO statistics actually drive HashJoin build-side
  //    selection through Session + EXPLAIN [ANALYZE]: before ANALYZE both
  //    tables share the default 1000-row estimate (keeping LEFT build_first=true);
  //    after ANALYZE (20 vs 2 rows) CBO flips to RIGHT with build_first=false.
  std::string insert_big = "INSERT INTO big_items VALUES ";
  for (int i = 1; i <= 20; ++i) {
    if (i > 1) insert_big += ", ";
    insert_big += "(" + std::to_string(i) + ", " + std::to_string((i % 2) + 1) + ")";
  }
  insert_big += ";\n";

  auto [rc5a, out5a] = RunPsql(
      port,
      "CREATE TABLE big_items (id INT PRIMARY KEY, grp INT);\n"
      "CREATE TABLE tiny_groups (id INT PRIMARY KEY, label TEXT);\n" +
      insert_big +
      "INSERT INTO tiny_groups VALUES (1, 'g1'), (2, 'g2');\n"
      "EXPLAIN SELECT b.id, g.label FROM big_items b LEFT JOIN tiny_groups g ON b.grp = g.id;");
  EXPECT_EQ(rc5a, 0) << out5a;
  EXPECT_NE(out5a.find("HashJoin [LEFT]"), std::string::npos) << out5a;
  EXPECT_NE(out5a.find("build_first=true"), std::string::npos) << out5a;

  auto [rc5b, out5b] = RunPsql(
      port,
      "ANALYZE big_items;\n"
      "ANALYZE tiny_groups;\n"
      "EXPLAIN ANALYZE SELECT b.id, g.label "
      "FROM big_items b LEFT JOIN tiny_groups g ON b.grp = g.id "
      "ORDER BY b.id LIMIT 5;");
  EXPECT_EQ(rc5b, 0) << out5b;
  EXPECT_NE(out5b.find("HashJoin [RIGHT]"), std::string::npos) << out5b;
  EXPECT_NE(out5b.find("build_first=false"), std::string::npos) << out5b;
  EXPECT_NE(out5b.find("rows=2)"), std::string::npos) << out5b;
  EXPECT_NE(out5b.find("rows=20)"), std::string::npos) << out5b;
  EXPECT_NE(out5b.find("actual rows=20 "), std::string::npos) << out5b;
  EXPECT_NE(out5b.find("actual rows=5 "), std::string::npos) << out5b;

  srv.Stop();
}

TEST(PsqlM3E2ETest, ExplainAnalyzeDmlCommitRollbackAndErrorStateViaPsql) {
  ASSERT_FALSE(FindPsqlBinary().empty()) << "psql must be installed";

  ScopedTempDir tmp("rocksql_psql_m3_explain_dml");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer srv(db.get(), "127.0.0.1", 0);
  ASSERT_TRUE(srv.Start().ok());
  const uint16_t port = srv.bound_port();

  auto [rc1, out1] = RunPsql(
      port,
      "CREATE TABLE ledger (id INT PRIMARY KEY, amt NUMERIC(10, 2));\n"
      "EXPLAIN ANALYZE INSERT INTO ledger VALUES (1, 10.50), (2, 20.25);\n"
      "SELECT id, amt FROM ledger ORDER BY id;");
  EXPECT_EQ(rc1, 0) << out1;
  EXPECT_NE(out1.find("Insert into ledger"), std::string::npos) << out1;
  EXPECT_NE(out1.find("actual rows=2 "), std::string::npos) << out1;
  EXPECT_NE(out1.find("time="), std::string::npos) << out1;
  EXPECT_NE(out1.find("1|10.50\n2|20.25\n"), std::string::npos) << out1;

  // Auto-commit EXPLAIN ANALYZE UPDATE / DELETE commit immediately.
  auto [rc2, out2] = RunPsql(
      port,
      "EXPLAIN ANALYZE UPDATE ledger SET amt = 99.99 WHERE id = 1;\n"
      "EXPLAIN ANALYZE DELETE FROM ledger WHERE id = 2;\n"
      "SELECT id, amt FROM ledger ORDER BY id;");
  EXPECT_EQ(rc2, 0) << out2;
  EXPECT_NE(out2.find("Update ledger"), std::string::npos) << out2;
  EXPECT_NE(out2.find("Delete from ledger"), std::string::npos) << out2;
  EXPECT_NE(out2.find("actual rows=1 "), std::string::npos) << out2;
  EXPECT_NE(out2.find("1|99.99\n"), std::string::npos) << out2;
  EXPECT_EQ(out2.find("2|20.25"), std::string::npos) << out2;

  // Inside explicit BEGIN ... ROLLBACK, EXPLAIN ANALYZE DML mutations are
  // visible mid-txn and cleanly reverted by ROLLBACK.
  auto [rc3, out3] = RunPsql(
      port,
      "BEGIN;\n"
      "EXPLAIN ANALYZE INSERT INTO ledger VALUES (3, 30.00);\n"
      "EXPLAIN ANALYZE UPDATE ledger SET amt = 0.00 WHERE id = 1;\n"
      "SELECT id, amt FROM ledger ORDER BY id;\n"
      "ROLLBACK;\n"
      "SELECT id, amt FROM ledger ORDER BY id;");
  EXPECT_EQ(rc3, 0) << out3;
  EXPECT_NE(out3.find("1|0.00\n3|30.00\n"), std::string::npos) << out3;
  EXPECT_NE(out3.find("1|99.99\n"), std::string::npos) << out3;
  // After ROLLBACK, id=3 must be gone (last SELECT only returns 1|99.99).
  const size_t rb_pos = out3.find("ROLLBACK");
  ASSERT_NE(rb_pos, std::string::npos) << out3;
  EXPECT_EQ(out3.find("3|30.00", rb_pos), std::string::npos) << out3;

  // Inside explicit BEGIN ... COMMIT, EXPLAIN ANALYZE DML persists.
  auto [rc4, out4] = RunPsql(
      port,
      "BEGIN;\n"
      "EXPLAIN ANALYZE INSERT INTO ledger VALUES (4, 40.00);\n"
      "COMMIT;\n"
      "SELECT id, amt FROM ledger ORDER BY id;");
  EXPECT_EQ(rc4, 0) << out4;
  EXPECT_NE(out4.find("1|99.99\n4|40.00\n"), std::string::npos) << out4;

  // Runtime error during EXPLAIN ANALYZE inside BEGIN transitions session to
  // aborted state ('E' / 25P02) and rolls back the failing statement while
  // discarding earlier uncommitted writes on ROLLBACK.
  auto [rc5, out5] = RunPsql(
      port,
      "\\set VERBOSITY verbose\n"
      "BEGIN;\n"
      "INSERT INTO ledger VALUES (5, 50.00);\n"
      "EXPLAIN ANALYZE INSERT INTO ledger VALUES (1, 11.11);\n"
      "SELECT 1;\n"
      "ROLLBACK;\n"
      "SELECT id, amt FROM ledger ORDER BY id;");
  EXPECT_EQ(rc5, 0) << out5;
  EXPECT_NE(out5.find("23505"), std::string::npos) << out5;
  EXPECT_NE(out5.find("25P02"), std::string::npos) << out5;
  EXPECT_NE(out5.find("current transaction is aborted"), std::string::npos)
      << out5;
  EXPECT_EQ(out5.find("5|50.00"), std::string::npos) << out5;

  srv.Stop();
}

TEST(PsqlM3E2ETest, WireReadyForQueryAfterExplainAnalyzeError) {
  ScopedTempDir tmp("rocksql_psql_m3_wire_rfq");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer srv(db.get(), "127.0.0.1", 0);
  ASSERT_TRUE(srv.Start().ok());
  const uint16_t port = srv.bound_port();

  ScopedFd sock(::socket(AF_INET, SOCK_STREAM, 0));
  ASSERT_GE(sock.fd, 0);
  const int fd = sock.fd;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ASSERT_EQ(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr), 1);
  ASSERT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);

  const char kv[] = "user\0raw\0";
  uint32_t s_len = htonl(8 + sizeof(kv));
  uint32_t proto = htonl(196608);
  ASSERT_EQ(::write(fd, &s_len, 4), 4);
  ASSERT_EQ(::write(fd, &proto, 4), 4);
  ASSERT_EQ(::write(fd, kv, sizeof(kv)), static_cast<ssize_t>(sizeof(kv)));

  auto read_pkt = [fd](char* type, std::string* body) {
    ASSERT_EQ(::read(fd, type, 1), 1);
    uint32_t nlen = 0;
    ASSERT_EQ(::read(fd, &nlen, 4), 4);
    uint32_t len = ntohl(nlen);
    ASSERT_GE(len, 4u);
    body->resize(len - 4u);
    size_t off = 0;
    while (off < body->size()) {
      ssize_t r = ::read(fd, body->data() + off, body->size() - off);
      ASSERT_GT(r, 0);
      off += static_cast<size_t>(r);
    }
  };

  auto send_query = [fd](const std::string& sql) {
    const char q_type = 'Q';
    const uint32_t q_len = htonl(static_cast<uint32_t>(4 + sql.size() + 1));
    ASSERT_EQ(::write(fd, &q_type, 1), 1);
    ASSERT_EQ(::write(fd, &q_len, 4), 4);
    ASSERT_EQ(::write(fd, sql.c_str(), sql.size() + 1),
              static_cast<ssize_t>(sql.size() + 1));
  };

  auto read_until_rfq = [&](std::vector<std::pair<char, std::string>>* pkts) -> char {
    pkts->clear();
    while (true) {
      char t = 0;
      std::string b;
      read_pkt(&t, &b);
      if (t == 'Z') {
        EXPECT_EQ(b.size(), 1u);
        return b[0];
      }
      pkts->emplace_back(t, std::move(b));
    }
  };

  std::vector<std::pair<char, std::string>> pkts;
  EXPECT_EQ(read_until_rfq(&pkts), 'I');

  send_query("CREATE TABLE t (id INT PRIMARY KEY);");
  EXPECT_EQ(read_until_rfq(&pkts), 'I');

  send_query("BEGIN;");
  EXPECT_EQ(read_until_rfq(&pkts), 'T');

  // Successful EXPLAIN ANALYZE inside BEGIN keeps 'T'.
  send_query("EXPLAIN ANALYZE SELECT id FROM t;");
  EXPECT_EQ(read_until_rfq(&pkts), 'T');

  // Failing EXPLAIN ANALYZE (division by zero at runtime) transitions to 'E'.
  send_query("EXPLAIN ANALYZE SELECT 1 / 0;");
  EXPECT_EQ(read_until_rfq(&pkts), 'E');
  ASSERT_EQ(pkts.size(), 1u);
  EXPECT_EQ(pkts[0].first, 'E');
  EXPECT_NE(pkts[0].second.find("22012"), std::string::npos);

  // Subsequent command returns 25P02 and keeps 'E'.
  send_query("SELECT 1;");
  EXPECT_EQ(read_until_rfq(&pkts), 'E');
  ASSERT_EQ(pkts.size(), 1u);
  EXPECT_NE(pkts[0].second.find("25P02"), std::string::npos);

  // ROLLBACK restores 'I'.
  send_query("ROLLBACK;");
  EXPECT_EQ(read_until_rfq(&pkts), 'I');

  const char x_type = 'X';
  uint32_t x_len = htonl(4);
  ASSERT_EQ(::write(fd, &x_type, 1), 1);
  ASSERT_EQ(::write(fd, &x_len, 4), 4);
  sock.Close();

  srv.Stop();
}
