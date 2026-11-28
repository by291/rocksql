// =============================================================================
// tests/integration/psql_m2_e2e_test.cpp — Live `psql` & Wire M2 E2E Tests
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
#include <vector>

#include "server/database.hpp"
#include "server/pg_server.hpp"

using namespace rocksql;

namespace {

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
      ("rocksql_psql_m2_in_" + std::to_string(::getpid()) + "_" +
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

TEST(PsqlM2E2ETest, TransactionsIndexesExplainDmlVacuumAndRestart) {
  ASSERT_FALSE(FindPsqlBinary().empty()) << "psql must be installed";

  ScopedTempDir tmp("rocksql_psql_m2_e2e");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  // Phase 1: CREATE TABLE + CREATE UNIQUE INDEX + EXPLAIN + BEGIN/ROLLBACK +
  //          BEGIN/INSERT/UPDATE/COMMIT + 25P02 recovery + DELETE + VACUUM.
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    PgServer srv(db.get(), "127.0.0.1", 0);
    ASSERT_TRUE(srv.Start().ok());
    const uint16_t port = srv.bound_port();
    ASSERT_NE(port, 0);

    // 1. Schema + unique index + EXPLAIN verifying covering IndexScan
    auto [rc1, out1] = RunPsql(
        port,
        "CREATE TABLE u (id INT PRIMARY KEY, email TEXT);\n"
        "CREATE UNIQUE INDEX idx_email ON u (email);\n"
        "EXPLAIN SELECT id FROM u WHERE email = 'a@b.com';");
    EXPECT_EQ(rc1, 0) << out1;
    EXPECT_NE(out1.find("IndexScan"), std::string::npos) << out1;
    EXPECT_NE(out1.find("idx_email"), std::string::npos) << out1;
    EXPECT_NE(out1.find("covering=true"), std::string::npos) << out1;

    // 2. Explicit BEGIN / INSERT / ROLLBACK leaves 0 rows
    auto [rc2, out2] = RunPsql(
        port,
        "BEGIN;\n"
        "INSERT INTO u VALUES (1, 'a@b.com');\n"
        "ROLLBACK;\n"
        "SELECT id, email FROM u;");
    EXPECT_EQ(rc2, 0) << out2;
    EXPECT_EQ(out2.find("a@b.com"), std::string::npos) << out2;

    // 3. Explicit BEGIN / INSERT / UPDATE / COMMIT persists updated row & index
    auto [rc3, out3] = RunPsql(
        port,
        "BEGIN;\n"
        "INSERT INTO u VALUES (1, 'a@b.com');\n"
        "UPDATE u SET email = 'b@b.com' WHERE id = 1;\n"
        "COMMIT;\n"
        "SELECT id, email FROM u WHERE email = 'b@b.com';");
    EXPECT_EQ(rc3, 0) << out3;
    EXPECT_NE(out3.find("1|b@b.com"), std::string::npos) << out3;

    // 4. Failed statement inside BEGIN enters aborted state ('E' / 25P02) until ROLLBACK
    auto [rc4, out4] = RunPsql(
        port,
        "\\set VERBOSITY verbose\n"
        "BEGIN;\n"
        "SELECT missing_col FROM u;\n"
        "SELECT 1;\n"
        "ROLLBACK;\n"
        "SELECT id FROM u WHERE email = 'b@b.com';");
    EXPECT_EQ(rc4, 0) << out4;
    EXPECT_NE(out4.find("25P02"), std::string::npos) << out4;
    EXPECT_NE(out4.find("current transaction is aborted"), std::string::npos)
        << out4;
    EXPECT_NE(out4.find("1\n"), std::string::npos) << out4;

    // 5. DELETE + VACUUM + durable committed row for restart verification
    auto [rc5, out5] = RunPsql(
        port,
        "DELETE FROM u WHERE email = 'b@b.com';\n"
        "VACUUM;\n"
        "BEGIN;\n"
        "INSERT INTO u VALUES (2, 'persisted@b.com');\n"
        "COMMIT;");
    EXPECT_EQ(rc5, 0) << out5;

    srv.Stop();
  }

  // Phase 2: Restart PgServer on same data_dir and verify committed row + index survive
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    PgServer srv(db.get(), "127.0.0.1", 0);
    ASSERT_TRUE(srv.Start().ok());

    auto [rc, out] = RunPsql(
        srv.bound_port(),
        "EXPLAIN SELECT id FROM u WHERE email = 'persisted@b.com';\n"
        "SELECT id, email FROM u WHERE email = 'persisted@b.com';");
    EXPECT_EQ(rc, 0) << out;
    EXPECT_NE(out.find("IndexScan"), std::string::npos) << out;
    EXPECT_NE(out.find("idx_email"), std::string::npos) << out;
    EXPECT_NE(out.find("2|persisted@b.com"), std::string::npos) << out;

    srv.Stop();
  }
}

TEST(PsqlM2E2ETest, WireReadyForQueryStatusCharsAndNonPrintableMessageType) {
  ScopedTempDir tmp("rocksql_psql_m2_wire_status");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer srv(db.get(), "127.0.0.1", 0);
  ASSERT_TRUE(srv.Start().ok());
  const uint16_t port = srv.bound_port();

  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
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
  // Startup ends with ReadyForQuery('I')
  EXPECT_EQ(read_until_rfq(&pkts), 'I');

  // BEGIN -> ReadyForQuery('T')
  send_query("BEGIN;");
  EXPECT_EQ(read_until_rfq(&pkts), 'T');

  // Empty query inside BEGIN preserves 'T'
  send_query(";");
  EXPECT_EQ(read_until_rfq(&pkts), 'T');
  ASSERT_EQ(pkts.size(), 1u);
  EXPECT_EQ(pkts[0].first, 'I');

  // Unsupported non-printable frontend message type '\0' must hex-escape (no NUL
  // corruption inside ErrorResponse) and preserve active 'T' transaction state!
  const char nul_type = '\0';
  uint32_t nul_len = htonl(4);
  ASSERT_EQ(::write(fd, &nul_type, 1), 1);
  ASSERT_EQ(::write(fd, &nul_len, 4), 4);
  EXPECT_EQ(read_until_rfq(&pkts), 'T');
  ASSERT_EQ(pkts.size(), 1u);
  EXPECT_EQ(pkts[0].first, 'E');
  EXPECT_NE(pkts[0].second.find("0x00"), std::string::npos);

  // Failing SQL inside BEGIN transitions ReadyForQuery to 'E'
  send_query("SELECT missing FROM nonexistent;");
  EXPECT_EQ(read_until_rfq(&pkts), 'E');
  ASSERT_EQ(pkts.size(), 1u);
  EXPECT_EQ(pkts[0].first, 'E');

  // Subsequent SQL returns 25P02 and keeps 'E'
  send_query("SELECT 1;");
  EXPECT_EQ(read_until_rfq(&pkts), 'E');
  ASSERT_EQ(pkts.size(), 1u);
  EXPECT_NE(pkts[0].second.find("25P02"), std::string::npos);

  // COMMIT on failed transaction rolls back cleanly and resets ReadyForQuery to 'I'
  send_query("COMMIT;");
  EXPECT_EQ(read_until_rfq(&pkts), 'I');
  ASSERT_EQ(pkts.size(), 1u);
  EXPECT_EQ(pkts[0].first, 'C');
  EXPECT_NE(pkts[0].second.find("ROLLBACK"), std::string::npos);

  const char x_type = 'X';
  uint32_t x_len = htonl(4);
  ASSERT_EQ(::write(fd, &x_type, 1), 1);
  ASSERT_EQ(::write(fd, &x_len, 4), 4);
  ::close(fd);

  srv.Stop();
}

TEST(PsqlM2E2ETest, PsqlSavepointsReadOnlyAndChainE2E) {
  ASSERT_FALSE(FindPsqlBinary().empty()) << "psql must be installed";

  ScopedTempDir tmp("rocksql_psql_m2_sp_ro_chain");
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

  auto has_sequence = [](const std::string& output,
                         const std::vector<std::string>& tokens)
      -> testing::AssertionResult {
    size_t pos = 0;
    for (const std::string& token : tokens) {
      const size_t found = output.find(token, pos);
      if (found == std::string::npos) {
        return testing::AssertionFailure()
               << "Missing token '" << token << "' after offset " << pos
               << " in output:\n"
               << output;
      }
      pos = found + token.size();
    }
    return testing::AssertionSuccess();
  };

  // 1. Savepoint recovery from duplicate-key violation (23505):
  //    pre-savepoint INSERT survives, post-savepoint INSERT is rolled back by
  //    ROLLBACK TO SAVEPOINT s1, recovery INSERT + RELEASE SAVEPOINT + COMMIT
  //    persist the expected rows and emit PG command tags.
  auto [rc1, out1] = RunPsql(
      port,
      "\\set VERBOSITY verbose\n"
      "CREATE TABLE sp_items (id INT PRIMARY KEY, label TEXT NOT NULL);\n"
      "BEGIN;\n"
      "INSERT INTO sp_items VALUES (1, 'one');\n"
      "SAVEPOINT s1;\n"
      "INSERT INTO sp_items VALUES (90, 'discarded');\n"
      "INSERT INTO sp_items VALUES (1, 'dup');\n"
      "ROLLBACK TO SAVEPOINT s1;\n"
      "INSERT INTO sp_items VALUES (2, 'two');\n"
      "RELEASE SAVEPOINT s1;\n"
      "COMMIT;\n"
      "SELECT id, label FROM sp_items ORDER BY id;\n"
      "SELECT COUNT(*) FROM sp_items;");
  EXPECT_EQ(rc1, 0) << out1;
  EXPECT_TRUE(has_sequence(out1,
                           {"CREATE TABLE", "BEGIN", "INSERT 0 1", "SAVEPOINT",
                            "INSERT 0 1", "23505", "ROLLBACK", "INSERT 0 1",
                            "RELEASE", "COMMIT", "1|one\n2|two\n", "2\n"}))
      << out1;
  EXPECT_EQ(out1.find("90|discarded"), std::string::npos) << out1;
  EXPECT_EQ(out1.find("1|dup"), std::string::npos) << out1;

  // 2. BEGIN READ ONLY allows reads, rejects INSERT with SQLSTATE 25006, and
  //    recovers cleanly via ROLLBACK.
  auto [rc2, out2] = RunPsql(
      port,
      "\\set VERBOSITY verbose\n"
      "BEGIN READ ONLY;\n"
      "SELECT id, label FROM sp_items ORDER BY id;\n"
      "INSERT INTO sp_items VALUES (99, 'ro_fail');\n"
      "ROLLBACK;\n"
      "SELECT COUNT(*) FROM sp_items;");
  EXPECT_EQ(rc2, 0) << out2;
  EXPECT_TRUE(
      has_sequence(out2, {"BEGIN", "1|one\n2|two\n", "25006",
                          "cannot execute INSERT in a read-only transaction",
                          "ROLLBACK", "2\n"}))
      << out2;

  // 3. SET TRANSACTION READ ONLY inside BEGIN emits "SET" and enforces
  //    read-only mode (25006) for subsequent writes in the transaction.
  auto [rc3, out3] = RunPsql(
      port,
      "\\set VERBOSITY verbose\n"
      "BEGIN;\n"
      "SET TRANSACTION READ ONLY;\n"
      "SELECT id, label FROM sp_items ORDER BY id;\n"
      "INSERT INTO sp_items VALUES (98, 'set_txn_ro');\n"
      "ROLLBACK;\n"
      "SELECT COUNT(*) FROM sp_items;");
  EXPECT_EQ(rc3, 0) << out3;
  EXPECT_TRUE(
      has_sequence(out3, {"BEGIN", "SET", "1|one\n2|two\n", "25006",
                          "cannot execute INSERT in a read-only transaction",
                          "ROLLBACK", "2\n"}))
      << out3;

  // 4. SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY rejects auto-commit
  //    DML on the session until READ WRITE re-enables writes.
  auto [rc4, out4] = RunPsql(
      port,
      "\\set VERBOSITY verbose\n"
      "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY;\n"
      "INSERT INTO sp_items VALUES (97, 'sess_ro');\n"
      "SELECT id, label FROM sp_items ORDER BY id;\n"
      "SET SESSION CHARACTERISTICS AS TRANSACTION READ WRITE;\n"
      "INSERT INTO sp_items VALUES (3, 'three');\n"
      "SELECT id, label FROM sp_items ORDER BY id;");
  EXPECT_EQ(rc4, 0) << out4;
  EXPECT_TRUE(has_sequence(
      out4, {"SET", "25006", "cannot execute INSERT in a read-only transaction",
             "1|one\n2|two\n", "SET", "INSERT 0 1", "1|one\n2|two\n3|three\n"}))
      << out4;

  // 5. COMMIT AND CHAIN and ROLLBACK AND CHAIN inherit explicit READ COMMITTED
  //    + READ ONLY attributes across chained transaction boundaries and emit
  //    proper command tags while leaving the session clean after ROLLBACK.
  auto [rc5, out5] = RunPsql(
      port,
      "\\set VERBOSITY verbose\n"
      "BEGIN ISOLATION LEVEL READ COMMITTED, READ ONLY;\n"
      "SELECT id, label FROM sp_items ORDER BY id;\n"
      "COMMIT AND CHAIN;\n"
      "INSERT INTO sp_items VALUES (96, 'chain_ro_1');\n"
      "ROLLBACK AND CHAIN;\n"
      "SELECT id, label FROM sp_items ORDER BY id;\n"
      "INSERT INTO sp_items VALUES (95, 'chain_ro_2');\n"
      "ROLLBACK;\n"
      "SELECT COUNT(*) FROM sp_items;");
  EXPECT_EQ(rc5, 0) << out5;
  EXPECT_TRUE(has_sequence(
      out5, {"BEGIN", "1|one\n2|two\n3|three\n", "COMMIT", "25006",
             "cannot execute INSERT in a read-only transaction", "ROLLBACK",
             "1|one\n2|two\n3|three\n", "25006",
             "cannot execute INSERT in a read-only transaction", "ROLLBACK",
             "3\n"}))
      << out5;

  // 6. Write-bearing COMMIT AND CHAIN: commits the first INSERT, immediately
  //    starts a chained READ WRITE transaction observing that committed row,
  //    and persists the second INSERT on final COMMIT.
  auto [rc6, out6] = RunPsql(
      port,
      "BEGIN READ WRITE;\n"
      "INSERT INTO sp_items VALUES (4, 'chain_w1');\n"
      "COMMIT AND CHAIN;\n"
      "SELECT id, label FROM sp_items WHERE id = 4;\n"
      "INSERT INTO sp_items VALUES (5, 'chain_w2');\n"
      "COMMIT;\n"
      "SELECT id, label FROM sp_items ORDER BY id;");
  EXPECT_EQ(rc6, 0) << out6;
  EXPECT_TRUE(has_sequence(
      out6, {"BEGIN", "INSERT 0 1", "COMMIT", "4|chain_w1\n", "INSERT 0 1",
             "COMMIT", "1|one\n2|two\n3|three\n4|chain_w1\n5|chain_w2\n"}))
      << out6;

  srv.Stop();
}
