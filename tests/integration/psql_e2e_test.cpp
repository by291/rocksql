// =============================================================================
// tests/integration/psql_e2e_test.cpp — Live `psql` End-to-End Integration Tests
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
#include <thread>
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

// Runs local `psql` (without disabling SSL so SSLRequest -> 'N' negotiation is
// exercised end-to-end) feeding `sql` via stdin so multi-statement batches and
// error-recovery across consecutive queries run inside one TCP session.
std::pair<int, std::string> RunPsql(uint16_t port, const std::string& sql) {
  static std::atomic<uint64_t> seq{0};
  const std::string psql = FindPsqlBinary();
  if (psql.empty()) {
    return {-1, "psql binary not found"};
  }

  std::filesystem::path sql_file =
      std::filesystem::temp_directory_path() /
      ("rocksql_psql_in_" + std::to_string(::getpid()) + "_" +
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

// Runs `psql -c` so all semicolon-separated statements are transmitted inside a
// single SimpleQuery ('Q') packet.
std::pair<int, std::string> RunPsqlSinglePacket(uint16_t port,
                                                const std::string& sql) {
  const std::string psql = FindPsqlBinary();
  if (psql.empty()) {
    return {-1, "psql binary not found"};
  }

  std::string cmd = "\"" + psql + "\" -X -h 127.0.0.1 -p " +
                    std::to_string(port) + " -At -F '|' -c \"" + sql + "\" 2>&1";

  FILE* pipe = ::popen(cmd.c_str(), "r");
  if (pipe == nullptr) {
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
  int exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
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

TEST(PsqlE2ETest, FullLifecycleMultiStatementErrorsAndRestart) {
  ASSERT_FALSE(FindPsqlBinary().empty()) << "psql must be installed";

  ScopedTempDir tmp("rocksql_psql_e2e");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;

  // Phase 1: create, insert, multi-statement select, empty query, error recovery
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    PgServer srv(db.get(), "127.0.0.1", 0);
    ASSERT_TRUE(srv.Start().ok());
    const uint16_t port = srv.bound_port();
    ASSERT_NE(port, 0);

    auto [rc1, out1] = RunPsql(port,
        "CREATE TABLE users (id INT PRIMARY KEY, name TEXT);"
        "INSERT INTO users VALUES (1, 'alice'), (2, NULL);"
        "; "
        "SELECT id, name FROM users WHERE id = 1;"
        "SELECT id FROM users WHERE name IS NULL;");
    EXPECT_EQ(rc1, 0) << out1;
    EXPECT_NE(out1.find("1|alice"), std::string::npos) << out1;
    EXPECT_NE(out1.find("2"), std::string::npos) << out1;

    // Invalid SQL returns error without dropping session; next query in same session succeeds
    auto [rc2, out2] = RunPsql(port, "SELECT nonexistent FROM users;\nSELECT 42;");
    EXPECT_NE(out2.find("ERROR"), std::string::npos) << out2;
    EXPECT_NE(out2.find("42"), std::string::npos) << out2;
    srv.Stop();
  }

  // Phase 2: restart server on same data_dir and verify persistence via psql
  {
    auto db_res = Database::Open(cfg);
    ASSERT_TRUE(db_res.ok()) << db_res.status().message();
    auto db = std::move(db_res).value();

    PgServer srv(db.get(), "127.0.0.1", 0);
    ASSERT_TRUE(srv.Start().ok());
    auto [rc, out] =
        RunPsql(srv.bound_port(), "SELECT id, name FROM users WHERE id = 1;");
    EXPECT_EQ(rc, 0) << out;
    EXPECT_NE(out.find("1|alice"), std::string::npos) << out;
    srv.Stop();
  }
}

TEST(PsqlE2ETest, SinglePacketMultiStatementAllTypesAndNulls) {
  ASSERT_FALSE(FindPsqlBinary().empty()) << "psql must be installed";

  ScopedTempDir tmp("rocksql_psql_e2e_single_pkt");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;

  auto db = Database::Open(cfg).value();
  PgServer srv(db.get(), "127.0.0.1", 0);
  ASSERT_TRUE(srv.Start().ok());

  auto [rc, out] = RunPsqlSinglePacket(
      srv.bound_port(),
      "CREATE TABLE metrics (id INT PRIMARY KEY, active BOOLEAN, big BIGINT, "
      "score DOUBLE PRECISION, note TEXT);"
      "INSERT INTO metrics VALUES (1, true, 9000000000, 1.5, 'ok'), "
      "(2, false, -7, NULL, NULL);"
      "SELECT id, active, big, score, note FROM metrics;"
      "SELECT 10 + 20;");
  EXPECT_EQ(rc, 0) << out;
  EXPECT_NE(out.find("1|t|9000000000|1.5|ok"), std::string::npos) << out;
  EXPECT_NE(out.find("2|f|-7||"), std::string::npos) << out;
  EXPECT_NE(out.find("30"), std::string::npos) << out;

  srv.Stop();
}

TEST(PsqlE2ETest, ConcurrentClientsAndUnsupportedWireMessageRecovery) {
  ASSERT_FALSE(FindPsqlBinary().empty()) << "psql must be installed";

  ScopedTempDir tmp("rocksql_psql_e2e_concurrent");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;

  auto db = Database::Open(cfg).value();
  PgServer srv(db.get(), "127.0.0.1", 0);
  ASSERT_TRUE(srv.Start().ok());
  const uint16_t port = srv.bound_port();

  auto [setup_rc, setup_out] =
      RunPsql(port, "CREATE TABLE log (worker INT NOT NULL, msg TEXT);");
  ASSERT_EQ(setup_rc, 0) << setup_out;

  std::vector<std::thread> clients;
  for (int i = 0; i < 4; ++i) {
    clients.emplace_back([port, i]() {
      auto [rc, out] = RunPsql(
          port,
          "INSERT INTO log VALUES (" + std::to_string(i) + ", 'ok'); "
          "SELECT worker, msg FROM log WHERE worker = " + std::to_string(i) + ";");
      EXPECT_EQ(rc, 0) << out;
      EXPECT_NE(out.find(std::to_string(i) + "|ok"), std::string::npos) << out;
    });
  }
  for (auto& t : clients) {
    t.join();
  }

  // Raw TCP probe: send unsupported 'F' FunctionCall frame, read 'E' + 'Z',
  // then verify the connection stays alive and processes a subsequent 'Q' query.
  int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ASSERT_EQ(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr), 1);
  ASSERT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);

  // StartupMessage (v3.0, user=raw)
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

  // Drain StartupOk until ReadyForQuery ('Z')
  while (true) {
    char t = 0;
    std::string b;
    read_pkt(&t, &b);
    if (t == 'Z') break;
  }

  // Send unsupported 'F' (FunctionCall)
  const char func_type = 'F';
  const char func_body[10]{};  // oid=0, 0 arg fmts, 0 args, result fmt=0
  uint32_t f_len = htonl(4 + sizeof(func_body));
  ASSERT_EQ(::write(fd, &func_type, 1), 1);
  ASSERT_EQ(::write(fd, &f_len, 4), 4);
  ASSERT_EQ(::write(fd, func_body, sizeof(func_body)),
            static_cast<ssize_t>(sizeof(func_body)));

  char err_type = 0;
  std::string err_body;
  read_pkt(&err_type, &err_body);
  EXPECT_EQ(err_type, 'E');
  EXPECT_NE(err_body.find("0A000"), std::string::npos);

  char rfq_type = 0;
  std::string rfq_body;
  read_pkt(&rfq_type, &rfq_body);
  EXPECT_EQ(rfq_type, 'Z');

  // Connection must still answer a valid 'Q' query
  const char q_type = 'Q';
  const char q_body[] = "SELECT 77;";
  uint32_t q_len = htonl(4 + sizeof(q_body));
  ASSERT_EQ(::write(fd, &q_type, 1), 1);
  ASSERT_EQ(::write(fd, &q_len, 4), 4);
  ASSERT_EQ(::write(fd, q_body, sizeof(q_body)),
            static_cast<ssize_t>(sizeof(q_body)));

  bool saw_data = false;
  while (true) {
    char t = 0;
    std::string b;
    read_pkt(&t, &b);
    if (t == 'D') {
      EXPECT_NE(b.find("77"), std::string::npos);
      saw_data = true;
    }
    if (t == 'Z') break;
  }
  EXPECT_TRUE(saw_data);

  // Send Terminate ('X')
  const char x_type = 'X';
  uint32_t x_len = htonl(4);
  ASSERT_EQ(::write(fd, &x_type, 1), 1);
  ASSERT_EQ(::write(fd, &x_len, 4), 4);
  ::close(fd);

  srv.Stop();
}
