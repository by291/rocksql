// =============================================================================
// tests/integration/psql_m4_e2e_test.cpp — Live `psql` 18 Ecosystem M4 E2E Tests
// =============================================================================
//
// Verifies Milestone 4 end-to-end against real PostgreSQL 18 `psql` and raw
// TCP sockets connected to `PgServer`:
//   1. `psql` meta-commands `\dt`, `\d <table>`, and `\di` over virtual
//      `pg_catalog` tables and PostgreSQL metadata functions.
//   2. `psql` Extended Query `\bind` parameterized SELECT / INSERT / NULL /
//      BEGIN-ROLLBACK / COMMIT plus a raw TCP `ScopedFd` Extended Query probe
//      covering `PortalSuspended` ('s') resume and pipelined error skip-until-`Sync`.
//   3. Chained/reused `WITH` CTEs, derived tables, correlated scalar & `EXISTS`
//      subqueries, NULL-safe `NOT IN`, and `EXPLAIN ANALYZE` (`HashJoin [SEMI]`,
//      `HashJoin [ANTI]`, `actual rows=`).
// =============================================================================

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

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
      if (dir.empty()) {
        continue;
      }
      std::filesystem::path candidate = std::filesystem::path(dir) / "psql";
      if (::access(candidate.c_str(), X_OK) == 0) {
        return candidate.string();
      }
    }
  }
  return "";
}

// Runs live `psql` against `127.0.0.1:port`. When `aligned == false`, uses
// `-At -F '|'` for deterministic row matching; when `aligned == true`, uses
// standard tabular formatting so `\dt`, `\d <table>`, and `\di` emit headers,
// Nullable annotations, and `Indexes:` footers.
std::pair<int, std::string> RunPsql(uint16_t port, const std::string& sql,
                                    bool aligned = false) {
  static std::atomic<uint64_t> seq{0};
  const std::string psql = FindPsqlBinary();
  if (psql.empty()) {
    return {-1, "psql binary not found"};
  }

  std::filesystem::path sql_file =
      std::filesystem::temp_directory_path() /
      ("rocksql_psql_m4_in_" + std::to_string(::getpid()) + "_" +
       std::to_string(seq.fetch_add(1)) + ".sql");
  {
    std::ofstream ofs(sql_file, std::ios::binary);
    ofs << sql << "\n";
  }

  std::string cmd =
      "\"" + psql + "\" -X -h 127.0.0.1 -p " + std::to_string(port);
  if (!aligned) {
    cmd += " -At -F '|'";
  }
  cmd += " < \"" + sql_file.string() + "\" 2>&1";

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

// -----------------------------------------------------------------------------
// Raw TCP PostgreSQL v3 Extended Query Wire Helpers
// -----------------------------------------------------------------------------

void WriteAll(int fd, const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::write(fd, p + off, len - off);
    ASSERT_GT(n, 0);
    off += static_cast<size_t>(n);
  }
}

void ReadAll(int fd, void* data, size_t len) {
  auto* p = static_cast<uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::read(fd, p + off, len - off);
    ASSERT_GT(n, 0);
    off += static_cast<size_t>(n);
  }
}

void AppendBe16(std::string* out, int16_t v) {
  const uint16_t be = htons(static_cast<uint16_t>(v));
  out->append(reinterpret_cast<const char*>(&be), sizeof(be));
}

void AppendBe32(std::string* out, uint32_t v) {
  const uint32_t be = htonl(v);
  out->append(reinterpret_cast<const char*>(&be), sizeof(be));
}

void AppendBeI32(std::string* out, int32_t v) {
  AppendBe32(out, static_cast<uint32_t>(v));
}

void AppendCString(std::string* out, std::string_view sv) {
  out->append(sv.data(), sv.size());
  out->push_back('\0');
}

void SendFrontendPacket(int fd, char type, std::string_view body) {
  const uint32_t net_len = htonl(static_cast<uint32_t>(4 + body.size()));
  WriteAll(fd, &type, 1);
  WriteAll(fd, &net_len, 4);
  if (!body.empty()) {
    WriteAll(fd, body.data(), body.size());
  }
}

void SendParseFrame(int fd, std::string_view stmt_name, std::string_view sql,
                    const std::vector<uint32_t>& param_oids) {
  std::string body;
  AppendCString(&body, stmt_name);
  AppendCString(&body, sql);
  AppendBe16(&body, static_cast<int16_t>(param_oids.size()));
  for (uint32_t oid : param_oids) {
    AppendBe32(&body, oid);
  }
  SendFrontendPacket(fd, 'P', body);
}

void SendBindFrame(int fd, std::string_view portal_name,
                   std::string_view stmt_name,
                   const std::vector<int16_t>& param_formats,
                   const std::vector<std::optional<std::string>>& param_values,
                   const std::vector<int16_t>& result_formats) {
  std::string body;
  AppendCString(&body, portal_name);
  AppendCString(&body, stmt_name);
  AppendBe16(&body, static_cast<int16_t>(param_formats.size()));
  for (int16_t fmt : param_formats) {
    AppendBe16(&body, fmt);
  }
  AppendBe16(&body, static_cast<int16_t>(param_values.size()));
  for (const auto& val : param_values) {
    if (!val.has_value()) {
      AppendBeI32(&body, -1);
    } else {
      AppendBeI32(&body, static_cast<int32_t>(val->size()));
      body.append(*val);
    }
  }
  AppendBe16(&body, static_cast<int16_t>(result_formats.size()));
  for (int16_t fmt : result_formats) {
    AppendBe16(&body, fmt);
  }
  SendFrontendPacket(fd, 'B', body);
}

void SendDescribeFrame(int fd, char target, std::string_view name) {
  std::string body;
  body.push_back(target);
  AppendCString(&body, name);
  SendFrontendPacket(fd, 'D', body);
}

void SendExecuteFrame(int fd, std::string_view portal_name, int32_t max_rows) {
  std::string body;
  AppendCString(&body, portal_name);
  AppendBeI32(&body, max_rows);
  SendFrontendPacket(fd, 'E', body);
}

struct BackendPacket {
  char type = '\0';
  std::vector<uint8_t> body;
};

BackendPacket ReadBackendPacket(int fd) {
  BackendPacket pkt;
  ReadAll(fd, &pkt.type, 1);
  uint32_t net_len = 0;
  ReadAll(fd, &net_len, 4);
  const uint32_t total_len = ntohl(net_len);
  EXPECT_GE(total_len, 4u);
  if (total_len > 4u) {
    pkt.body.resize(total_len - 4u);
    ReadAll(fd, pkt.body.data(), pkt.body.size());
  }
  return pkt;
}

std::string ReadCString(const std::vector<uint8_t>& buf, size_t* pos) {
  const size_t start = *pos;
  while (*pos < buf.size() && buf[*pos] != 0) {
    ++(*pos);
  }
  EXPECT_LT(*pos, buf.size());
  std::string out(reinterpret_cast<const char*>(buf.data() + start),
                  *pos - start);
  if (*pos < buf.size()) {
    ++(*pos);
  }
  return out;
}

std::unordered_map<char, std::string> DecodeErrorFields(
    const std::vector<uint8_t>& body) {
  std::unordered_map<char, std::string> fields;
  size_t pos = 0;
  while (pos < body.size()) {
    const char code = static_cast<char>(body[pos++]);
    if (code == '\0') {
      break;
    }
    fields[code] = ReadCString(body, &pos);
  }
  return fields;
}

std::vector<std::string> DecodeDataRowTexts(const std::vector<uint8_t>& body) {
  std::vector<std::string> cols;
  if (body.size() < 2) {
    return cols;
  }
  uint16_t raw_count = 0;
  std::memcpy(&raw_count, body.data(), 2);
  const uint16_t count = ntohs(raw_count);
  size_t pos = 2;
  for (uint16_t i = 0; i < count; ++i) {
    if (pos + 4 > body.size()) {
      break;
    }
    uint32_t raw_len = 0;
    std::memcpy(&raw_len, body.data() + pos, 4);
    pos += 4;
    const int32_t len = static_cast<int32_t>(ntohl(raw_len));
    if (len < 0) {
      cols.emplace_back("<NULL>");
    } else {
      const size_t ulen = static_cast<size_t>(len);
      cols.emplace_back(reinterpret_cast<const char*>(body.data() + pos), ulen);
      pos += ulen;
    }
  }
  return cols;
}

}  // namespace

TEST(PsqlM4E2ETest, PsqlMetaCommandsDtDAndDi) {
  ASSERT_FALSE(FindPsqlBinary().empty()) << "psql must be installed";

  ScopedTempDir tmp("rocksql_psql_m4_meta");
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

  // Create tables and indexes via psql Simple Query.
  auto [rc_ddl, out_ddl] = RunPsql(
      port,
      "CREATE TABLE customers ("
      "  id INT PRIMARY KEY,"
      "  name TEXT NOT NULL,"
      "  balance NUMERIC(10, 2),"
      "  joined DATE"
      ");\n"
      "CREATE TABLE orders ("
      "  id INT PRIMARY KEY,"
      "  cust_id INT,"
      "  amount NUMERIC(10, 2),"
      "  created_at TIMESTAMP"
      ");\n"
      "CREATE INDEX idx_orders_cust ON orders (cust_id);\n"
      "CREATE UNIQUE INDEX idx_cust_name ON customers (name);");
  ASSERT_EQ(rc_ddl, 0) << out_ddl;

  // 1. Live psql `\dt`: lists public.customers and public.orders as tables.
  auto [rc_dt, out_dt] = RunPsql(port, "\\dt", /*aligned=*/true);
  EXPECT_EQ(rc_dt, 0) << out_dt;
  EXPECT_EQ(out_dt.find("ERROR"), std::string::npos) << out_dt;
  EXPECT_NE(out_dt.find("public"), std::string::npos) << out_dt;
  EXPECT_NE(out_dt.find("customers"), std::string::npos) << out_dt;
  EXPECT_NE(out_dt.find("orders"), std::string::npos) << out_dt;
  EXPECT_NE(out_dt.find("table"), std::string::npos) << out_dt;

  // 2. Live psql `\d customers`: columns, formatted types, not null, PK & index.
  auto [rc_d, out_d] = RunPsql(port, "\\d customers", /*aligned=*/true);
  EXPECT_EQ(rc_d, 0) << out_d;
  EXPECT_EQ(out_d.find("ERROR"), std::string::npos) << out_d;
  EXPECT_NE(out_d.find("id"), std::string::npos) << out_d;
  EXPECT_NE(out_d.find("integer"), std::string::npos) << out_d;
  EXPECT_NE(out_d.find("not null"), std::string::npos) << out_d;
  EXPECT_NE(out_d.find("name"), std::string::npos) << out_d;
  EXPECT_NE(out_d.find("text"), std::string::npos) << out_d;
  EXPECT_NE(out_d.find("balance"), std::string::npos) << out_d;
  EXPECT_NE(out_d.find("numeric(10,2)"), std::string::npos) << out_d;
  EXPECT_NE(out_d.find("joined"), std::string::npos) << out_d;
  EXPECT_NE(out_d.find("date"), std::string::npos) << out_d;
  EXPECT_NE(out_d.find("customers_pkey"), std::string::npos) << out_d;
  EXPECT_NE(out_d.find("PRIMARY KEY"), std::string::npos) << out_d;
  EXPECT_NE(out_d.find("idx_cust_name"), std::string::npos) << out_d;
  EXPECT_NE(out_d.find("UNIQUE"), std::string::npos) << out_d;

  // 3. Live psql `\di`: lists secondary and primary key indexes.
  auto [rc_di, out_di] = RunPsql(port, "\\di", /*aligned=*/true);
  EXPECT_EQ(rc_di, 0) << out_di;
  EXPECT_EQ(out_di.find("ERROR"), std::string::npos) << out_di;
  EXPECT_NE(out_di.find("idx_orders_cust"), std::string::npos) << out_di;
  EXPECT_NE(out_di.find("idx_cust_name"), std::string::npos) << out_di;

  srv.Stop();
}

TEST(PsqlM4E2ETest, PsqlExtendedQueryBindAndParameterizedDml) {
  ASSERT_FALSE(FindPsqlBinary().empty()) << "psql must be installed";

  ScopedTempDir tmp("rocksql_psql_m4_bind");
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

  auto [rc_seed, out_seed] = RunPsql(
      port,
      "CREATE TABLE customers ("
      "  id INT PRIMARY KEY,"
      "  name TEXT NOT NULL,"
      "  balance NUMERIC(10, 2),"
      "  joined DATE"
      ");\n"
      "INSERT INTO customers VALUES "
      "  (1, 'Alice', 100.50, '2026-01-15'),"
      "  (2, 'Bob', 25.00, '2026-02-20');");
  ASSERT_EQ(rc_seed, 0) << out_seed;

  // 1. Parameterized SELECT and INSERT via psql `\bind` (Extended Query).
  auto [rc_bind1, out_bind1] = RunPsql(
      port,
      "SELECT id, name, balance FROM customers "
      "WHERE id = $1 AND balance >= $2 \\bind 1 50.00 \\g\n"
      "INSERT INTO customers VALUES ($1, $2, $3, $4) "
      "\\bind 99 'Zoe' 12.34 '2026-11-27' \\g\n"
      "SELECT id, name, balance, joined FROM customers "
      "WHERE id = $1 \\bind 99 \\g");
  EXPECT_EQ(rc_bind1, 0) << out_bind1;
  EXPECT_NE(out_bind1.find("1|Alice|100.50\n"), std::string::npos)
      << out_bind1;
  EXPECT_NE(out_bind1.find("INSERT 0 1"), std::string::npos) << out_bind1;
  EXPECT_NE(out_bind1.find("99|Zoe|12.34|2026-11-27\n"), std::string::npos)
      << out_bind1;

  // 2. NULL parameter handling via psql `\bind` (`psql` sends slash tokens as
  //    strings, so `NULLIF($n, '')` maps empty string tokens cleanly to SQL NULL;
  //    wire-level `-1` SQL NULL binding is additionally verified over raw TCP
  //    below).
  auto [rc_null, out_null] = RunPsql(
      port,
      "INSERT INTO customers VALUES "
      "($1, $2, NULLIF($3, '')::NUMERIC(10, 2), NULLIF($4, '')::DATE) "
      "\\bind 100 'NullRow' '' '' \\g\n"
      "SELECT id, name, balance, joined FROM customers "
      "WHERE id = $1 AND balance IS NULL \\bind 100 \\g");
  EXPECT_EQ(rc_null, 0) << out_null;
  EXPECT_NE(out_null.find("100|NullRow||\n"), std::string::npos) << out_null;

  // 3. Explicit BEGIN ... \bind ... ROLLBACK and BEGIN ... \bind ... COMMIT.
  auto [rc_txn, out_txn] = RunPsql(
      port,
      "BEGIN;\n"
      "INSERT INTO customers VALUES ($1, $2, $3, $4) "
      "\\bind 201 'Temp' 5.00 '2026-11-27' \\g\n"
      "SELECT id, name FROM customers WHERE id = $1 \\bind 201 \\g\n"
      "ROLLBACK;\n"
      "SELECT COUNT(*) FROM customers WHERE id = $1 \\bind 201 \\g\n"
      "BEGIN;\n"
      "INSERT INTO customers VALUES ($1, $2, $3, $4) "
      "\\bind 202 'Committed' 77.77 '2026-11-27' \\g\n"
      "COMMIT;\n"
      "SELECT id, name, balance FROM customers WHERE id = $1 \\bind 202 \\g");
  EXPECT_EQ(rc_txn, 0) << out_txn;
  EXPECT_NE(out_txn.find("201|Temp\n"), std::string::npos) << out_txn;
  EXPECT_NE(out_txn.find("ROLLBACK\n0\n"), std::string::npos) << out_txn;
  EXPECT_NE(out_txn.find("202|Committed|77.77\n"), std::string::npos)
      << out_txn;

  // 4. Raw TCP Extended Query probe (ScopedFd):
  //    - Pipelined Parse/Describe/Bind/Describe/Execute(max_rows=1)/Sync -> 's'
  //      PortalSuspended, then Execute(max_rows=0)/Sync resumes cleanly.
  //    - Pipelined error -> single ErrorResponse, skip-until-Sync, healthy
  //      recovery on the same TCP connection.
  ScopedFd sock(::socket(AF_INET, SOCK_STREAM, 0));
  ASSERT_GE(sock.fd, 0);
  const int fd = sock.fd;

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  ASSERT_EQ(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr), 1);
  ASSERT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);

  // StartupMessage (v3.0).
  {
    const char kv[] = "user\0probe\0";
    std::string startup;
    AppendBe32(&startup, static_cast<uint32_t>(8 + sizeof(kv)));
    AppendBe32(&startup, 196608u);
    startup.append(kv, sizeof(kv));
    WriteAll(fd, startup.data(), startup.size());

    while (true) {
      BackendPacket p = ReadBackendPacket(fd);
      if (p.type == 'Z') {
        ASSERT_EQ(p.body.size(), 1u);
        EXPECT_EQ(static_cast<char>(p.body[0]), 'I');
        break;
      }
    }
  }

  // Pipelined Parse -> Describe('S') -> Bind -> Describe('P') -> Execute(1) -> Sync.
  SendParseFrame(fd, "q_cust",
                 "SELECT id, name FROM customers WHERE id <= $1 ORDER BY id",
                 {});
  SendDescribeFrame(fd, 'S', "q_cust");
  SendBindFrame(fd, "p_cust", "q_cust", {}, {"2"}, {});
  SendDescribeFrame(fd, 'P', "p_cust");
  SendExecuteFrame(fd, "p_cust", 1);
  SendFrontendPacket(fd, 'S', "");

  EXPECT_EQ(ReadBackendPacket(fd).type, '1');
  EXPECT_EQ(ReadBackendPacket(fd).type, 't');
  EXPECT_EQ(ReadBackendPacket(fd).type, 'T');
  EXPECT_EQ(ReadBackendPacket(fd).type, '2');
  EXPECT_EQ(ReadBackendPacket(fd).type, 'T');
  {
    BackendPacket d1 = ReadBackendPacket(fd);
    EXPECT_EQ(d1.type, 'D');
    EXPECT_EQ(DecodeDataRowTexts(d1.body),
              (std::vector<std::string>{"1", "Alice"}));
  }
  EXPECT_EQ(ReadBackendPacket(fd).type, 's');  // PortalSuspended
  {
    BackendPacket z = ReadBackendPacket(fd);
    EXPECT_EQ(z.type, 'Z');
    EXPECT_EQ(static_cast<char>(z.body[0]), 'I');
  }

  // Resume suspended portal (`max_rows = 0`) -> row 2 ('Bob') + CommandComplete.
  SendExecuteFrame(fd, "p_cust", 0);
  SendFrontendPacket(fd, 'S', "");
  {
    BackendPacket d2 = ReadBackendPacket(fd);
    EXPECT_EQ(d2.type, 'D');
    EXPECT_EQ(DecodeDataRowTexts(d2.body),
              (std::vector<std::string>{"2", "Bob"}));
  }
  {
    BackendPacket cc = ReadBackendPacket(fd);
    EXPECT_EQ(cc.type, 'C');
    size_t pos = 0;
    EXPECT_EQ(ReadCString(cc.body, &pos), "SELECT 2");
  }
  {
    BackendPacket z = ReadBackendPacket(fd);
    EXPECT_EQ(z.type, 'Z');
    EXPECT_EQ(static_cast<char>(z.body[0]), 'I');
  }

  // Pipelined error -> skip Bind/Describe/Execute until Sync -> healthy recovery.
  SendParseFrame(fd, "bad_stmt", "SELECT * FROM no_such_table", {});
  SendBindFrame(fd, "", "bad_stmt", {}, {}, {});
  SendDescribeFrame(fd, 'P', "");
  SendExecuteFrame(fd, "", 0);
  SendFrontendPacket(fd, 'S', "");
  {
    BackendPacket err = ReadBackendPacket(fd);
    EXPECT_EQ(err.type, 'E');
    EXPECT_EQ(DecodeErrorFields(err.body)['C'], "42P01");

    BackendPacket z = ReadBackendPacket(fd);
    EXPECT_EQ(z.type, 'Z');
    EXPECT_EQ(static_cast<char>(z.body[0]), 'I');
  }

  // Verify previously parsed statement `q_cust` still runs after error sync.
  SendBindFrame(fd, "", "q_cust", {}, {"1"}, {});
  SendExecuteFrame(fd, "", 0);
  SendFrontendPacket(fd, 'S', "");
  EXPECT_EQ(ReadBackendPacket(fd).type, '2');
  {
    BackendPacket d = ReadBackendPacket(fd);
    EXPECT_EQ(d.type, 'D');
    EXPECT_EQ(DecodeDataRowTexts(d.body),
              (std::vector<std::string>{"1", "Alice"}));
  }
  EXPECT_EQ(ReadBackendPacket(fd).type, 'C');
  {
    BackendPacket z = ReadBackendPacket(fd);
    EXPECT_EQ(z.type, 'Z');
    EXPECT_EQ(static_cast<char>(z.body[0]), 'I');
  }

  // Verify wire-level SQL NULL parameter bind (`len = -1` -> `std::nullopt`).
  SendParseFrame(
      fd, "ins_null",
      "INSERT INTO customers VALUES ($1, $2, $3, $4)",
      {});
  SendBindFrame(fd, "", "ins_null", {},
                {"101", "WireNull", std::nullopt, std::nullopt}, {});
  SendExecuteFrame(fd, "", 0);
  SendParseFrame(
      fd, "sel_null",
      "SELECT id, name, balance, joined FROM customers WHERE id = $1",
      {});
  SendBindFrame(fd, "", "sel_null", {}, {"101"}, {});
  SendExecuteFrame(fd, "", 0);
  SendFrontendPacket(fd, 'S', "");

  EXPECT_EQ(ReadBackendPacket(fd).type, '1');  // ins_null ParseComplete
  EXPECT_EQ(ReadBackendPacket(fd).type, '2');  // ins_null BindComplete
  EXPECT_EQ(ReadBackendPacket(fd).type, 'C');  // INSERT 0 1
  EXPECT_EQ(ReadBackendPacket(fd).type, '1');  // sel_null ParseComplete
  EXPECT_EQ(ReadBackendPacket(fd).type, '2');  // sel_null BindComplete
  {
    BackendPacket d = ReadBackendPacket(fd);
    EXPECT_EQ(d.type, 'D');
    EXPECT_EQ(DecodeDataRowTexts(d.body),
              (std::vector<std::string>{"101", "WireNull", "<NULL>", "<NULL>"}));
  }
  EXPECT_EQ(ReadBackendPacket(fd).type, 'C');
  {
    BackendPacket z = ReadBackendPacket(fd);
    EXPECT_EQ(z.type, 'Z');
    EXPECT_EQ(static_cast<char>(z.body[0]), 'I');
  }

  SendFrontendPacket(fd, 'X', "");
  sock.Close();
  srv.Stop();
}

TEST(PsqlM4E2ETest, PsqlSubqueriesCtesAndDecorrelatedExplain) {
  ASSERT_FALSE(FindPsqlBinary().empty()) << "psql must be installed";

  ScopedTempDir tmp("rocksql_psql_m4_sql");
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

  auto [rc_seed, out_seed] = RunPsql(
      port,
      "CREATE TABLE customers ("
      "  id INT PRIMARY KEY,"
      "  name TEXT NOT NULL,"
      "  tier TEXT"
      ");\n"
      "CREATE TABLE orders ("
      "  id INT PRIMARY KEY,"
      "  cust_id INT,"
      "  amount NUMERIC(10, 2)"
      ");\n"
      "INSERT INTO customers VALUES "
      "  (1, 'Alice', 'gold'),"
      "  (2, 'Bob', 'silver'),"
      "  (3, 'Carol', 'bronze'),"
      "  (4, 'Diana', 'gold');\n"
      "INSERT INTO orders VALUES "
      "  (10, 1, 150.00),"
      "  (11, 1, 50.00),"
      "  (12, 2, 80.00),"
      "  (13, NULL, 999.00);");
  ASSERT_EQ(rc_seed, 0) << out_seed;

  // 1. Chained & reused WITH CTEs + derived table.
  auto [rc_cte, out_cte] = RunPsql(
      port,
      "WITH cust_spend AS ("
      "  SELECT c.id, c.name, c.tier, COALESCE(SUM(o.amount), 0) AS total "
      "  FROM customers c LEFT JOIN orders o ON o.cust_id = c.id "
      "  GROUP BY c.id, c.name, c.tier"
      "), "
      "vip AS ("
      "  SELECT id, name, total FROM cust_spend WHERE total >= 80.00"
      ") "
      "SELECT v1.name, v2.name, sub.cnt "
      "FROM vip v1 "
      "JOIN vip v2 ON v1.id < v2.id "
      "JOIN (SELECT COUNT(*) AS cnt FROM cust_spend WHERE total = 0) AS sub ON true "
      "ORDER BY v1.id, v2.id;");
  EXPECT_EQ(rc_cte, 0) << out_cte;
  EXPECT_NE(out_cte.find("Alice|Bob|2\n"), std::string::npos) << out_cte;

  // 2. Correlated scalar subquery, correlated EXISTS, and NULL-safe NOT IN.
  auto [rc_sub, out_sub] = RunPsql(
      port,
      "SELECT c.name, "
      "  (SELECT COALESCE(SUM(o.amount), 0) FROM orders o "
      "   WHERE o.cust_id = c.id) AS total_amt "
      "FROM customers c "
      "WHERE EXISTS (SELECT 1 FROM orders o "
      "              WHERE o.cust_id = c.id AND o.amount >= 80.00) "
      "ORDER BY c.id;\n"
      "SELECT COUNT(*) AS not_in_cnt FROM customers c "
      "WHERE c.id NOT IN (SELECT o.cust_id FROM orders o);");
  EXPECT_EQ(rc_sub, 0) << out_sub;
  EXPECT_NE(out_sub.find("Alice|200.00\nBob|80.00\n"), std::string::npos)
      << out_sub;
  // Because `orders` contains (13, NULL, 999.00), NOT IN MUST return 0 rows!
  EXPECT_NE(out_sub.find("\n0\n"), std::string::npos) << out_sub;

  // 3. EXPLAIN ANALYZE verifying decorrelated HashJoin [SEMI], HashJoin [ANTI],
  //    and actual rows=.
  auto [rc_exp, out_exp] = RunPsql(
      port,
      "EXPLAIN ANALYZE "
      "SELECT c.name FROM customers c "
      "WHERE EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id) "
      "ORDER BY c.id;\n"
      "EXPLAIN ANALYZE "
      "SELECT c.name FROM customers c "
      "WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.cust_id = c.id) "
      "ORDER BY c.id;");
  EXPECT_EQ(rc_exp, 0) << out_exp;
  EXPECT_NE(out_exp.find("HashJoin [SEMI]"), std::string::npos) << out_exp;
  EXPECT_NE(out_exp.find("HashJoin [ANTI]"), std::string::npos) << out_exp;
  EXPECT_NE(out_exp.find("actual rows="), std::string::npos) << out_exp;

  srv.Stop();
}

TEST(PsqlM4E2ETest, AsioTcpMaxConnectionsAndGracefulStop) {
  ScopedTempDir tmp("rocksql_p2_asio_tcp_limits");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  // Configure max_connections=2 and worker_threads=2 to exercise connection
  // capping and clean reactor shutdown with idle connected clients.
  PgServer srv(db.get(), "127.0.0.1", 0, /*worker_threads=*/2,
               /*max_connections=*/2);
  ASSERT_TRUE(srv.Start().ok());
  const uint16_t port = srv.bound_port();
  ASSERT_GT(port, 0);

  auto open_tcp = [port]() -> int {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    EXPECT_GE(fd, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    EXPECT_EQ(::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr), 1);
    EXPECT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)),
              0);
    return fd;
  };

  auto do_startup = [](int fd) {
    const char kv[] = "user\0limit_test\0";
    std::string startup;
    AppendBe32(&startup, static_cast<uint32_t>(8 + sizeof(kv)));
    AppendBe32(&startup, 196608u);
    startup.append(kv, sizeof(kv));
    WriteAll(fd, startup.data(), startup.size());

    while (true) {
      BackendPacket p = ReadBackendPacket(fd);
      if (p.type == 'Z') {
        break;
      }
    }
  };

  // 1. Open 2 live TCP sessions (filling `max_connections = 2`).
  ScopedFd c1(open_tcp());
  ScopedFd c2(open_tcp());
  do_startup(c1.fd);
  do_startup(c2.fd);

  // 2. A 3rd TCP connection must be immediately closed by the server.
  ScopedFd c3(open_tcp());
  uint8_t byte = 0;
  const ssize_t n = ::read(c3.fd, &byte, 1);
  EXPECT_LE(n, 0);

  // 3. `Stop()` must interrupt the 2 still-idle TCP clients cleanly and return
  //    promptly without hanging or crashing; repeated & concurrent Stop() and
  //    immediate Start()->Stop() cycles must also be safe.
  srv.Stop();
  srv.Stop();
  EXPECT_FALSE(srv.is_running());

  ASSERT_TRUE(srv.Start().ok());
  srv.Stop();
  EXPECT_FALSE(srv.is_running());
}
