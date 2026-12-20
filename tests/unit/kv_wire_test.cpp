// =============================================================================
// tests/unit/kv_wire_test.cpp — Live PG v3 Wire Extended/Simple KV Protocol Tests
// =============================================================================
//
// Exercises `KvDirectPlan` end-to-end across `PgServer::ServeClientFdForTest`
// over `socketpair()`:
//   - Simple Query direct KV execution (`SELECT rocksql_kv_put/get(...)`)
//   - Extended Protocol `Parse` + `Describe('S')` + `Bind` + `Execute` + `Sync`
//   - Binary `BYTEA` parameter format (`param_formats = {0, 0, 1}`) preserving
//     arbitrary `0x00..0xFF` bytes with zero hex escaping
//   - Pipelined multi-request burst (10 `Bind + Execute` calls before 1 `Sync`)
// =============================================================================

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "common/base/config.hpp"
#include "server/database.hpp"
#include "server/wire/pg_server.hpp"
#include "server/wire/pg_wire.hpp"
#include "storage/kv_store.hpp"

namespace rocksql {
namespace {

void WriteRaw(int fd, const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::write(fd, p + off, len - off);
    ASSERT_GT(n, 0);
    off += static_cast<size_t>(n);
  }
}

void ReadRaw(int fd, void* data, size_t len) {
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
  WriteRaw(fd, &type, 1);
  WriteRaw(fd, &net_len, 4);
  if (!body.empty()) {
    WriteRaw(fd, body.data(), body.size());
  }
}

void SendStartupPacket(int fd, std::string_view user, std::string_view db) {
  std::string body;
  AppendBe32(&body, 196608u);  // PG v3.0
  AppendCString(&body, "user");
  AppendCString(&body, user);
  AppendCString(&body, "database");
  AppendCString(&body, db);
  body.push_back('\0');

  const uint32_t net_len = htonl(static_cast<uint32_t>(4 + body.size()));
  WriteRaw(fd, &net_len, 4);
  WriteRaw(fd, body.data(), body.size());
}

void SendSimpleQueryFrame(int fd, std::string_view sql) {
  std::string body;
  AppendCString(&body, sql);
  SendFrontendPacket(fd, 'Q', body);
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

void SendDescribeFrame(int fd, char target, std::string_view name) {
  std::string body;
  body.push_back(target);
  AppendCString(&body, name);
  SendFrontendPacket(fd, 'D', body);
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
  ReadRaw(fd, &pkt.type, 1);
  uint32_t net_len = 0;
  ReadRaw(fd, &net_len, 4);
  const uint32_t total_len = ntohl(net_len);
  EXPECT_GE(total_len, 4u);
  if (total_len > 4u) {
    pkt.body.resize(total_len - 4u);
    ReadRaw(fd, pkt.body.data(), pkt.body.size());
  }
  return pkt;
}

struct SocketPairGuard {
  int fds[2]{-1, -1};

  SocketPairGuard() {
    EXPECT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds), 0);
  }

  ~SocketPairGuard() {
    if (fds[0] >= 0) {
      ::close(fds[0]);
    }
    if (fds[1] >= 0) {
      ::close(fds[1]);
    }
  }
};

struct TempDirGuard {
  std::filesystem::path path;

  explicit TempDirGuard(const std::string& name)
      : path(std::filesystem::temp_directory_path() /
             (name + "_" + std::to_string(getpid()))) {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }

  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

// Decodes a single-column PG v3 `DataRow ('D')` packet body into text or nullopt.
std::optional<std::string> DecodeSingleCellDataRow(
    const std::vector<uint8_t>& body) {
  if (body.size() < 6u) {
    return std::nullopt;
  }
  const int32_t len = (static_cast<int32_t>(body[2]) << 24) |
                      (static_cast<int32_t>(body[3]) << 16) |
                      (static_cast<int32_t>(body[4]) << 8) |
                      static_cast<int32_t>(body[5]);
  if (len < 0) {
    return std::nullopt;
  }
  if (body.size() < 6u + static_cast<size_t>(len)) {
    return std::nullopt;
  }
  return std::string(reinterpret_cast<const char*>(body.data() + 6u),
                     static_cast<size_t>(len));
}

TEST(KvWireTest, SimpleDirectExtendedBinaryByteaAndPipelinedBurst) {
  TempDirGuard tmp("rocksql_kv_wire_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  auto db_res = Database::Open(cfg);
  ASSERT_TRUE(db_res.ok()) << db_res.status().message();
  auto db = std::move(db_res).value();

  SocketPairGuard sp;
  std::thread server_thread([&]() {
    PgServer server(db.get(), "127.0.0.1", 0);
    server.ServeClientFdForTest(sp.fds[1], /*conn_id=*/7777);
  });

  // Handshake: StartupMessage -> AuthenticationOk + ParameterStatus* +
  // BackendKeyData + ReadyForQuery('I').
  SendStartupPacket(sp.fds[0], "kv_tester", "rocksql");
  for (;;) {
    BackendPacket pkt = ReadBackendPacket(sp.fds[0]);
    if (pkt.type == 'Z') {
      ASSERT_EQ(static_cast<char>(pkt.body[0]), 'I');
      break;
    }
  }

  // 1. Simple Query wire direct path (`SELECT rocksql_kv_put/get`).
  SendSimpleQueryFrame(sp.fds[0], "SELECT rocksql_kv_put('wire', 'k0', 'hello')");
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'T');
  {
    BackendPacket d = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(d.type, 'D');
    EXPECT_EQ(DecodeSingleCellDataRow(d.body), std::optional<std::string>("t"));
  }
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'C');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'Z');

  // 2. Extended Protocol: binary BYTEA parameter (`param_formats = {0, 0, 1}`)
  //    carrying raw binary bytes with embedded NULs (zero hex escaping!).
  const std::string raw_bin("\x00\x01\x02\xfe\xff", 5);
  SendParseFrame(sp.fds[0], "kv_put_bin",
                 "SELECT rocksql_kv_put_bytes($1, $2, $3)", {});
  SendDescribeFrame(sp.fds[0], 'S', "kv_put_bin");
  SendBindFrame(sp.fds[0], "", "kv_put_bin", {0, 0, 1},
                {std::optional<std::string>("wire"),
                 std::optional<std::string>("bin_k"),
                 std::optional<std::string>(raw_bin)},
                {});
  SendExecuteFrame(sp.fds[0], "", 0);
  SendFrontendPacket(sp.fds[0], 'S', "");

  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, '1');  // ParseComplete
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 't');  // ParameterDescription
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'T');  // RowDescription
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, '2');  // BindComplete
  {
    BackendPacket d = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(d.type, 'D');
    EXPECT_EQ(DecodeSingleCellDataRow(d.body), std::optional<std::string>("t"));
  }
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'C');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'Z');

  // Confirm raw bytes landed verbatim in `KvStore`.
  auto stored_bin = db->kv()->Get("wire", "bin_k");
  ASSERT_TRUE(stored_bin.ok() && stored_bin.value().has_value());
  EXPECT_EQ(*stored_bin.value(), raw_bin);

  // 3. Extended Protocol pipelined burst: Parse once, then send 10 `Bind +
  //    Execute` requests for `rocksql_kv_incr` before a single `Sync`!
  SendParseFrame(sp.fds[0], "kv_inc", "SELECT rocksql_kv_incr($1, $2)", {});
  for (int i = 0; i < 10; ++i) {
    SendBindFrame(sp.fds[0], "", "kv_inc", {},
                  {std::optional<std::string>("wire"),
                   std::optional<std::string>("pipe_cnt")},
                  {});
    SendExecuteFrame(sp.fds[0], "", 0);
  }
  SendFrontendPacket(sp.fds[0], 'S', "");

  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, '1');
  for (int i = 1; i <= 10; ++i) {
    EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, '2');
    BackendPacket d = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(d.type, 'D');
    EXPECT_EQ(DecodeSingleCellDataRow(d.body),
              std::optional<std::string>(std::to_string(i)));
    EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'C');
  }
  {
    BackendPacket z = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(z.type, 'Z');
    EXPECT_EQ(static_cast<char>(z.body[0]), 'I');
  }

  // Every wire request hit `KvDirectPlan` (`1 simple + 1 bin_put + 10 incr = 12`).
  EXPECT_EQ(db->kv()->SnapshotStats().direct_plan_hits, 12u);

  SendFrontendPacket(sp.fds[0], 'X', "");
  server_thread.join();
}

}  // namespace
}  // namespace rocksql
