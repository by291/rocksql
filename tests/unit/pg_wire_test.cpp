// =============================================================================
// tests/unit/pg_wire_test.cpp — PostgreSQL v3 Wire Protocol Codec Unit Tests
// =============================================================================

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "common/types/geometry_codec.hpp"
#include "common/types/geometry_types.hpp"
#include "common/vector/data_chunk.hpp"
#include "server/wire/pg_wire.hpp"
#include "wire_test_utils.hpp"

using namespace rocksql;

namespace {

struct SocketPairGuard {
  int fds[2]{-1, -1};

  SocketPairGuard() {
    EXPECT_EQ(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds), 0);
  }

  ~SocketPairGuard() {
    if (fds[0] >= 0)
      ::close(fds[0]);
    if (fds[1] >= 0)
      ::close(fds[1]);
  }

  void CloseClient() {
    if (fds[0] >= 0) {
      ::close(fds[0]);
      fds[0] = -1;
    }
  }
};

void WriteRaw(int fd, const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::write(fd, p + off, len - off);
    ASSERT_GT(n, 0);
    off += static_cast<size_t>(n);
  }
}

void ReadRaw(int fd, void* data, size_t len) {
  auto* p = static_cast<uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    ssize_t n = ::read(fd, p + off, len - off);
    ASSERT_GT(n, 0);
    off += static_cast<size_t>(n);
  }
}

struct BackendPacket {
  char type = 0;
  std::vector<uint8_t> body;
};

BackendPacket ReadBackendPacket(int fd) {
  BackendPacket pkt;
  ReadRaw(fd, &pkt.type, 1);
  uint32_t net_len = 0;
  ReadRaw(fd, &net_len, 4);
  uint32_t total_len = ntohl(net_len);
  EXPECT_GE(total_len, 4u);
  if (total_len > 4u) {
    pkt.body.resize(total_len - 4u);
    ReadRaw(fd, pkt.body.data(), pkt.body.size());
  }
  return pkt;
}

uint32_t ReadBeU32(const uint8_t* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, 4);
  return ntohl(v);
}

int32_t ReadBeI32(const uint8_t* p) {
  return static_cast<int32_t>(ReadBeU32(p));
}

int16_t ReadBeI16(const uint8_t* p) {
  uint16_t v = 0;
  std::memcpy(&v, p, 2);
  return static_cast<int16_t>(ntohs(v));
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
    ++(*pos);  // consume NUL terminator
  }
  return out;
}

void SendFrontendPacket(int fd, char type, std::string_view body) {
  uint32_t net_len = htonl(static_cast<uint32_t>(4 + body.size()));
  WriteRaw(fd, &type, 1);
  WriteRaw(fd, &net_len, 4);
  if (!body.empty()) {
    WriteRaw(fd, body.data(), body.size());
  }
}

void SendStartupPacket(int fd, uint32_t proto,
                       std::string_view raw_kv_payload) {
  uint32_t total = htonl(static_cast<uint32_t>(8 + raw_kv_payload.size()));
  uint32_t net_proto = htonl(proto);
  WriteRaw(fd, &total, 4);
  WriteRaw(fd, &net_proto, 4);
  if (!raw_kv_payload.empty()) {
    WriteRaw(fd, raw_kv_payload.data(), raw_kv_payload.size());
  }
}

}  // namespace

TEST(PgWireTest, SslRequestRejectedCleanlyAndStartupAccepted) {
  SocketPairGuard sp;

  // Client sends SSLRequest (len=8, code=80877103), then StartupMessage (v3.0, user=test)
  uint8_t ssl_req[8] = {0, 0, 0, 8, 0x04, 0xd2, 0x16, 0x2f};
  WriteRaw(sp.fds[0], ssl_req, sizeof(ssl_req));

  // StartupMessage: proto=196608, "user\0test\0\0"
  const char payload[] = "user\0test\0";
  uint32_t total = htonl(8 + sizeof(payload));
  uint32_t proto = htonl(196608);
  WriteRaw(sp.fds[0], &total, 4);
  WriteRaw(sp.fds[0], &proto, 4);
  WriteRaw(sp.fds[0], payload, sizeof(payload));

  auto startup = wire_test::ReadStartup(sp.fds[1]);
  ASSERT_TRUE(startup.ok()) << startup.status().message();
  EXPECT_EQ(startup.value().protocol_version, 196608u);
  EXPECT_EQ(startup.value().user, "test");

  char ssl_reply = 0;
  ReadRaw(sp.fds[0], &ssl_reply, 1);
  EXPECT_EQ(ssl_reply, 'N');
}

TEST(PgWireTest, GssEncAndExtraStartupParametersHandledCleanly) {
  SocketPairGuard sp;

  // Client probes GSSENCRequest (80877104), then SSLRequest (80877103), then StartupMessage.
  uint8_t gss_req[8] = {0, 0, 0, 8, 0x04, 0xd2, 0x16, 0x30};
  uint8_t ssl_req[8] = {0, 0, 0, 8, 0x04, 0xd2, 0x16, 0x2f};
  WriteRaw(sp.fds[0], gss_req, sizeof(gss_req));
  WriteRaw(sp.fds[0], ssl_req, sizeof(ssl_req));

  const char kv[] =
      "user\0alice\0"
      "database\0rocksql\0"
      "application_name\0psql\0"
      "client_encoding\0UTF8\0";
  SendStartupPacket(sp.fds[0], 196608, std::string_view(kv, sizeof(kv)));

  auto startup = wire_test::ReadStartup(sp.fds[1]);
  ASSERT_TRUE(startup.ok()) << startup.status().message();
  EXPECT_EQ(startup.value().user, "alice");
  EXPECT_EQ(startup.value().database, "rocksql");

  char replies[2]{};
  ReadRaw(sp.fds[0], replies, 2);
  EXPECT_EQ(replies[0], 'N');
  EXPECT_EQ(replies[1], 'N');
}

TEST(PgWireTest, MalformedAndOversizedStartupPacketsRejectedCleanly) {
  // Oversized startup length (> 64 KiB cap) must fail without OOM.
  {
    SocketPairGuard sp;
    uint32_t huge_len = htonl(1024u * 1024u);
    uint32_t proto = htonl(196608);
    WriteRaw(sp.fds[0], &huge_len, 4);
    WriteRaw(sp.fds[0], &proto, 4);

    auto res = wire_test::ReadStartup(sp.fds[1]);
    EXPECT_FALSE(res.ok());
  }

  // Length < 8 is invalid.
  {
    SocketPairGuard sp;
    uint32_t tiny_len = htonl(4);
    uint32_t proto = htonl(196608);
    WriteRaw(sp.fds[0], &tiny_len, 4);
    WriteRaw(sp.fds[0], &proto, 4);

    auto res = wire_test::ReadStartup(sp.fds[1]);
    EXPECT_FALSE(res.ok());
  }

  // Unsupported protocol version (2.0) returns FEATURE_NOT_SUPPORTED.
  {
    SocketPairGuard sp;
    const char kv[] = "user\0bob\0";
    SendStartupPacket(sp.fds[0], 2u << 16, std::string_view(kv, sizeof(kv)));

    auto res = wire_test::ReadStartup(sp.fds[1]);
    EXPECT_FALSE(res.ok());
    EXPECT_EQ(res.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
  }

  // Missing NUL terminator inside startup key/value payload fails cleanly.
  {
    SocketPairGuard sp;
    SendStartupPacket(sp.fds[0], 196608, "unterminated");

    auto res = wire_test::ReadStartup(sp.fds[1]);
    EXPECT_FALSE(res.ok());
  }
}

TEST(PgWireTest, SendStartupOkEmitsAuthParametersBackendKeyAndReady) {
  SocketPairGuard sp;

  constexpr uint32_t kTestSecretKey = 0x13572468u;
  ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [](auto& s) {
                return wire_async::SendStartupOk(s, 4242, kTestSecretKey);
              }).ok());

  // 1. AuthenticationOk ('R', len=8, auth_type=0)
  BackendPacket auth = ReadBackendPacket(sp.fds[0]);
  EXPECT_EQ(auth.type, 'R');
  ASSERT_EQ(auth.body.size(), 4u);
  EXPECT_EQ(ReadBeU32(auth.body.data()), 0u);

  // 2. ParameterStatus ('S') messages
  std::unordered_map<std::string, std::string> params;
  for (int i = 0; i < 6; ++i) {
    BackendPacket p = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(p.type, 'S');
    size_t pos = 0;
    std::string key = ReadCString(p.body, &pos);
    std::string val = ReadCString(p.body, &pos);
    EXPECT_EQ(pos, p.body.size());
    params[key] = val;
  }
  EXPECT_EQ(params["server_version"], "16.0 (RockSQL)");
  EXPECT_EQ(params["client_encoding"], "UTF8");
  EXPECT_EQ(params["server_encoding"], "UTF8");
  EXPECT_EQ(params["DateStyle"], "ISO, MDY");
  EXPECT_EQ(params["TimeZone"], "UTC");
  EXPECT_EQ(params["standard_conforming_strings"], "on");

  // 3. BackendKeyData ('K', len=12, pid=4242, secret_key)
  BackendPacket key_data = ReadBackendPacket(sp.fds[0]);
  EXPECT_EQ(key_data.type, 'K');
  ASSERT_EQ(key_data.body.size(), 8u);
  EXPECT_EQ(ReadBeU32(key_data.body.data()), 4242u);
  EXPECT_EQ(ReadBeU32(key_data.body.data() + 4), kTestSecretKey);

  // 4. ReadyForQuery ('Z', len=5, 'I')
  BackendPacket rfq = ReadBackendPacket(sp.fds[0]);
  EXPECT_EQ(rfq.type, 'Z');
  ASSERT_EQ(rfq.body.size(), 1u);
  EXPECT_EQ(static_cast<char>(rfq.body[0]), 'I');
}

TEST(PgWireTest, ReadMessageHandlesQueryUnsupportedTerminateEofAndPartial) {
  SocketPairGuard sp;

  // 1. SimpleQuery with trailing NUL
  std::string q1("SELECT 1;\0", 10);
  SendFrontendPacket(sp.fds[0], 'Q', q1);

  // 2. Unsupported FunctionCall ('F') followed by another SimpleQuery ('Q')
  //    Verify unsupported frame payload is drained without breaking subsequent framing.
  std::string fake_func("\0\0\0\0\0\0\0\0\0\0", 10);
  SendFrontendPacket(sp.fds[0], 'F', fake_func);
  SendFrontendPacket(sp.fds[0], 'Q', std::string_view("SELECT 2;\0", 10));

  // 3. Terminate ('X')
  SendFrontendPacket(sp.fds[0], 'X', "");

  wire_test::BufferedTestStream reader(sp.fds[1]);
  auto read_msg = [&]() {
    return reader.Run([](auto& s) { return wire_async::ReadMessage(s); });
  };

  auto m1 = read_msg();
  ASSERT_TRUE(m1.ok());
  ASSERT_TRUE(std::holds_alternative<SimpleQueryMsg>(m1.value()));
  EXPECT_EQ(std::get<SimpleQueryMsg>(m1.value()).query, "SELECT 1;");

  auto m2 = read_msg();
  ASSERT_TRUE(m2.ok());
  ASSERT_TRUE(std::holds_alternative<UnknownMsg>(m2.value()));
  EXPECT_EQ(std::get<UnknownMsg>(m2.value()).type, 'F');

  auto m3 = read_msg();
  ASSERT_TRUE(m3.ok());
  ASSERT_TRUE(std::holds_alternative<SimpleQueryMsg>(m3.value()));
  EXPECT_EQ(std::get<SimpleQueryMsg>(m3.value()).query, "SELECT 2;");

  auto m4 = read_msg();
  ASSERT_TRUE(m4.ok());
  EXPECT_TRUE(std::holds_alternative<TerminateMsg>(m4.value()));

  // 4. Clean EOF at message boundary
  sp.CloseClient();
  auto m5 = read_msg();
  ASSERT_TRUE(m5.ok());
  EXPECT_TRUE(std::holds_alternative<EofMsg>(m5.value()));
}

TEST(PgWireTest, ReadMessageRejectsOversizedOrPartialCorruptFrames) {
  // Huge message length (> cap) rejected without OOM.
  {
    SocketPairGuard sp;
    char type = 'Q';
    uint32_t huge = htonl(512u * 1024u * 1024u);
    WriteRaw(sp.fds[0], &type, 1);
    WriteRaw(sp.fds[0], &huge, 4);

    auto res = wire_test::RunOnFd(
        sp.fds[1], [](auto& s) { return wire_async::ReadMessage(s); });
    EXPECT_FALSE(res.ok());
  }

  // Partial TCP read arrives in byte-by-byte trickle -> reassembled intact.
  {
    SocketPairGuard sp;
    const std::string sql = "SELECT 123;";
    const uint32_t net_len = htonl(static_cast<uint32_t>(4 + sql.size() + 1));
    std::vector<uint8_t> frame;
    frame.push_back('Q');
    const auto* len_bytes = reinterpret_cast<const uint8_t*>(&net_len);
    frame.insert(frame.end(), len_bytes, len_bytes + 4);
    frame.insert(frame.end(), sql.begin(), sql.end());
    frame.push_back('\0');

    std::thread writer([&]() {
      for (uint8_t b : frame) {
        WriteRaw(sp.fds[0], &b, 1);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
    });

    auto res = wire_test::RunOnFd(
        sp.fds[1], [](auto& s) { return wire_async::ReadMessage(s); });
    writer.join();
    ASSERT_TRUE(res.ok()) << res.status().message();
    ASSERT_TRUE(std::holds_alternative<SimpleQueryMsg>(res.value()));
    EXPECT_EQ(std::get<SimpleQueryMsg>(res.value()).query, "SELECT 123;");
  }
}

TEST(PgWireTest, SendQueryResultEncodesTypesNullsAndCommandTags) {
  SocketPairGuard sp;

  QueryResult select_res;
  select_res.command_tag = "SELECT 2";
  select_res.columns = {
      ColumnSchema{"flag", LogicalType{TypeId::BOOLEAN}},
      ColumnSchema{"i4", LogicalType{TypeId::INT4}},
      ColumnSchema{"i8", LogicalType{TypeId::INT8}},
      ColumnSchema{"f8", LogicalType{TypeId::FLOAT8}},
      ColumnSchema{"txt", LogicalType{TypeId::TEXT}},
  };
  select_res.rows = {
      {Value::MakeBool(true), Value::MakeInt4(42),
       Value::MakeInt8(9000000000LL), Value::MakeFloat8(1.5),
       Value::MakeText("alice")},
      {Value::Null(TypeId::BOOLEAN), Value::Null(TypeId::INT4),
       Value::Null(TypeId::INT8), Value::Null(TypeId::FLOAT8),
       Value::Null(TypeId::TEXT)},
  };

  ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [&](auto& s) {
                return wire_async::SendQueryResult(s, select_res);
              }).ok());

  // 1. RowDescription ('T')
  BackendPacket rd = ReadBackendPacket(sp.fds[0]);
  EXPECT_EQ(rd.type, 'T');
  size_t pos = 0;
  ASSERT_GE(rd.body.size(), 2u);
  EXPECT_EQ(ReadBeI16(rd.body.data()), 5);
  pos += 2;

  const uint32_t expected_oids[5] = {16u, 23u, 20u, 701u, 25u};
  const int16_t expected_sizes[5] = {1, 4, 8, 8, -1};
  const char* expected_names[5] = {"flag", "i4", "i8", "f8", "txt"};
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(ReadCString(rd.body, &pos), expected_names[i]);
    ASSERT_LE(pos + 18, rd.body.size());
    EXPECT_EQ(ReadBeI32(rd.body.data() + pos), 0);  // table_oid
    pos += 4;
    EXPECT_EQ(ReadBeI16(rd.body.data() + pos), 0);  // col_attr
    pos += 2;
    EXPECT_EQ(ReadBeU32(rd.body.data() + pos), expected_oids[i]);
    pos += 4;
    EXPECT_EQ(ReadBeI16(rd.body.data() + pos), expected_sizes[i]);
    pos += 2;
    EXPECT_EQ(ReadBeI32(rd.body.data() + pos), -1);  // type_mod
    pos += 4;
    EXPECT_EQ(ReadBeI16(rd.body.data() + pos), 0);  // format_code (text)
    pos += 2;
  }
  EXPECT_EQ(pos, rd.body.size());

  // 2. DataRow 0 (non-NULL values)
  BackendPacket r0 = ReadBackendPacket(sp.fds[0]);
  EXPECT_EQ(r0.type, 'D');
  pos = 0;
  EXPECT_EQ(ReadBeI16(r0.body.data()), 5);
  pos += 2;
  const std::vector<std::string> expected_vals = {"t", "42", "9000000000",
                                                  "1.5", "alice"};
  for (const auto& ev : expected_vals) {
    int32_t vlen = ReadBeI32(r0.body.data() + pos);
    pos += 4;
    ASSERT_EQ(vlen, static_cast<int32_t>(ev.size()));
    std::string actual(reinterpret_cast<const char*>(r0.body.data() + pos),
                       static_cast<size_t>(vlen));
    EXPECT_EQ(actual, ev);
    pos += static_cast<size_t>(vlen);
  }
  EXPECT_EQ(pos, r0.body.size());

  // 3. DataRow 1 (all NULLs encoded as int32 -1)
  BackendPacket r1 = ReadBackendPacket(sp.fds[0]);
  EXPECT_EQ(r1.type, 'D');
  pos = 0;
  EXPECT_EQ(ReadBeI16(r1.body.data()), 5);
  pos += 2;
  for (int i = 0; i < 5; ++i) {
    EXPECT_EQ(ReadBeI32(r1.body.data() + pos), -1);
    pos += 4;
  }
  EXPECT_EQ(pos, r1.body.size());

  // 4. CommandComplete ('C')
  BackendPacket cc = ReadBackendPacket(sp.fds[0]);
  EXPECT_EQ(cc.type, 'C');
  pos = 0;
  EXPECT_EQ(ReadCString(cc.body, &pos), "SELECT 2");
  EXPECT_EQ(pos, cc.body.size());

  // DML QueryResult (empty columns) emits CommandComplete only.
  QueryResult dml_res;
  dml_res.command_tag = "INSERT 0 3";
  dml_res.rows_affected = 3;
  ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [&](auto& s) {
                return wire_async::SendQueryResult(s, dml_res);
              }).ok());
  BackendPacket dml_cc = ReadBackendPacket(sp.fds[0]);
  EXPECT_EQ(dml_cc.type, 'C');
  pos = 0;
  EXPECT_EQ(ReadCString(dml_cc.body, &pos), "INSERT 0 3");
}

TEST(PgWireTest, SendEmptyQueryErrorAndReadyForQuery) {
  SocketPairGuard sp;

  ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [](auto& s) {
                return wire_async::SendEmptyQueryResponse(s);
              }).ok());
  BackendPacket empty_pkt = ReadBackendPacket(sp.fds[0]);
  EXPECT_EQ(empty_pkt.type, 'I');
  EXPECT_TRUE(empty_pkt.body.empty());

  Status err = Status::Error(SqlState::UNDEFINED_TABLE,
                             "relation \"missing\" does not exist");
  ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [&](auto& s) {
                return wire_async::SendErrorResponse(s, err);
              }).ok());
  BackendPacket err_pkt = ReadBackendPacket(sp.fds[0]);
  EXPECT_EQ(err_pkt.type, 'E');

  std::unordered_map<char, std::string> fields;
  size_t pos = 0;
  while (pos < err_pkt.body.size()) {
    char code = static_cast<char>(err_pkt.body[pos++]);
    if (code == '\0') {
      break;
    }
    fields[code] = ReadCString(err_pkt.body, &pos);
  }
  EXPECT_EQ(pos, err_pkt.body.size());
  EXPECT_EQ(fields['S'], "ERROR");
  EXPECT_EQ(fields['V'], "ERROR");
  EXPECT_EQ(fields['C'], "42P01");
  EXPECT_EQ(fields['M'], "relation \"missing\" does not exist");

  ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [](auto& s) {
                return wire_async::SendReadyForQuery(s, 'I');
              }).ok());
  BackendPacket rfq = ReadBackendPacket(sp.fds[0]);
  EXPECT_EQ(rfq.type, 'Z');
  ASSERT_EQ(rfq.body.size(), 1u);
  EXPECT_EQ(static_cast<char>(rfq.body[0]), 'I');
}

TEST(PgWireTest, ReadStartupOrCancelHandlesCancelRequestCustomSecretAndFatal) {
  // 1. Valid 16-byte CancelRequest decoded cleanly by `ReadStartupOrCancel`.
  {
    SocketPairGuard sp;
    uint32_t frame[4] = {
        htonl(16u),
        htonl(PgWire::kCancelRequestCode),
        htonl(4242u),
        htonl(0xDEADBEEFu),
    };
    WriteRaw(sp.fds[0], frame, sizeof(frame));

    auto outcome = wire_test::RunOnFd(
        sp.fds[1], [](auto& s) { return wire_async::ReadStartupOrCancel(s); });
    ASSERT_TRUE(outcome.ok()) << outcome.status().message();
    ASSERT_TRUE(std::holds_alternative<CancelRequestPacket>(outcome.value()));
    const auto& cancel = std::get<CancelRequestPacket>(outcome.value());
    EXPECT_EQ(cancel.backend_pid, 4242u);
    EXPECT_EQ(cancel.secret_key, 0xDEADBEEFu);
  }

  // 2. Malformed CancelRequest lengths (!= 16) drained & rejected cleanly.
  {
    SocketPairGuard sp;
    uint32_t bad_len_frame[3] = {
        htonl(12u),
        htonl(PgWire::kCancelRequestCode),
        htonl(4242u),
    };
    WriteRaw(sp.fds[0], bad_len_frame, sizeof(bad_len_frame));

    auto outcome = wire_test::RunOnFd(
        sp.fds[1], [](auto& s) { return wire_async::ReadStartupOrCancel(s); });
    EXPECT_FALSE(outcome.ok());
    EXPECT_EQ(outcome.status().sql_state(), SqlState::INTERNAL_ERROR);
  }
  {
    SocketPairGuard sp;
    uint32_t oversized_frame[5] = {
        htonl(20u),         htonl(PgWire::kCancelRequestCode),
        htonl(4242u),       htonl(0x11223344u),
        htonl(0x55667788u),
    };
    WriteRaw(sp.fds[0], oversized_frame, sizeof(oversized_frame));

    auto outcome = wire_test::RunOnFd(
        sp.fds[1], [](auto& s) { return wire_async::ReadStartupOrCancel(s); });
    EXPECT_FALSE(outcome.ok());
    EXPECT_EQ(outcome.status().sql_state(), SqlState::INTERNAL_ERROR);
  }

  // 3. Normal StartupMessage returns `StartupPacket` via `ReadStartupOrCancel`.
  {
    SocketPairGuard sp;
    const char kv[] = "user\0alice\0database\0rocksql\0";
    SendStartupPacket(sp.fds[0], PgWire::kProtocolV3,
                      std::string_view(kv, sizeof(kv)));

    auto outcome = wire_test::RunOnFd(
        sp.fds[1], [](auto& s) { return wire_async::ReadStartupOrCancel(s); });
    ASSERT_TRUE(outcome.ok()) << outcome.status().message();
    ASSERT_TRUE(std::holds_alternative<StartupPacket>(outcome.value()));
    const auto& startup = std::get<StartupPacket>(outcome.value());
    EXPECT_EQ(startup.user, "alice");
    EXPECT_EQ(startup.database, "rocksql");
  }

  // 4. Legacy `ReadStartup` stays backward-compatible (rejects CancelRequest
  //    with `FEATURE_NOT_SUPPORTED`).
  {
    SocketPairGuard sp;
    uint32_t frame[4] = {
        htonl(16u),
        htonl(PgWire::kCancelRequestCode),
        htonl(4242u),
        htonl(0x12345678u),
    };
    WriteRaw(sp.fds[0], frame, sizeof(frame));

    auto startup = wire_test::ReadStartup(sp.fds[1]);
    EXPECT_FALSE(startup.ok());
    EXPECT_EQ(startup.status().sql_state(), SqlState::FEATURE_NOT_SUPPORTED);
  }

  // 5. `SendStartupOk` writes explicit non-zero `secret_key` into `K` frame.
  {
    SocketPairGuard sp;
    ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [](auto& s) {
                  return wire_async::SendStartupOk(s, 4242u, 0xCAFEBABEu);
                }).ok());

    EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'R');
    for (int i = 0; i < 6; ++i) {
      EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'S');
    }
    BackendPacket key_data = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(key_data.type, 'K');
    ASSERT_EQ(key_data.body.size(), 8u);
    EXPECT_EQ(ReadBeU32(key_data.body.data()), 4242u);
    EXPECT_EQ(ReadBeU32(key_data.body.data() + 4), 0xCAFEBABEu);
    EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'Z');
  }

  // 6. `SendFatalErrorResponse` sets both `'S'` and `'V'` to `"FATAL"`.
  {
    SocketPairGuard sp;
    const Status err = Status::Error(
        SqlState::IDLE_IN_TRANSACTION_SESSION_TIMEOUT,
        "terminating connection due to idle-in-transaction timeout");
    ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [&](auto& s) {
                  return wire_async::SendFatalErrorResponse(s, err);
                }).ok());

    BackendPacket pkt = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(pkt.type, 'E');
    std::unordered_map<char, std::string> fields;
    size_t pos = 0;
    while (pos < pkt.body.size()) {
      const char code = static_cast<char>(pkt.body[pos++]);
      if (code == '\0') {
        break;
      }
      fields[code] = ReadCString(pkt.body, &pos);
    }
    EXPECT_EQ(pos, pkt.body.size());
    EXPECT_EQ(fields['S'], "FATAL");
    EXPECT_EQ(fields['V'], "FATAL");
    EXPECT_EQ(fields['C'], "25P03");
    EXPECT_EQ(fields['M'],
              "terminating connection due to idle-in-transaction timeout");
  }
}

TEST(PgWireTest, GeometryRowDescriptionAndTextWire) {
  const LogicalType pt_4326 =
      LogicalType::Geometry(GeometrySubtype::POINT, 4326);
  const LogicalType bare_geom = LogicalType::Geometry();
  const LogicalType geom_arr = LogicalType::Array(bare_geom);

  auto pt_rsg1 = geometry_codec::ParseText("SRID=4326;POINT(116.4 39.9)");
  ASSERT_TRUE(pt_rsg1.ok()) << pt_rsg1.status().message();
  auto empty_rsg1 = geometry_codec::ParseText("SRID=4326;POINT EMPTY");
  ASSERT_TRUE(empty_rsg1.ok()) << empty_rsg1.status().message();
  auto line_rsg1 = geometry_codec::ParseText("LINESTRING(0 0, 3 4)");
  ASSERT_TRUE(line_rsg1.ok()) << line_rsg1.status().message();

  const Value pt_val =
      Value::MakeGeometry(pt_rsg1.value(), GeometrySubtype::POINT, 4326);
  const Value empty_val =
      Value::MakeGeometry(empty_rsg1.value(), GeometrySubtype::POINT, 4326);
  const Value line_val = Value::MakeGeometry(line_rsg1.value());
  const Value arr_val = Value::MakeArray(geom_arr, {pt_val, line_val});

  const auto assert_uppercase_ewkb_roundtrip =
      [](std::string_view wire_hex, std::string_view expected_rsg1) {
        ASSERT_FALSE(wire_hex.empty());
        for (char ch : wire_hex) {
          EXPECT_TRUE((ch >= '0' && ch <= '9') || (ch >= 'A' && ch <= 'F'))
              << "Expected uppercase EWKB hex, got: " << wire_hex;
        }
        auto reparsed = geometry_codec::ParseText(wire_hex);
        ASSERT_TRUE(reparsed.ok()) << reparsed.status().message();
        EXPECT_EQ(reparsed.value(), expected_rsg1);
      };

  const auto verify_wire_batch = [&](const QueryResult& qr) {
    SocketPairGuard sp;
    ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [&](auto& s) {
                  return wire_async::SendQueryResult(s, qr);
                }).ok());

    // 1. RowDescription ('T') checks OIDs, typlen=-1, and packed atttypmod.
    BackendPacket rd = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(rd.type, 'T');
    size_t pos = 0;
    ASSERT_GE(rd.body.size(), 2u);
    EXPECT_EQ(ReadBeI16(rd.body.data()), 3);
    pos += 2;

    const char* expected_names[3] = {"pt", "raw_g", "g_arr"};
    const uint32_t expected_oids[3] = {
        LogicalType::kGeometryPgOid,
        LogicalType::kGeometryPgOid,
        LogicalType::kGeometryArrayPgOid,
    };
    const int32_t expected_mods[3] = {
        EncodeGeometryTypmod(GeometrySubtype::POINT, 4326),
        -1,
        -1,
    };
    for (int i = 0; i < 3; ++i) {
      EXPECT_EQ(ReadCString(rd.body, &pos), expected_names[i]);
      ASSERT_LE(pos + 18, rd.body.size());
      EXPECT_EQ(ReadBeI32(rd.body.data() + pos), 0);  // table_oid
      pos += 4;
      EXPECT_EQ(ReadBeI16(rd.body.data() + pos), 0);  // col_attr
      pos += 2;
      EXPECT_EQ(ReadBeU32(rd.body.data() + pos), expected_oids[i]);
      pos += 4;
      EXPECT_EQ(ReadBeI16(rd.body.data() + pos), -1);  // type_size
      pos += 2;
      EXPECT_EQ(ReadBeI32(rd.body.data() + pos), expected_mods[i]);
      pos += 4;
      EXPECT_EQ(ReadBeI16(rd.body.data() + pos), 0);  // text format_code
      pos += 2;
    }
    EXPECT_EQ(pos, rd.body.size());

    // 2. DataRow 0: non-empty Point(4326), LineString, and GEOMETRY[].
    BackendPacket r0 = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(r0.type, 'D');
    pos = 0;
    EXPECT_EQ(ReadBeI16(r0.body.data()), 3);
    pos += 2;

    auto read_col_str = [&](const BackendPacket& pkt,
                            size_t* p) -> std::string {
      int32_t len = ReadBeI32(pkt.body.data() + *p);
      *p += 4;
      if (len < 0) {
        ADD_FAILURE() << "unexpected NULL/negative wire length: " << len;
        return {};
      }
      std::string out(reinterpret_cast<const char*>(pkt.body.data() + *p),
                      static_cast<size_t>(len));
      *p += static_cast<size_t>(len);
      return out;
    };

    const std::string wire_pt = read_col_str(r0, &pos);
    assert_uppercase_ewkb_roundtrip(wire_pt, pt_rsg1.value());
    const std::string wire_line = read_col_str(r0, &pos);
    assert_uppercase_ewkb_roundtrip(wire_line, line_rsg1.value());
    const std::string wire_arr = read_col_str(r0, &pos);
    EXPECT_EQ(wire_arr, arr_val.ToPgText());
    EXPECT_EQ(pos, r0.body.size());

    // 3. DataRow 1: POINT EMPTY and SQL NULLs.
    BackendPacket r1 = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(r1.type, 'D');
    pos = 0;
    EXPECT_EQ(ReadBeI16(r1.body.data()), 3);
    pos += 2;
    const std::string wire_empty = read_col_str(r1, &pos);
    assert_uppercase_ewkb_roundtrip(wire_empty, empty_rsg1.value());
    EXPECT_EQ(ReadBeI32(r1.body.data() + pos), -1);
    pos += 4;
    EXPECT_EQ(ReadBeI32(r1.body.data() + pos), -1);
    pos += 4;
    EXPECT_EQ(pos, r1.body.size());

    // 4. CommandComplete ('C').
    BackendPacket cc = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(cc.type, 'C');
    pos = 0;
    EXPECT_EQ(ReadCString(cc.body, &pos), "SELECT 2");
    EXPECT_EQ(pos, cc.body.size());
  };

  // Exercise both the materialized Value path (`AppendDataRow`) and the
  // zero-copy DataChunk path (`AppendDataChunkRows`).
  QueryResult rows_res;
  rows_res.command_tag = "SELECT 2";
  rows_res.columns = {
      ColumnSchema{"pt", pt_4326},
      ColumnSchema{"raw_g", bare_geom},
      ColumnSchema{"g_arr", geom_arr},
  };
  rows_res.rows = {
      {pt_val, line_val, arr_val},
      {empty_val, Value::Null(bare_geom), Value::Null(geom_arr)},
  };
  verify_wire_batch(rows_res);

  QueryResult chunk_res;
  chunk_res.command_tag = "SELECT 2";
  chunk_res.columns = rows_res.columns;
  DataChunk chunk;
  const std::vector<LogicalType> chunk_types = {pt_4326, bare_geom, geom_arr};
  chunk.Initialize(chunk_types, 2);
  chunk.data(0).SetGeometryBytes(0, pt_rsg1.value());
  chunk.data(1).SetGeometryBytes(0, line_rsg1.value());
  chunk.data(2).SetValue(0, arr_val);
  chunk.data(0).SetGeometryBytes(1, empty_rsg1.value());
  chunk.data(1).SetNull(1);
  chunk.data(2).SetNull(1);
  chunk.SetCardinality(2);
  chunk_res.chunks.push_back(std::move(chunk));
  verify_wire_batch(chunk_res);
}
