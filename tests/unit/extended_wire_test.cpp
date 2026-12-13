// =============================================================================
// tests/unit/extended_wire_test.cpp — PG v3 Extended Query Protocol Tests
// =============================================================================
//
// Verifies Extended Query Protocol across three layers:
//   1. `PgWire` Extended Query frontend/backend codecs & malformed-packet
//      framing recovery (`08P01` `PROTOCOL_VIOLATION`) over `socketpair()`.
//   2. `Session` prepared statements, parameter text binding, `Describe`,
//      suspendable `ExecutePortal(..., max_rows)` (SELECT slicing + DML
//      single-execution guarantee), `Close`, DDL invalidation (`42P01` without
//      deadlock/stale pointers), and explicit txn `IN_TXN -> FAILED_TXN` (`25P02`).
//   3. `PgServer::ServeClientFdForTest` live wire-loop pipelining, skip-until-
//      `Sync`, `EmptyQueryResponse`, and `ReadyForQuery` (`'I'`/`'T'`/`'E'`).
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
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "server/database.hpp"
#include "server/session.hpp"
#include "server/wire/pg_server.hpp"
#include "server/wire/pg_wire.hpp"
#include "server/wire/wire_codec.hpp"
#include "wire_test_utils.hpp"

using namespace rocksql;

namespace {

// RAII socketpair wrapper closing both descriptors on destruction unless
// closed early by a test simulating client disconnect.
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

void SendCloseFrame(int fd, char target, std::string_view name) {
  std::string body;
  body.push_back(target);
  AppendCString(&body, name);
  SendFrontendPacket(fd, 'C', body);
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

}  // namespace

TEST(ExtendedWireTest, PgWireExtendedCodecRoundTripsAndValidation) {
  SocketPairGuard sp;

  // 1. Frontend decoding: Parse, Bind, Describe, Execute, Close, Flush, Sync.
  SendParseFrame(sp.fds[0], "s1", "SELECT $1, $2", {23u, 25u});
  SendBindFrame(sp.fds[0], "p1", "s1", {0, 0}, {"42", std::nullopt}, {0});
  SendDescribeFrame(sp.fds[0], 'S', "s1");
  SendDescribeFrame(sp.fds[0], 'P', "p1");
  SendExecuteFrame(sp.fds[0], "p1", 2);
  SendCloseFrame(sp.fds[0], 'P', "p1");
  SendCloseFrame(sp.fds[0], 'S', "s1");
  SendFrontendPacket(sp.fds[0], 'H', "");
  SendFrontendPacket(sp.fds[0], 'S', "");

  wire_test::BufferedTestStream reader(sp.fds[1]);
  auto read_msg = [&]() {
    return reader.Run([](auto& s) { return wire_async::ReadMessage(s); });
  };

  auto m_parse = read_msg();
  ASSERT_TRUE(m_parse.ok()) << m_parse.status().message();
  ASSERT_TRUE(std::holds_alternative<ParseMsg>(m_parse.value()));
  const auto& parse = std::get<ParseMsg>(m_parse.value());
  EXPECT_EQ(parse.stmt_name, "s1");
  EXPECT_EQ(parse.query, "SELECT $1, $2");
  EXPECT_EQ(parse.param_oids, (std::vector<uint32_t>{23u, 25u}));

  auto m_bind = read_msg();
  ASSERT_TRUE(m_bind.ok()) << m_bind.status().message();
  ASSERT_TRUE(std::holds_alternative<BindMsg>(m_bind.value()));
  const auto& bind = std::get<BindMsg>(m_bind.value());
  EXPECT_EQ(bind.portal_name, "p1");
  EXPECT_EQ(bind.stmt_name, "s1");
  EXPECT_EQ(bind.param_formats, (std::vector<int16_t>{0, 0}));
  ASSERT_EQ(bind.param_values.size(), 2u);
  EXPECT_EQ(bind.param_values[0], std::optional<std::string>("42"));
  EXPECT_EQ(bind.param_values[1], std::nullopt);
  EXPECT_EQ(bind.result_formats, (std::vector<int16_t>{0}));

  auto m_desc_s = read_msg();
  ASSERT_TRUE(m_desc_s.ok());
  ASSERT_TRUE(std::holds_alternative<DescribeMsg>(m_desc_s.value()));
  EXPECT_EQ(std::get<DescribeMsg>(m_desc_s.value()).target, 'S');
  EXPECT_EQ(std::get<DescribeMsg>(m_desc_s.value()).name, "s1");

  auto m_desc_p = read_msg();
  ASSERT_TRUE(m_desc_p.ok());
  ASSERT_TRUE(std::holds_alternative<DescribeMsg>(m_desc_p.value()));
  EXPECT_EQ(std::get<DescribeMsg>(m_desc_p.value()).target, 'P');
  EXPECT_EQ(std::get<DescribeMsg>(m_desc_p.value()).name, "p1");

  auto m_exec = read_msg();
  ASSERT_TRUE(m_exec.ok());
  ASSERT_TRUE(std::holds_alternative<ExecuteMsg>(m_exec.value()));
  EXPECT_EQ(std::get<ExecuteMsg>(m_exec.value()).portal_name, "p1");
  EXPECT_EQ(std::get<ExecuteMsg>(m_exec.value()).max_rows, 2u);

  auto m_close_p = read_msg();
  ASSERT_TRUE(m_close_p.ok());
  ASSERT_TRUE(std::holds_alternative<CloseMsg>(m_close_p.value()));
  EXPECT_EQ(std::get<CloseMsg>(m_close_p.value()).target, 'P');
  EXPECT_EQ(std::get<CloseMsg>(m_close_p.value()).name, "p1");

  auto m_close_s = read_msg();
  ASSERT_TRUE(m_close_s.ok());
  ASSERT_TRUE(std::holds_alternative<CloseMsg>(m_close_s.value()));
  EXPECT_EQ(std::get<CloseMsg>(m_close_s.value()).target, 'S');
  EXPECT_EQ(std::get<CloseMsg>(m_close_s.value()).name, "s1");

  auto m_flush = read_msg();
  ASSERT_TRUE(m_flush.ok());
  EXPECT_TRUE(std::holds_alternative<FlushMsg>(m_flush.value()));

  auto m_sync = read_msg();
  ASSERT_TRUE(m_sync.ok());
  EXPECT_TRUE(std::holds_alternative<SyncMsg>(m_sync.value()));

  // 2. Malformed packets must return 08P01 AND keep framing aligned.
  {
    // Truncated Parse (missing query NUL)
    SendFrontendPacket(sp.fds[0], 'P', std::string_view("s1\0SELECT 1", 11));
    // Bind with invalid negative parameter length (-2)
    {
      std::string bad_bind;
      AppendCString(&bad_bind, "");
      AppendCString(&bad_bind, "s1");
      AppendBe16(&bad_bind, 0);
      AppendBe16(&bad_bind, 1);
      AppendBeI32(&bad_bind, -2);
      SendFrontendPacket(sp.fds[0], 'B', bad_bind);
    }
    // Describe with invalid target 'X'
    SendDescribeFrame(sp.fds[0], 'X', "s1");
    // Execute with negative max_rows
    SendExecuteFrame(sp.fds[0], "", -1);
    // Sync with trailing byte
    SendFrontendPacket(sp.fds[0], 'S', "x");
    // Followed by clean valid Sync
    SendFrontendPacket(sp.fds[0], 'S', "");

    for (int i = 0; i < 5; ++i) {
      auto bad = read_msg();
      ASSERT_FALSE(bad.ok()) << "expected 08P01 at index " << i;
      EXPECT_EQ(bad.status().sql_state(), SqlState::PROTOCOL_VIOLATION);
    }

    auto ok_sync = read_msg();
    ASSERT_TRUE(ok_sync.ok()) << ok_sync.status().message();
    EXPECT_TRUE(std::holds_alternative<SyncMsg>(ok_sync.value()));
  }

  // 3. Backend Extended Query encoders: '1', '2', '3', 't', 'T', 'n', 'D', 'C', 's'.
  ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [](auto& s) {
                return wire_async::SendParseComplete(s);
              }).ok());
  ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [](auto& s) {
                return wire_async::SendBindComplete(s);
              }).ok());
  ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [](auto& s) {
                return wire_async::SendCloseComplete(s);
              }).ok());

  const std::vector<LogicalType> param_types = {LogicalType{TypeId::INT4},
                                                LogicalType{TypeId::TEXT},
                                                LogicalType::Numeric(10, 2)};
  ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [&](auto& s) {
                return wire_async::SendParameterDescription(s, param_types);
              }).ok());

  const std::vector<ColumnSchema> row_cols = {
      ColumnSchema{"id", LogicalType{TypeId::INT4}},
      ColumnSchema{"name", LogicalType{TypeId::TEXT}}};
  ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [&](auto& s) {
                return wire_async::SendRowDescription(s, row_cols);
              }).ok());
  ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [](auto& s) {
                return wire_async::SendNoData(s);
              }).ok());

  wire_detail::PacketBuffer trailing_frames;
  wire_detail::AppendDataRow(&trailing_frames,
                             {Value::MakeInt4(7), Value::Null(TypeId::TEXT)});
  wire_detail::AppendPortalSuspended(&trailing_frames);
  wire_detail::AppendCommandComplete(&trailing_frames, "SELECT 1");
  ASSERT_TRUE(wire_test::RunOnFd(sp.fds[1], [&](auto& s) {
                return wire_async::SendRawBytes(s, trailing_frames.data());
              }).ok());

  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, '1');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, '2');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, '3');

  {
    BackendPacket pd = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(pd.type, 't');
    ASSERT_EQ(pd.body.size(), 2u + 3u * 4u);
    EXPECT_EQ(ReadBeI16(pd.body.data()), 3);
    EXPECT_EQ(ReadBeU32(pd.body.data() + 2), 23u);
    EXPECT_EQ(ReadBeU32(pd.body.data() + 6), 25u);
    EXPECT_EQ(ReadBeU32(pd.body.data() + 10), 1700u);
  }
  {
    BackendPacket rd = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(rd.type, 'T');
    EXPECT_EQ(ReadBeI16(rd.body.data()), 2);
  }
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'n');
  {
    BackendPacket dr = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(dr.type, 'D');
    EXPECT_EQ(ReadBeI16(dr.body.data()), 2);
    EXPECT_EQ(ReadBeI32(dr.body.data() + 2), 1);
    EXPECT_EQ(dr.body[6], '7');
    EXPECT_EQ(ReadBeI32(dr.body.data() + 7), -1);
  }
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 's');
  {
    BackendPacket cc = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(cc.type, 'C');
    size_t pos = 0;
    EXPECT_EQ(ReadCString(cc.body, &pos), "SELECT 1");
  }
}

TEST(ExtendedWireTest, SessionPreparedStatementsBindDescribeAndPortals) {
  ScopedTempDir tmp("rocksql_m4_ext_session_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE items (id INT PRIMARY KEY, name TEXT, "
                    "price NUMERIC(10, 2), active BOOLEAN);")
          .ok());

  // 1. Named & duplicate prepared statements (`42P05`), empty query, multi-stmt (`42601`).
  EXPECT_EQ(sess->Parse("", "SELECT 1; SELECT 2;", {}).sql_state(),
            SqlState::SYNTAX_ERROR);
  ASSERT_TRUE(sess->Parse("", "  ; ; ", {}).ok());
  auto empty_desc = sess->DescribeStatement("");
  ASSERT_TRUE(empty_desc.ok());
  EXPECT_FALSE(empty_desc.value().returns_rows);
  ASSERT_TRUE(sess->BindText("", "", {}).ok());
  auto empty_exec = sess->ExecutePortal("", 0);
  ASSERT_TRUE(empty_exec.ok());
  EXPECT_TRUE(empty_exec.value().empty_query);

  ASSERT_TRUE(
      sess->Parse("ins", "INSERT INTO items VALUES ($1, $2, $3, $4)", {}).ok());
  EXPECT_EQ(sess->Parse("ins", "SELECT 1", {}).sql_state(),
            SqlState::DUPLICATE_PREPARED_STATEMENT);

  auto ins_desc = sess->DescribeStatement("ins");
  ASSERT_TRUE(ins_desc.ok()) << ins_desc.status().message();
  EXPECT_FALSE(ins_desc.value().returns_rows);
  EXPECT_EQ(ins_desc.value().param_types,
            (std::vector<LogicalType>{
                LogicalType{TypeId::INT4}, LogicalType{TypeId::TEXT},
                LogicalType::Numeric(10, 2), LogicalType{TypeId::BOOLEAN}}));

  // Unnamed statement silently overwrites previous unnamed statement.
  ASSERT_TRUE(sess->Parse("", "SELECT 10 AS a", {}).ok());
  ASSERT_TRUE(sess->Parse("", "SELECT 20 AS b", {}).ok());
  EXPECT_EQ(sess->DescribeStatement("").value().columns[0].name, "b");

  // 2. Bind validation via `wire_detail::DecodeBindParams` + `BindWithDecoder`
  // and `BindText` / `BindValues`: binary format `1` -> 0A000, invalid fmt ->
  // 08P01, mismatched `result_formats` arity -> 08P01, bad count -> 08P01, bad
  // text -> 22P02 / 22003, missing stmt -> 26000.
  auto wire_bind = [&](const std::string& portal, const std::string& stmt,
                       const std::vector<int16_t>& param_formats,
                       const std::vector<std::optional<std::string>>& values,
                       const std::vector<int16_t>& result_formats) {
    return sess->BindWithDecoder(
        portal, stmt,
        [&](std::span<const LogicalType> param_types,
            size_t result_column_count, const TimeZoneSpec* tz) {
          return wire_detail::DecodeBindParams(param_types, result_column_count,
                                               param_formats, values,
                                               result_formats, tz);
        });
  };

  EXPECT_EQ(sess->BindText("p_bad", "missing", {}).sql_state(),
            SqlState::INVALID_SQL_STATEMENT_NAME);
  EXPECT_EQ(
      wire_bind("p_bad", "ins", {1}, {"1", "a", "1.00", "t"}, {}).sql_state(),
      SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(
      wire_bind("p_bad", "ins", {0}, {"1", "a", "1.00", "t"}, {1}).sql_state(),
      SqlState::FEATURE_NOT_SUPPORTED);
  EXPECT_EQ(
      wire_bind("p_bad", "ins", {2}, {"1", "a", "1.00", "t"}, {}).sql_state(),
      SqlState::PROTOCOL_VIOLATION);
  EXPECT_EQ(wire_bind("p_bad", "ins", {}, {"1", "a"}, {}).sql_state(),
            SqlState::PROTOCOL_VIOLATION);
  EXPECT_EQ(wire_bind("p_bad", "ins", {}, {"1", "a", "1.00", "t"}, {0, 0})
                .sql_state(),
            SqlState::PROTOCOL_VIOLATION);
  EXPECT_EQ(
      sess->BindText("p_bad", "ins", {"nope", "a", "1.00", "t"}).sql_state(),
      SqlState::INVALID_TEXT_REPRESENTATION);
  EXPECT_EQ(sess->BindText("p_bad", "ins", {"9999999999999", "a", "1.00", "t"})
                .sql_state(),
            SqlState::NUMERIC_OUT_OF_RANGE);
  // Direct typed `BindValues` rejects mismatched parameter types cleanly
  // (including parameterized `NUMERIC(18, 6)` vs `NUMERIC(10, 2)` precision/scale).
  EXPECT_EQ(sess->BindValues("p_bad", "ins",
                             {Value::MakeText("wrong"), Value::MakeText("a"),
                              Value::Null(LogicalType::Numeric(10, 2)),
                              Value::MakeBool(true)})
                .sql_state(),
            SqlState::DATATYPE_MISMATCH);
  EXPECT_EQ(sess->BindValues("p_bad", "ins",
                             {Value::MakeInt4(1), Value::MakeText("a"),
                              Value::MakeNumeric(Int128{100}, 18, 6),
                              Value::MakeBool(true)})
                .sql_state(),
            SqlState::DATATYPE_MISMATCH);

  // 3. Insert 5 rows via prepared statement (including NULL parameter).
  for (int i = 1; i <= 5; ++i) {
    std::optional<std::string> name_param =
        (i == 3) ? std::nullopt
                 : std::optional<std::string>("item_" + std::to_string(i));
    ASSERT_TRUE(sess->BindText("", "ins",
                               {std::to_string(i), name_param,
                                std::to_string(i * 10) + ".50",
                                (i % 2 == 0) ? "t" : "f"})
                    .ok());
    // max_rows = 1 on DML executes once and never re-executes on repeat calls.
    auto r1 = sess->ExecutePortal("", 1);
    ASSERT_TRUE(r1.ok()) << r1.status().message();
    EXPECT_FALSE(r1.value().suspended);
    EXPECT_EQ(r1.value().command_tag, "INSERT 0 1");

    auto r2 = sess->ExecutePortal("", 1);
    ASSERT_TRUE(r2.ok());
    EXPECT_FALSE(r2.value().suspended);
    EXPECT_TRUE(r2.value().rows.empty());
  }

  // 4. Select portal suspension: 5 rows with max_rows = 2 -> 2, 2, 1.
  ASSERT_TRUE(sess->Parse("sel",
                          "SELECT id, name, price FROM items "
                          "WHERE id >= $1 ORDER BY id",
                          {})
                  .ok());
  auto sel_desc = sess->DescribeStatement("sel");
  ASSERT_TRUE(sel_desc.ok());
  EXPECT_TRUE(sel_desc.value().returns_rows);
  ASSERT_EQ(sel_desc.value().param_types.size(), 1u);
  EXPECT_EQ(sel_desc.value().param_types[0], LogicalType{TypeId::INT4});
  ASSERT_EQ(sel_desc.value().columns.size(), 3u);

  ASSERT_TRUE(sess->BindText("p_sel", "sel", {"1"}).ok());
  // Closing statement after Bind must not break an already-bound portal.
  ASSERT_TRUE(sess->CloseStatement("sel").ok());
  // Closing non-existent statement/portal is a no-op returning Ok().
  EXPECT_TRUE(sess->CloseStatement("never_existed").ok());
  EXPECT_TRUE(sess->ClosePortal("never_existed").ok());

  auto p_desc = sess->DescribePortal("p_sel");
  ASSERT_TRUE(p_desc.ok());
  EXPECT_TRUE(p_desc.value().returns_rows);
  EXPECT_EQ(p_desc.value().columns.size(), 3u);

  auto slice1 = sess->ExecutePortal("p_sel", 2);
  ASSERT_TRUE(slice1.ok()) << slice1.status().message();
  EXPECT_TRUE(slice1.value().suspended);
  ASSERT_EQ(slice1.value().rows.size(), 2u);
  EXPECT_EQ(slice1.value().rows[0][0], Value::MakeInt4(1));
  EXPECT_EQ(slice1.value().rows[1][0], Value::MakeInt4(2));

  auto slice2 = sess->ExecutePortal("p_sel", 2);
  ASSERT_TRUE(slice2.ok());
  EXPECT_TRUE(slice2.value().suspended);
  ASSERT_EQ(slice2.value().rows.size(), 2u);
  EXPECT_EQ(slice2.value().rows[0][0], Value::MakeInt4(3));
  EXPECT_TRUE(slice2.value().rows[0][1].IsNull());
  EXPECT_EQ(slice2.value().rows[1][0], Value::MakeInt4(4));

  auto slice3 = sess->ExecutePortal("p_sel", 2);
  ASSERT_TRUE(slice3.ok());
  EXPECT_FALSE(slice3.value().suspended);
  EXPECT_EQ(slice3.value().command_tag, "SELECT 5");
  ASSERT_EQ(slice3.value().rows.size(), 1u);
  EXPECT_EQ(slice3.value().rows[0][0], Value::MakeInt4(5));

  ASSERT_TRUE(sess->ClosePortal("p_sel").ok());
  EXPECT_EQ(sess->ExecutePortal("p_sel", 0).status().sql_state(),
            SqlState::INVALID_CURSOR_NAME);
  EXPECT_EQ(sess->DescribePortal("p_sel").status().sql_state(),
            SqlState::INVALID_CURSOR_NAME);
}

TEST(ExtendedWireTest, DdlInvalidationAndExplicitTransactionStateMachine) {
  ScopedTempDir tmp("rocksql_m4_ext_ddl_txn_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  auto sess = db->CreateSession();

  ASSERT_TRUE(
      sess->Execute("CREATE TABLE t (id INT PRIMARY KEY, v INT);").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO t VALUES (1, 10), (2, 20);").ok());

  // 1. Prepare and bind before DROP TABLE -> Execute must fail cleanly with 42P01.
  ASSERT_TRUE(sess->Parse("s_t", "SELECT v FROM t WHERE id = $1", {}).ok());
  ASSERT_TRUE(sess->BindText("p_t", "s_t", {"1"}).ok());
  ASSERT_TRUE(sess->Execute("DROP TABLE t;").ok());

  auto after_drop = sess->ExecutePortal("p_t", 0);
  EXPECT_FALSE(after_drop.ok());
  EXPECT_EQ(after_drop.status().sql_state(), SqlState::UNDEFINED_TABLE);
  ASSERT_TRUE(sess->ClosePortal("p_t").ok());

  // Recreate table t -> same prepared statement s_t re-binds and succeeds!
  ASSERT_TRUE(
      sess->Execute("CREATE TABLE t (id INT PRIMARY KEY, v INT);").ok());
  ASSERT_TRUE(sess->Execute("INSERT INTO t VALUES (1, 100), (2, 200);").ok());
  ASSERT_TRUE(sess->BindText("p_t2", "s_t", {"2"}).ok());
  auto after_recreate = sess->ExecutePortal("p_t2", 0);
  ASSERT_TRUE(after_recreate.ok()) << after_recreate.status().message();
  ASSERT_EQ(after_recreate.value().rows.size(), 1u);
  EXPECT_EQ(after_recreate.value().rows[0][0], Value::MakeInt4(200));

  // 2. Explicit transaction state machine with Extended Query:
  //    COMMIT clears portals while keeping prepared statements alive.
  ASSERT_TRUE(sess->Execute("BEGIN;").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'T');
  ASSERT_TRUE(sess->BindText("p_hold", "s_t", {"1"}).ok());
  auto p1 = sess->ExecutePortal("p_hold", 1);
  ASSERT_TRUE(p1.ok());
  ASSERT_TRUE(sess->Execute("COMMIT;").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'I');
  EXPECT_EQ(sess->DescribePortal("p_hold").status().sql_state(),
            SqlState::INVALID_CURSOR_NAME);
  ASSERT_TRUE(sess->DescribeStatement("s_t").ok());

  // Failing Parse inside IN_TXN -> FAILED_TXN ('E'), 25P02 until ROLLBACK.
  // Also ensure `25P02` rejections in `FAILED_TXN` do NOT clobber a previously
  // active unnamed prepared statement `""` or unnamed portal `""`.
  ASSERT_TRUE(sess->Parse("", "SELECT v + $1 FROM t WHERE id = 1", {}).ok());
  ASSERT_TRUE(sess->BindText("", "", {"5"}).ok());
  ASSERT_TRUE(sess->Execute("BEGIN;").ok());
  EXPECT_EQ(sess->Parse("bad", "SELECT * FROM missing_tbl", {}).sql_state(),
            SqlState::UNDEFINED_TABLE);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  EXPECT_EQ(sess->Parse("s2", "SELECT 1", {}).sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  EXPECT_EQ(sess->BindText("p2", "s_t", {"1"}).sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  EXPECT_EQ(sess->Parse("", "SELECT 1", {}).sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  EXPECT_EQ(sess->BindText("", "s_t", {"1"}).sql_state(),
            SqlState::IN_FAILED_SQL_TRANSACTION);
  ASSERT_TRUE(sess->DescribeStatement("").ok());
  ASSERT_TRUE(sess->DescribePortal("").ok());
  // Extended Query ROLLBACK recovers back to IDLE ('I') and preserves `""` stmt.
  ASSERT_TRUE(sess->Parse("rb", "ROLLBACK", {}).ok());
  ASSERT_TRUE(sess->BindText("p_rb", "rb", {}).ok());
  auto rb_res = sess->ExecutePortal("p_rb", 0);
  ASSERT_TRUE(rb_res.ok());
  EXPECT_EQ(rb_res.value().command_tag, "ROLLBACK");
  EXPECT_EQ(sess->TransactionStatusChar(), 'I');
  ASSERT_TRUE(sess->BindText("", "", {"5"}).ok());
  auto unnamed_res = sess->ExecutePortal("", 0);
  ASSERT_TRUE(unnamed_res.ok());
  ASSERT_EQ(unnamed_res.value().rows.size(), 1u);
  EXPECT_EQ(unnamed_res.value().rows[0][0], Value::MakeInt4(105));

  // Failing Bind (22P02) inside IN_TXN -> FAILED_TXN ('E').
  ASSERT_TRUE(sess->Execute("BEGIN;").ok());
  EXPECT_EQ(sess->BindText("p_err", "s_t", {"bad_int"}).sql_state(),
            SqlState::INVALID_TEXT_REPRESENTATION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  ASSERT_TRUE(sess->Execute("ROLLBACK;").ok());

  // Failing Describe (26000 / 34000) inside IN_TXN -> FAILED_TXN ('E').
  ASSERT_TRUE(sess->Execute("BEGIN;").ok());
  EXPECT_EQ(sess->DescribeStatement("no_such_stmt").status().sql_state(),
            SqlState::INVALID_SQL_STATEMENT_NAME);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  ASSERT_TRUE(sess->Execute("ROLLBACK;").ok());

  ASSERT_TRUE(sess->Execute("BEGIN;").ok());
  EXPECT_EQ(sess->DescribePortal("no_such_portal").status().sql_state(),
            SqlState::INVALID_CURSOR_NAME);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  ASSERT_TRUE(sess->Execute("ROLLBACK;").ok());

  // Failing Execute (23505 duplicate PK) inside IN_TXN -> FAILED_TXN ('E')
  // and rolls back earlier statement writes on ROLLBACK.
  ASSERT_TRUE(sess->Parse("ins_t", "INSERT INTO t VALUES ($1, $2)", {}).ok());
  ASSERT_TRUE(sess->Execute("BEGIN;").ok());
  ASSERT_TRUE(sess->BindText("", "ins_t", {"3", "300"}).ok());
  ASSERT_TRUE(sess->ExecutePortal("", 0).ok());
  ASSERT_TRUE(sess->BindText("", "ins_t", {"1", "999"}).ok());
  auto pk_err = sess->ExecutePortal("", 0);
  EXPECT_FALSE(pk_err.ok());
  EXPECT_EQ(pk_err.status().sql_state(), SqlState::UNIQUE_VIOLATION);
  EXPECT_EQ(sess->TransactionStatusChar(), 'E');
  ASSERT_TRUE(sess->Execute("ROLLBACK;").ok());
  EXPECT_EQ(sess->TransactionStatusChar(), 'I');

  auto check_t = sess->Execute("SELECT COUNT(*) FROM t;").value();
  EXPECT_EQ(check_t[0].rows[0][0], Value::MakeInt8(2));
}

TEST(ExtendedWireTest,
     PgServerExtendedQueryPipelineAndErrorSyncOverSocketPair) {
  ScopedTempDir tmp("rocksql_m4_ext_server_loop_test");
  DbConfig cfg;
  cfg.data_dir = tmp.path.string();
  cfg.sync_wal = false;
  cfg.gc_interval_ms = 0;

  auto db = Database::Open(cfg).value();
  PgServer server(db.get(), "127.0.0.1", 0);

  SocketPairGuard sp;
  std::thread server_thread(
      [&]() { server.ServeClientFdForTest(sp.fds[1], 4242); });

  // 1. Send StartupMessage (v3.0).
  {
    const char kv[] = "user\0tester\0";
    std::string startup;
    AppendBe32(&startup, static_cast<uint32_t>(8 + sizeof(kv)));
    AppendBe32(&startup, PgWire::kProtocolV3);
    startup.append(kv, sizeof(kv));
    WriteRaw(sp.fds[0], startup.data(), startup.size());

    while (true) {
      BackendPacket p = ReadBackendPacket(sp.fds[0]);
      if (p.type == 'Z') {
        ASSERT_EQ(p.body.size(), 1u);
        EXPECT_EQ(static_cast<char>(p.body[0]), 'I');
        break;
      }
    }
  }

  // 2. Create table via SimpleQuery ('Q') and populate 3 rows.
  {
    const std::string sql =
        "CREATE TABLE nums (id INT PRIMARY KEY, label TEXT);"
        "INSERT INTO nums VALUES (1, 'one'), (2, 'two'), (3, 'three');";
    SendFrontendPacket(sp.fds[0], 'Q',
                       std::string_view(sql.data(), sql.size() + 1));
    while (true) {
      BackendPacket p = ReadBackendPacket(sp.fds[0]);
      if (p.type == 'Z') {
        EXPECT_EQ(static_cast<char>(p.body[0]), 'I');
        break;
      }
    }
  }

  // 3. Pipelined Parse + Describe('S') + Bind + Describe('P') + Execute(max=2) + Sync.
  //    Verify Execute sends DataRow ('D') + PortalSuspended ('s') WITHOUT RowDescription ('T').
  SendParseFrame(sp.fds[0], "q1",
                 "SELECT id, label FROM nums WHERE id >= $1 ORDER BY id", {});
  SendDescribeFrame(sp.fds[0], 'S', "q1");
  SendBindFrame(sp.fds[0], "", "q1", {}, {"1"}, {});
  SendDescribeFrame(sp.fds[0], 'P', "");
  SendExecuteFrame(sp.fds[0], "", 2);
  SendFrontendPacket(sp.fds[0], 'S', "");

  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, '1');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 't');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'T');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, '2');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'T');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'D');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'D');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 's');
  {
    BackendPacket z = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(z.type, 'Z');
    EXPECT_EQ(static_cast<char>(z.body[0]), 'I');
  }

  // Resume unnamed portal for remaining row -> D + C("SELECT 3") + Z('I').
  SendExecuteFrame(sp.fds[0], "", 0);
  SendFrontendPacket(sp.fds[0], 'S', "");
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'D');
  {
    BackendPacket cc = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(cc.type, 'C');
    size_t pos = 0;
    EXPECT_EQ(ReadCString(cc.body, &pos), "SELECT 3");
  }
  {
    BackendPacket z = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(z.type, 'Z');
    EXPECT_EQ(static_cast<char>(z.body[0]), 'I');
  }

  // 4. Pipelined error skip-until-Sync:
  //    Parse (bad table -> 42P01) + Bind + Describe + Execute + Sync
  //    Server must emit ONE ErrorResponse, skip Bind/Describe/Execute, and emit ReadyForQuery('I').
  SendParseFrame(sp.fds[0], "bad_q", "SELECT * FROM no_such_table", {});
  SendBindFrame(sp.fds[0], "", "bad_q", {}, {}, {});
  SendDescribeFrame(sp.fds[0], 'P', "");
  SendExecuteFrame(sp.fds[0], "", 0);
  SendFrontendPacket(sp.fds[0], 'S', "");

  {
    BackendPacket err = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(err.type, 'E');
    auto fields = DecodeErrorFields(err.body);
    EXPECT_EQ(fields['C'], "42P01");

    BackendPacket z = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(z.type, 'Z');
    EXPECT_EQ(static_cast<char>(z.body[0]), 'I');
  }

  // 5. Explicit BEGIN + runtime Execute error inside pipeline -> 'E', 25P02, ROLLBACK -> 'I'.
  SendParseFrame(sp.fds[0], "begin_q", "BEGIN", {});
  SendBindFrame(sp.fds[0], "", "begin_q", {}, {}, {});
  SendExecuteFrame(sp.fds[0], "", 0);
  SendFrontendPacket(sp.fds[0], 'S', "");
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, '1');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, '2');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'C');
  {
    BackendPacket z = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(z.type, 'Z');
    EXPECT_EQ(static_cast<char>(z.body[0]), 'T');
  }

  // Runtime division by zero during Execute -> skips Close until Sync, emits ReadyForQuery('E').
  SendParseFrame(sp.fds[0], "div0", "SELECT 1 / $1", {});
  SendBindFrame(sp.fds[0], "", "div0", {}, {"0"}, {});
  SendExecuteFrame(sp.fds[0], "", 0);
  SendCloseFrame(sp.fds[0], 'S', "div0");
  SendFrontendPacket(sp.fds[0], 'S', "");
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, '1');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, '2');
  {
    BackendPacket err = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(err.type, 'E');
    EXPECT_EQ(DecodeErrorFields(err.body)['C'], "22012");

    BackendPacket z = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(z.type, 'Z');
    EXPECT_EQ(static_cast<char>(z.body[0]), 'E');
  }

  // Pipelined query while in FAILED_TXN -> single 25P02 ErrorResponse + ReadyForQuery('E').
  SendParseFrame(sp.fds[0], "", "SELECT 1", {});
  SendBindFrame(sp.fds[0], "", "", {}, {}, {});
  SendExecuteFrame(sp.fds[0], "", 0);
  SendFrontendPacket(sp.fds[0], 'S', "");
  {
    BackendPacket err = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(err.type, 'E');
    EXPECT_EQ(DecodeErrorFields(err.body)['C'], "25P02");

    BackendPacket z = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(z.type, 'Z');
    EXPECT_EQ(static_cast<char>(z.body[0]), 'E');
  }

  // ROLLBACK via SimpleQuery ('Q') clears FAILED_TXN -> ReadyForQuery('I'), connection healthy.
  SendFrontendPacket(sp.fds[0], 'Q', std::string_view("ROLLBACK;\0", 10));
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'C');
  {
    BackendPacket z = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(z.type, 'Z');
    EXPECT_EQ(static_cast<char>(z.body[0]), 'I');
  }

  // Verify previously prepared statement "q1" still works after ROLLBACK!
  SendBindFrame(sp.fds[0], "", "q1", {}, {"2"}, {});
  SendExecuteFrame(sp.fds[0], "", 0);
  SendFrontendPacket(sp.fds[0], 'S', "");
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, '2');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'D');
  EXPECT_EQ(ReadBackendPacket(sp.fds[0]).type, 'D');
  {
    BackendPacket cc = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(cc.type, 'C');
    size_t pos = 0;
    EXPECT_EQ(ReadCString(cc.body, &pos), "SELECT 2");
  }
  {
    BackendPacket z = ReadBackendPacket(sp.fds[0]);
    EXPECT_EQ(z.type, 'Z');
    EXPECT_EQ(static_cast<char>(z.body[0]), 'I');
  }

  // Terminate ('X') exits ServeClientFdForTest cleanly.
  SendFrontendPacket(sp.fds[0], 'X', "");
  server_thread.join();
}
