#pragma once

// =============================================================================
// tests/unit/asio_server_test_helpers.hpp — Shared Asio Server Test Helpers
// =============================================================================
//
// Provides temp-dir guards, macOS-safe `ScopedShortUnixDir` (`sun_path` < 104B),
// RAII socketpair/TCP/UDS helpers, PostgreSQL v3 wire frame builders/readers,
// `LISTEN`/`NOTIFY` frame decoding, and `COPY` wire helpers shared across:
//   - `tests/unit/asio_server_test.cpp`
//   - `tests/unit/asio_server_wire_protocol_test.cpp`
//   - `tests/unit/asio_server_reactor_uds_test.cpp`
//
// Strictly used by `rocksql_server_wire_tests` (the sole unit binary linking
// `asio::asio`).
// =============================================================================

#include <gtest/gtest.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "server/database.hpp"
#include "server/wire/pg_wire.hpp"
#include "tests/common/test_db_fixture.hpp"

namespace rocksql::asio_test {

namespace fs = std::filesystem;

struct ScopedTempDir {
  test::ScopedTempDir dir;

  explicit ScopedTempDir(const std::string& suffix)
      : dir("rocksql_asio_server_" + suffix) {
    EXPECT_TRUE(dir.CreateDir());
  }

  [[nodiscard]] const fs::path& path() const noexcept { return dir.path(); }
};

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
};

inline void WriteAll(int fd, const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::write(fd, p + off, len - off);
    ASSERT_GT(n, 0);
    off += static_cast<size_t>(n);
  }
}

inline void ReadAll(int fd, void* data, size_t len) {
  auto* p = static_cast<uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::read(fd, p + off, len - off);
    ASSERT_GT(n, 0);
    off += static_cast<size_t>(n);
  }
}

inline void SendStartupV3(int fd, std::string_view user) {
  std::string payload;
  payload.append("user", 4);
  payload.push_back('\0');
  payload.append(user.data(), user.size());
  payload.push_back('\0');
  payload.push_back('\0');

  const uint32_t total_len = htonl(static_cast<uint32_t>(8 + payload.size()));
  const uint32_t proto_v3 = htonl(196608u);
  WriteAll(fd, &total_len, 4);
  WriteAll(fd, &proto_v3, 4);
  WriteAll(fd, payload.data(), payload.size());
}

inline void DrainUntilReadyForQuery(int fd, char* out_txn_status = nullptr) {
  while (true) {
    char type = '\0';
    uint32_t net_len = 0;
    ReadAll(fd, &type, 1);
    ReadAll(fd, &net_len, 4);
    const uint32_t len = ntohl(net_len);
    ASSERT_GE(len, 4u);
    std::string body(len - 4u, '\0');
    if (!body.empty()) {
      ReadAll(fd, body.data(), body.size());
    }
    if (type == 'Z') {
      ASSERT_EQ(body.size(), 1u);
      if (out_txn_status != nullptr) {
        *out_txn_status = body[0];
      }
      return;
    }
  }
}

inline void SendSimpleQuery(int fd, std::string_view sql) {
  const char tag = 'Q';
  const uint32_t net_len = htonl(static_cast<uint32_t>(4 + sql.size() + 1));
  WriteAll(fd, &tag, 1);
  WriteAll(fd, &net_len, 4);
  WriteAll(fd, sql.data(), sql.size());
  const char nul = '\0';
  WriteAll(fd, &nul, 1);
}

inline void SendTerminate(int fd) {
  const char tag = 'X';
  const uint32_t net_len = htonl(4u);
  WriteAll(fd, &tag, 1);
  WriteAll(fd, &net_len, 4);
}

struct WirePacket {
  char type = '\0';
  std::vector<uint8_t> body;
};

inline bool TryReadBackendPacket(int fd, WirePacket* out) {
  char type = '\0';
  const ssize_t first = ::read(fd, &type, 1);
  if (first == 0) {
    return false;
  }
  EXPECT_EQ(first, 1);
  if (first != 1) {
    return false;
  }

  uint32_t net_len = 0;
  ReadAll(fd, &net_len, 4);
  const uint32_t len = ntohl(net_len);
  EXPECT_GE(len, 4u);

  out->type = type;
  out->body.resize(len - 4u);
  if (!out->body.empty()) {
    ReadAll(fd, out->body.data(), out->body.size());
  }
  return true;
}

inline uint32_t ReadBeU32(const uint8_t* p) {
  uint32_t v = 0;
  std::memcpy(&v, p, 4);
  return ntohl(v);
}

inline std::unordered_map<char, std::string> DecodeErrorFields(
    const std::vector<uint8_t>& body) {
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
  return fields;
}

inline void DrainHandshakeCaptureKey(int fd, uint32_t* out_pid,
                                     uint32_t* out_secret) {
  while (true) {
    WirePacket pkt;
    ASSERT_TRUE(TryReadBackendPacket(fd, &pkt));
    if (pkt.type == 'K') {
      ASSERT_EQ(pkt.body.size(), 8u);
      if (out_pid != nullptr) {
        *out_pid = ReadBeU32(pkt.body.data());
      }
      if (out_secret != nullptr) {
        *out_secret = ReadBeU32(pkt.body.data() + 4);
      }
    } else if (pkt.type == 'Z') {
      ASSERT_EQ(pkt.body.size(), 1u);
      EXPECT_EQ(static_cast<char>(pkt.body[0]), 'I');
      return;
    }
  }
}

inline void SendCancelRequest(int fd, uint32_t backend_pid,
                              uint32_t secret_key) {
  const uint32_t frame[4] = {
      htonl(16u),
      htonl(PgWire::kCancelRequestCode),
      htonl(backend_pid),
      htonl(secret_key),
  };
  WriteAll(fd, frame, sizeof(frame));
}

inline bool WaitForSessionState(Database* db, uint32_t target_pid,
                                std::string_view expected_state) {
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline) {
    for (const auto& snap : db->session_registry()->Snapshot()) {
      if (snap.pid == target_pid && snap.state == expected_state) {
        return true;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  return false;
}

template <typename Pred>
bool WaitUntil(Pred&& pred,
               std::chrono::milliseconds timeout = std::chrono::seconds(5)) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (!pred()) {
    if (std::chrono::steady_clock::now() >= deadline) {
      return false;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return true;
}

inline void AppendBe16(std::string* out, int16_t v) {
  const uint16_t be = htons(static_cast<uint16_t>(v));
  out->append(reinterpret_cast<const char*>(&be), sizeof(be));
}

inline void AppendBe32(std::string* out, uint32_t v) {
  const uint32_t be = htonl(v);
  out->append(reinterpret_cast<const char*>(&be), sizeof(be));
}

inline void AppendBeI32(std::string* out, int32_t v) {
  AppendBe32(out, static_cast<uint32_t>(v));
}

inline void AppendCString(std::string* out, std::string_view sv) {
  out->append(sv.data(), sv.size());
  out->push_back('\0');
}

inline void SendFrontendPacket(int fd, char type, std::string_view body) {
  const uint32_t net_len = htonl(static_cast<uint32_t>(4 + body.size()));
  WriteAll(fd, &type, 1);
  WriteAll(fd, &net_len, 4);
  if (!body.empty()) {
    WriteAll(fd, body.data(), body.size());
  }
}

inline void SendParseFrame(int fd, std::string_view stmt_name,
                           std::string_view sql,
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

inline void SendBindFrame(
    int fd, std::string_view portal_name, std::string_view stmt_name,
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

inline void SendDescribeFrame(int fd, char target, std::string_view name) {
  std::string body;
  body.push_back(target);
  AppendCString(&body, name);
  SendFrontendPacket(fd, 'D', body);
}

inline void SendExecuteFrame(int fd, std::string_view portal_name,
                             int32_t max_rows) {
  std::string body;
  AppendCString(&body, portal_name);
  AppendBeI32(&body, max_rows);
  SendFrontendPacket(fd, 'E', body);
}

inline void SendCloseFrame(int fd, char target, std::string_view name) {
  std::string body;
  body.push_back(target);
  AppendCString(&body, name);
  SendFrontendPacket(fd, 'C', body);
}

inline void SendSyncFrame(int fd) {
  SendFrontendPacket(fd, 'S', "");
}

inline void DrainQueryCheckingNoError(int fd, char* out_txn_status = nullptr) {
  while (true) {
    WirePacket pkt;
    ASSERT_TRUE(TryReadBackendPacket(fd, &pkt));
    if (pkt.type == 'E') {
      auto fields = DecodeErrorFields(pkt.body);
      ADD_FAILURE() << "Unexpected ErrorResponse sqlstate=" << fields['C']
                    << " msg=" << fields['M'];
    } else if (pkt.type == 'Z') {
      ASSERT_EQ(pkt.body.size(), 1u);
      if (out_txn_status != nullptr) {
        *out_txn_status = static_cast<char>(pkt.body[0]);
      }
      return;
    }
  }
}

// -----------------------------------------------------------------------------
// Byte-Buffer Wire Encoding & Row/Tag Decoding Helpers
// -----------------------------------------------------------------------------

inline std::string EncodeFrontendPacketBytes(char type, std::string_view body) {
  std::string out;
  out.reserve(5u + body.size());
  out.push_back(type);
  AppendBe32(&out, static_cast<uint32_t>(4u + body.size()));
  out.append(body.data(), body.size());
  return out;
}

inline std::string EncodeBindFrameBytes(
    std::string_view portal_name, std::string_view stmt_name,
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
  return EncodeFrontendPacketBytes('B', body);
}

inline std::string EncodeDescribeFrameBytes(char target,
                                            std::string_view name) {
  std::string body;
  body.push_back(target);
  AppendCString(&body, name);
  return EncodeFrontendPacketBytes('D', body);
}

inline std::string EncodeExecuteFrameBytes(std::string_view portal_name,
                                           int32_t max_rows) {
  std::string body;
  AppendCString(&body, portal_name);
  AppendBeI32(&body, max_rows);
  return EncodeFrontendPacketBytes('E', body);
}

inline std::string EncodeSyncFrameBytes() {
  return EncodeFrontendPacketBytes('S', "");
}

inline std::string EncodeFlushFrameBytes() {
  return EncodeFrontendPacketBytes('H', "");
}

inline std::string EncodeSimpleQueryBytes(std::string_view sql) {
  std::string body(sql);
  body.push_back('\0');
  return EncodeFrontendPacketBytes('Q', body);
}

inline std::vector<std::optional<std::string>> DecodeDataRowValues(
    const std::vector<uint8_t>& body) {
  std::vector<std::optional<std::string>> cols;
  if (body.size() < 2u) {
    return cols;
  }
  uint16_t net_cols = 0;
  std::memcpy(&net_cols, body.data(), 2);
  const uint16_t num_cols = ntohs(net_cols);
  cols.reserve(num_cols);
  size_t pos = 2;
  for (uint16_t i = 0; i < num_cols && pos + 4 <= body.size(); ++i) {
    const int32_t len = static_cast<int32_t>(ReadBeU32(body.data() + pos));
    pos += 4;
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

inline std::string DecodeCommandTag(const std::vector<uint8_t>& body) {
  size_t len = body.size();
  while (len > 0 && body[len - 1] == 0) {
    --len;
  }
  return std::string(reinterpret_cast<const char*>(body.data()), len);
}

// -----------------------------------------------------------------------------
// Raw TCP & Unix Domain Socket Helpers (macOS sun_path < 104B Safe)
// -----------------------------------------------------------------------------

struct FdGuard {
  int fd = -1;

  FdGuard() = default;
  explicit FdGuard(int f) : fd(f) {}
  ~FdGuard() { reset(); }

  FdGuard(const FdGuard&) = delete;
  FdGuard& operator=(const FdGuard&) = delete;
  FdGuard(FdGuard&& other) noexcept : fd(other.fd) { other.fd = -1; }
  FdGuard& operator=(FdGuard&& other) noexcept {
    if (this != &other) {
      reset();
      fd = other.fd;
      other.fd = -1;
    }
    return *this;
  }

  void reset(int next = -1) noexcept {
    if (fd >= 0) {
      ::close(fd);
    }
    fd = next;
  }
};

inline int ConnectTcpLoopback(
    uint16_t port,
    std::chrono::milliseconds rcv_timeout = std::chrono::milliseconds{0}) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) {
    return -1;
  }
  if (rcv_timeout.count() > 0) {
    timeval tv{};
    tv.tv_sec = static_cast<time_t>(rcv_timeout.count() / 1000);
    tv.tv_usec = static_cast<suseconds_t>((rcv_timeout.count() % 1000) * 1000);
    (void)::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  }
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1) {
    ::close(fd);
    return -1;
  }
  if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) !=
      0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

inline bool TryWriteAll(int fd, const void* data, size_t len) {
  const auto* p = static_cast<const uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::send(fd, p + off, len - off, 0);
    if (n > 0) {
      off += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    return false;
  }
  return true;
}

inline bool TryReadAll(int fd, void* data, size_t len,
                       const std::atomic<bool>* abort_flag = nullptr) {
  auto* p = static_cast<uint8_t*>(data);
  size_t off = 0;
  while (off < len) {
    if (abort_flag != nullptr && abort_flag->load(std::memory_order_acquire)) {
      return false;
    }
    const ssize_t n = ::recv(fd, p + off, len - off, 0);
    if (n > 0) {
      off += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) &&
        abort_flag != nullptr) {
      continue;
    }
    return false;
  }
  return true;
}

inline bool TrySendStartupV3(int fd, std::string_view user) {
  std::string payload;
  payload.append("user", 4);
  payload.push_back('\0');
  payload.append(user.data(), user.size());
  payload.push_back('\0');
  payload.push_back('\0');

  const uint32_t total_len = htonl(static_cast<uint32_t>(8 + payload.size()));
  const uint32_t proto_v3 = htonl(196608u);
  return TryWriteAll(fd, &total_len, 4) && TryWriteAll(fd, &proto_v3, 4) &&
         TryWriteAll(fd, payload.data(), payload.size());
}

inline bool TrySendSimpleQuery(int fd, std::string_view sql) {
  const std::string pkt = EncodeSimpleQueryBytes(sql);
  return TryWriteAll(fd, pkt.data(), pkt.size());
}

inline bool TrySendTerminate(int fd) {
  const std::string pkt = EncodeFrontendPacketBytes('X', "");
  return TryWriteAll(fd, pkt.data(), pkt.size());
}

inline bool TryDrainUntilReadyForQuery(
    int fd, const std::atomic<bool>* abort_flag = nullptr) {
  while (true) {
    char type = '\0';
    uint32_t net_len = 0;
    if (!TryReadAll(fd, &type, 1, abort_flag) ||
        !TryReadAll(fd, &net_len, 4, abort_flag)) {
      return false;
    }
    const uint32_t len = ntohl(net_len);
    if (len < 4u) {
      return false;
    }
    std::string body(len - 4u, '\0');
    if (!body.empty() &&
        !TryReadAll(fd, body.data(), body.size(), abort_flag)) {
      return false;
    }
    if (type == 'Z') {
      return body.size() == 1u;
    }
  }
}

inline void CloseClientCleanlyAndWaitEof(FdGuard* client) {
  if (client == nullptr || client->fd < 0) {
    return;
  }
  SendTerminate(client->fd);
  WirePacket trailing;
  while (TryReadBackendPacket(client->fd, &trailing)) {}
  client->reset();
}

// Uses a short `/tmp` directory path so Unix domain sockets stay safely
// below macOS's 104-byte `sockaddr_un::sun_path` limit.
struct ScopedShortUnixDir {
  fs::path path;

  explicit ScopedShortUnixDir(const std::string& suffix)
      : path(fs::path("/tmp") /
             ("rsql_t_" + std::to_string(::getpid()) + "_" + suffix)) {
    std::error_code ec;
    fs::remove_all(path, ec);
    fs::create_directories(path);
  }

  ~ScopedShortUnixDir() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
};

inline uint16_t ReserveFreeLoopbackTcpPort() {
  FdGuard sock(::socket(AF_INET, SOCK_STREAM, 0));
  if (sock.fd < 0) {
    return 0;
  }
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = 0;
  if (::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1) {
    return 0;
  }
  if (::bind(sock.fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) !=
      0) {
    return 0;
  }
  socklen_t len = sizeof(addr);
  if (::getsockname(sock.fd, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
    return 0;
  }
  return ntohs(addr.sin_port);
}

inline bool CanBindLoopbackTcpPort(uint16_t port) {
  FdGuard sock(::socket(AF_INET, SOCK_STREAM, 0));
  if (sock.fd < 0) {
    return false;
  }
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr) != 1) {
    return false;
  }
  return ::bind(sock.fd, reinterpret_cast<const sockaddr*>(&addr),
                sizeof(addr)) == 0;
}

inline int ConnectUnixDomainSocket(std::string_view sock_path) {
  sockaddr_un addr{};
  if (sock_path.size() >= sizeof(addr.sun_path)) {
    return -1;
  }
  const int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) {
    return -1;
  }
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, sock_path.data(), sock_path.size() + 1);
  if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) !=
      0) {
    ::close(fd);
    return -1;
  }
  return fd;
}

inline FdGuard BindUnixSocket(std::string_view sock_path, bool listen_socket) {
  sockaddr_un addr{};
  if (sock_path.size() >= sizeof(addr.sun_path)) {
    return FdGuard{};
  }
  FdGuard sock(::socket(AF_UNIX, SOCK_STREAM, 0));
  if (sock.fd < 0) {
    return FdGuard{};
  }
  addr.sun_family = AF_UNIX;
  std::memcpy(addr.sun_path, sock_path.data(), sock_path.size() + 1);
  if (::bind(sock.fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) !=
      0) {
    return FdGuard{};
  }
  if (listen_socket && ::listen(sock.fd, 4) != 0) {
    return FdGuard{};
  }
  return sock;
}

// -----------------------------------------------------------------------------
// LISTEN / NOTIFY Async Push Helpers
// -----------------------------------------------------------------------------

struct DecodedNotificationFrame {
  uint32_t sender_pid = 0;
  std::string channel;
  std::string payload;
};

inline DecodedNotificationFrame DecodeNotificationBody(
    const std::vector<uint8_t>& body) {
  DecodedNotificationFrame out;
  if (body.size() < 6u) {
    return out;
  }
  out.sender_pid = ReadBeU32(body.data());
  const auto* ch_start = reinterpret_cast<const char*>(body.data() + 4u);
  const auto* end = reinterpret_cast<const char*>(body.data() + body.size());
  const auto* ch_nul = std::find(ch_start, end, '\0');
  if (ch_nul == end) {
    return out;
  }
  out.channel.assign(ch_start, ch_nul);

  const auto* pay_start = ch_nul + 1;
  const auto* pay_nul = std::find(pay_start, end, '\0');
  out.payload.assign(pay_start, pay_nul);
  return out;
}

inline bool WaitReadableWithinMs(int fd, int timeout_ms) {
  struct pollfd pfd{};
  pfd.fd = fd;
  pfd.events = POLLIN;
  const int rc = ::poll(&pfd, 1, timeout_ms);
  return rc > 0 && (pfd.revents & POLLIN) != 0;
}

// -----------------------------------------------------------------------------
// COPY Wire Protocol Frame Helpers
// -----------------------------------------------------------------------------

inline void SendCopyDataFrame(int fd, std::string_view payload) {
  const char tag = 'd';
  const uint32_t net_len = htonl(static_cast<uint32_t>(4u + payload.size()));
  WriteAll(fd, &tag, 1);
  WriteAll(fd, &net_len, 4);
  if (!payload.empty()) {
    WriteAll(fd, payload.data(), payload.size());
  }
}

inline void SendCopyDoneFrame(int fd) {
  const char tag = 'c';
  const uint32_t net_len = htonl(4u);
  WriteAll(fd, &tag, 1);
  WriteAll(fd, &net_len, 4);
}

inline void SendCopyFailFrame(int fd, std::string_view reason) {
  const char tag = 'f';
  const uint32_t net_len =
      htonl(static_cast<uint32_t>(4u + reason.size() + 1u));
  WriteAll(fd, &tag, 1);
  WriteAll(fd, &net_len, 4);
  if (!reason.empty()) {
    WriteAll(fd, reason.data(), reason.size());
  }
  const char nul = '\0';
  WriteAll(fd, &nul, 1);
}

inline void SendFlushFrame(int fd) {
  const char tag = 'H';
  const uint32_t net_len = htonl(4u);
  WriteAll(fd, &tag, 1);
  WriteAll(fd, &net_len, 4);
}

}  // namespace rocksql::asio_test
