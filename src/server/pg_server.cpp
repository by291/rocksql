// =============================================================================
// server/pg_server.cpp — PostgreSQL v3 Wire Protocol TCP Server Implementation
// =============================================================================

#include "server/pg_server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <csignal>
#include <mutex>
#include <system_error>
#include <utility>

#include "server/database.hpp"
#include "server/pg_wire.hpp"
#include "server/session.hpp"

namespace rocksql {
namespace {

// Formats a thread-safe errno diagnostic for POSIX socket/pipe failures.
Status PosixError(std::string_view context, int errnum) {
  return Status::Error(
      SqlState::INTERNAL_ERROR,
      std::string(context) + ": " +
          std::error_code(errnum, std::generic_category()).message());
}

// Marks `fd` close-on-exec so child processes (e.g. `popen("psql")`) never
// inherit server listener or client sockets across `fork`/`exec`.
Status SetCloexec(int fd) {
  const int flags = ::fcntl(fd, F_GETFD, 0);
  if (flags < 0) {
    return PosixError("fcntl(F_GETFD) failed", errno);
  }
  if (::fcntl(fd, F_SETFD, flags | FD_CLOEXEC) != 0) {
    return PosixError("fcntl(F_SETFD, FD_CLOEXEC) failed", errno);
  }
  return Status::Ok();
}

// Sets or clears `O_NONBLOCK` on `fd`.
Status SetNonBlocking(int fd, bool non_blocking) {
  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0) {
    return PosixError("fcntl(F_GETFL) failed", errno);
  }
  const int updated =
      non_blocking ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK);
  if (::fcntl(fd, F_SETFL, updated) != 0) {
    return PosixError("fcntl(F_SETFL) failed", errno);
  }
  return Status::Ok();
}

// Resolves `host:port` via `getaddrinfo` (preferring IPv4 when hostnames like
// `"localhost"` yield both IPv4 and IPv6 addresses) and binds a listening socket.
Result<int> BindListenSocket(const std::string& host, uint16_t port,
                             uint16_t* out_bound_port) {
  struct addrinfo hints {};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;

  const char* node = host.empty() ? "127.0.0.1" : host.c_str();
  const std::string service = std::to_string(port);

  struct addrinfo* result = nullptr;
  const int gai_rc = ::getaddrinfo(node, service.c_str(), &hints, &result);
  if (gai_rc != 0) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("getaddrinfo(") + node + ":" + service +
            ") failed: " + ::gai_strerror(gai_rc));
  }

  // Try IPv4 candidates first so `"localhost"` binds `127.0.0.1` cleanly for
  // standard IPv4 clients (`-h 127.0.0.1`), then fall back to IPv6.
  auto try_bind_family = [&](int target_family) -> int {
    for (struct addrinfo* rp = result; rp != nullptr; rp = rp->ai_next) {
      if (target_family != AF_UNSPEC && rp->ai_family != target_family) {
        continue;
      }

      const int fd =
          ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
      if (fd < 0) {
        continue;
      }

      if (!SetCloexec(fd).ok()) {
        ::close(fd);
        continue;
      }

      const int one = 1;
      (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

      if (::bind(fd, rp->ai_addr, rp->ai_addrlen) == 0 &&
          ::listen(fd, 128) == 0) {
        return fd;
      }

      ::close(fd);
    }
    return -1;
  };

  int listen_fd = try_bind_family(AF_INET);
  if (listen_fd < 0) {
    listen_fd = try_bind_family(AF_UNSPEC);
  }
  const int saved_errno = errno;
  ::freeaddrinfo(result);

  if (listen_fd < 0) {
    return PosixError("failed to bind/listen on " + host + ":" + service,
                      saved_errno != 0 ? saved_errno : EADDRINUSE);
  }

  if (Status st = SetNonBlocking(listen_fd, true); !st.ok()) {
    ::close(listen_fd);
    return st;
  }

  // Retrieve the actual assigned port (essential when `port == 0`).
  struct sockaddr_storage ss {};
  socklen_t ss_len = sizeof(ss);
  if (::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&ss), &ss_len) !=
      0) {
    const int err = errno;
    ::close(listen_fd);
    return PosixError("getsockname failed", err);
  }

  if (ss.ss_family == AF_INET) {
    const auto* sin = reinterpret_cast<const sockaddr_in*>(&ss);
    *out_bound_port = ntohs(sin->sin_port);
  } else if (ss.ss_family == AF_INET6) {
    const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(&ss);
    *out_bound_port = ntohs(sin6->sin6_port);
  } else {
    ::close(listen_fd);
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "unexpected address family from getsockname");
  }

  return listen_fd;
}

// Formats a frontend message type byte safely for wire error responses.
// Printable ASCII characters render as `'X'`, whereas control bytes (including
// `'\0'`) are hex-escaped as `0xNN` so a NUL byte can never corrupt the
// NUL-terminated fields inside an `ErrorResponse` ('E') frame.
std::string FormatWireMessageType(char msg_type) {
  const unsigned char byte = static_cast<unsigned char>(msg_type);
  if (byte >= 0x20 && byte <= 0x7e) {
    return std::string("'") + static_cast<char>(byte) + "'";
  }

  static constexpr char kHexDigits[] = "0123456789abcdef";
  std::string out = "0x";
  out.push_back(kHexDigits[(byte >> 4) & 0x0f]);
  out.push_back(kHexDigits[byte & 0x0f]);
  return out;
}

}  // namespace

PgServer::PgServer(Database* db, std::string host, uint16_t port)
    : db_(db), host_(std::move(host)), port_(port) {}

PgServer::~PgServer() { Stop(); }

Status PgServer::Start() {
  if (db_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PgServer::Start called with null Database");
  }
  if (running_.load(std::memory_order_acquire)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PgServer is already running");
  }

  // Ensure abrupt client disconnects during server writes never raise SIGPIPE.
  // Guard with `std::call_once` so concurrent `PgServer::Start()` calls never
  // race mutating process-global signal disposition.
  static std::once_flag sigpipe_once;
  std::call_once(sigpipe_once, []() { std::signal(SIGPIPE, SIG_IGN); });

  int wakeup[2]{-1, -1};
  if (::pipe(wakeup) != 0) {
    return PosixError("pipe() for server wakeup failed", errno);
  }
  wakeup_read_fd_ = wakeup[0];
  wakeup_write_fd_ = wakeup[1];

  if (Status st = SetCloexec(wakeup_read_fd_); !st.ok()) {
    CloseServerDescriptors();
    return st;
  }
  if (Status st = SetCloexec(wakeup_write_fd_); !st.ok()) {
    CloseServerDescriptors();
    return st;
  }
  if (Status st = SetNonBlocking(wakeup_read_fd_, true); !st.ok()) {
    CloseServerDescriptors();
    return st;
  }
  if (Status st = SetNonBlocking(wakeup_write_fd_, true); !st.ok()) {
    CloseServerDescriptors();
    return st;
  }

  uint16_t actual_port = 0;
  auto fd_res = BindListenSocket(host_, port_, &actual_port);
  if (!fd_res.ok()) {
    CloseServerDescriptors();
    return fd_res.status();
  }

  listen_fd_ = fd_res.value();
  bound_port_ = actual_port;
  stop_requested_.store(false, std::memory_order_release);
  running_.store(true, std::memory_order_release);

  accept_thread_ = std::thread(&PgServer::AcceptLoop, this);
  return Status::Ok();
}

void PgServer::Stop() {
  const bool was_running = running_.exchange(false, std::memory_order_acq_rel);
  if (!was_running && !accept_thread_.joinable()) {
    CloseServerDescriptors();
    return;
  }

  stop_requested_.store(true, std::memory_order_release);

  // Wake `poll()` inside `AcceptLoop()` immediately via self-pipe.
  if (wakeup_write_fd_ >= 0) {
    const uint8_t byte = 1;
    (void)::write(wakeup_write_fd_, &byte, 1);
  }

  // Join the accept loop first so no new client worker threads can be added.
  if (accept_thread_.joinable()) {
    accept_thread_.join();
  }

  // Interrupt all still-active client sockets using `shutdown(SHUT_RDWR)`
  // while the owning worker threads retain exclusive responsibility for closing
  // their own file descriptors.
  std::vector<std::unique_ptr<ClientWorker>> to_join;
  {
    std::lock_guard<std::mutex> lock(clients_mu_);
    for (const auto& worker : workers_) {
      if (worker->fd >= 0) {
        (void)::shutdown(worker->fd, SHUT_RDWR);
      }
    }
    to_join = std::move(workers_);
  }

  for (const auto& worker : to_join) {
    if (worker->thread.joinable()) {
      worker->thread.join();
    }
  }

  CloseServerDescriptors();
}

void PgServer::AcceptLoop() {
  struct pollfd pfds[2]{};
  pfds[0].fd = listen_fd_;
  pfds[0].events = POLLIN;
  pfds[1].fd = wakeup_read_fd_;
  pfds[1].events = POLLIN;

  while (!stop_requested_.load(std::memory_order_acquire)) {
    pfds[0].revents = 0;
    pfds[1].revents = 0;

    // 50 ms timeout acts as defense-in-depth alongside instant self-pipe
    // notification via `wakeup_read_fd_`.
    const int rc = ::poll(pfds, 2, 50);
    if (rc < 0) {
      if (errno == EINTR) {
        continue;
      }
      break;
    }

    ReapFinishedWorkers();

    if (stop_requested_.load(std::memory_order_acquire) ||
        (pfds[1].revents & POLLIN) != 0) {
      break;
    }

    if ((pfds[0].revents & POLLIN) == 0) {
      continue;
    }

    // Drain all pending connections on the non-blocking listen socket.
    while (!stop_requested_.load(std::memory_order_acquire)) {
      struct sockaddr_storage client_addr {};
      socklen_t client_len = sizeof(client_addr);
      const int client_fd = ::accept(
          listen_fd_, reinterpret_cast<sockaddr*>(&client_addr), &client_len);

      if (client_fd < 0) {
        if (errno == EINTR) {
          continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
          break;
        }
        break;
      }

      // On BSD/macOS, accepted sockets can inherit `O_NONBLOCK` from the
      // listening socket. Explicitly switch to blocking mode for wire I/O,
      // set FD_CLOEXEC, disable SIGPIPE, and disable Nagle's algorithm.
      if (!SetCloexec(client_fd).ok() ||
          !SetNonBlocking(client_fd, false).ok() ||
          !PgWire::DisableSigpipe(client_fd).ok()) {
        ::close(client_fd);
        continue;
      }
      const int one = 1;
      (void)::setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

      auto worker = std::make_unique<ClientWorker>();
      worker->fd = client_fd;
      ClientWorker* raw_worker = worker.get();
      const uint32_t backend_pid =
          next_backend_pid_.fetch_add(1, std::memory_order_relaxed);

      {
        std::lock_guard<std::mutex> lock(clients_mu_);
        if (stop_requested_.load(std::memory_order_acquire)) {
          ::close(client_fd);
          break;
        }
        worker->thread = std::thread(&PgServer::HandleClient, this, raw_worker,
                                     backend_pid);
        workers_.push_back(std::move(worker));
      }
    }
  }
}

void PgServer::HandleClient(ClientWorker* worker, uint32_t backend_pid) {
  const int client_fd = worker->fd;

  ServeClientLoop(client_fd, backend_pid);

  int fd_to_close = -1;
  {
    std::lock_guard<std::mutex> lock(clients_mu_);
    fd_to_close = worker->fd;
    worker->fd = -1;
  }
  if (fd_to_close >= 0) {
    ::close(fd_to_close);
  }
  worker->done.store(true, std::memory_order_release);
}

void PgServer::ServeClientFdForTest(int fd, uint32_t backend_pid) {
  static std::once_flag sigpipe_once;
  std::call_once(sigpipe_once, []() { std::signal(SIGPIPE, SIG_IGN); });
  (void)PgWire::DisableSigpipe(fd);
  ServeClientLoop(fd, backend_pid);
}

void PgServer::ServeClientLoop(int client_fd, uint32_t backend_pid) {
  if (db_ == nullptr) {
    return;
  }

  // 1. Startup handshake (SSLRequest/GSSENCRequest negotiation + StartupMessage)
  auto startup_res = PgWire::ReadStartup(client_fd);
  if (!startup_res.ok()) {
    if (startup_res.status().sql_state() == SqlState::FEATURE_NOT_SUPPORTED) {
      (void)PgWire::SendErrorResponse(client_fd, startup_res.status());
    }
    return;
  }

  if (!PgWire::SendStartupOk(client_fd, backend_pid).ok()) {
    return;
  }

  // 2. Per-connection SQL session loop until 'X' (Terminate), EOF, or Stop().
  //    `in_extended_error` implements PostgreSQL v3 pipelined Extended Query
  //    recovery: after any error in Parse/Bind/Describe/Execute/Close, one
  //    ErrorResponse ('E') is emitted and all subsequent Extended Query frames
  //    are discarded until Sync ('S') arrives and emits ReadyForQuery ('Z').
  std::unique_ptr<Session> session = db_->CreateSession();
  bool in_extended_error = false;

  auto emit_extended_error = [&](const Status& err) -> bool {
    in_extended_error = true;
    return PgWire::SendErrorResponse(client_fd, err).ok();
  };

  while (!stop_requested_.load(std::memory_order_acquire)) {
    auto msg_res = PgWire::ReadMessage(client_fd);
    if (!msg_res.ok()) {
      if (msg_res.status().sql_state() == SqlState::PROTOCOL_VIOLATION) {
        session->OnProtocolError();
        if (!in_extended_error) {
          if (!emit_extended_error(msg_res.status())) {
            break;
          }
        }
        continue;
      }
      break;
    }

    const FrontendMessage& msg = msg_res.value();
    if (msg.is_eof || msg.type == 'X') {
      break;
    }

    // In Extended Query error-skip mode, discard everything except Sync ('S')
    // and Simple Query ('Q'), which resets the cycle and emits ReadyForQuery.
    if (in_extended_error) {
      if (msg.type == 'S') {
        session->Sync();
        in_extended_error = false;
        if (!PgWire::SendReadyForQuery(client_fd,
                                       session->TransactionStatusChar())
                 .ok()) {
          break;
        }
        continue;
      }
      if (msg.type != 'Q') {
        continue;
      }
      in_extended_error = false;
    }

    // -------------------------------------------------------------------------
    // Extended Query Protocol Messages ('P', 'B', 'D', 'E', 'C', 'H', 'S')
    // -------------------------------------------------------------------------
    if (msg.type == 'P') {
      Status st = session->Parse(msg.stmt_name, msg.query, msg.param_oids);
      if (!st.ok()) {
        if (!emit_extended_error(st)) {
          break;
        }
        continue;
      }
      if (!PgWire::SendParseComplete(client_fd).ok()) {
        break;
      }
      continue;
    }

    if (msg.type == 'B') {
      Status st = session->Bind(msg.portal_name, msg.stmt_name,
                                msg.param_formats, msg.param_values,
                                msg.result_formats);
      if (!st.ok()) {
        if (!emit_extended_error(st)) {
          break;
        }
        continue;
      }
      if (!PgWire::SendBindComplete(client_fd).ok()) {
        break;
      }
      continue;
    }

    if (msg.type == 'D') {
      auto desc_res = (msg.describe_target == 'S')
                          ? session->DescribeStatement(msg.target_name)
                          : session->DescribePortal(msg.target_name);
      if (!desc_res.ok()) {
        if (!emit_extended_error(desc_res.status())) {
          break;
        }
        continue;
      }

      const StatementDescription& desc = desc_res.value();
      if (msg.describe_target == 'S' &&
          !PgWire::SendParameterDescription(client_fd, desc.param_types).ok()) {
        break;
      }
      const Status row_st =
          desc.returns_rows
              ? PgWire::SendRowDescription(client_fd, desc.columns)
              : PgWire::SendNoData(client_fd);
      if (!row_st.ok()) {
        break;
      }
      continue;
    }

    if (msg.type == 'E') {
      auto exec_res = session->ExecutePortal(msg.portal_name, msg.max_rows);
      if (!exec_res.ok()) {
        if (!emit_extended_error(exec_res.status())) {
          break;
        }
        continue;
      }
      if (!PgWire::SendPortalExecuteResult(client_fd, exec_res.value()).ok()) {
        break;
      }
      continue;
    }

    if (msg.type == 'C') {
      Status st = (msg.close_target == 'S')
                      ? session->CloseStatement(msg.target_name)
                      : session->ClosePortal(msg.target_name);
      if (!st.ok()) {
        if (!emit_extended_error(st)) {
          break;
        }
        continue;
      }
      if (!PgWire::SendCloseComplete(client_fd).ok()) {
        break;
      }
      continue;
    }

    if (msg.type == 'H') {
      // Flush ('H'): all prior responses are already flushed eagerly to `fd`.
      continue;
    }

    if (msg.type == 'S') {
      session->Sync();
      if (!PgWire::SendReadyForQuery(client_fd,
                                     session->TransactionStatusChar())
               .ok()) {
        break;
      }
      continue;
    }

    // -------------------------------------------------------------------------
    // Simple Query Protocol ('Q') & Unsupported Frontend Messages
    // -------------------------------------------------------------------------
    if (msg.type != 'Q') {
      const Status unsupported = Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "unsupported PostgreSQL frontend message type " +
              FormatWireMessageType(msg.type));
      if (!PgWire::SendErrorResponse(client_fd, unsupported).ok() ||
          !PgWire::SendReadyForQuery(client_fd, session->TransactionStatusChar())
               .ok()) {
        break;
      }
      continue;
    }

    auto exec_res = session->Execute(msg.query);
    if (!exec_res.ok()) {
      if (!PgWire::SendErrorResponse(client_fd, exec_res.status()).ok() ||
          !PgWire::SendReadyForQuery(client_fd, session->TransactionStatusChar())
               .ok()) {
        break;
      }
      // Keep the TCP session open after SQL errors so subsequent queries work
      // (including `ROLLBACK` / `COMMIT` when `ReadyForQuery` is `'E'`).
      continue;
    }

    const std::vector<QueryResult>& results = exec_res.value();
    if (results.empty()) {
      if (!PgWire::SendEmptyQueryResponse(client_fd).ok() ||
          !PgWire::SendReadyForQuery(client_fd, session->TransactionStatusChar())
               .ok()) {
        break;
      }
      continue;
    }

    bool write_ok = true;
    for (const QueryResult& res : results) {
      if (!PgWire::SendQueryResult(client_fd, res).ok()) {
        write_ok = false;
        break;
      }
    }
    if (!write_ok ||
        !PgWire::SendReadyForQuery(client_fd, session->TransactionStatusChar())
             .ok()) {
      break;
    }
  }
}

void PgServer::ReapFinishedWorkers() {
  std::vector<std::unique_ptr<ClientWorker>> finished;
  {
    std::lock_guard<std::mutex> lock(clients_mu_);
    for (size_t i = 0; i < workers_.size();) {
      if (workers_[i]->done.load(std::memory_order_acquire)) {
        finished.push_back(std::move(workers_[i]));
        workers_[i] = std::move(workers_.back());
        workers_.pop_back();
      } else {
        ++i;
      }
    }
  }

  for (const auto& worker : finished) {
    if (worker->thread.joinable()) {
      worker->thread.join();
    }
  }
}

void PgServer::CloseServerDescriptors() noexcept {
  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  if (wakeup_read_fd_ >= 0) {
    ::close(wakeup_read_fd_);
    wakeup_read_fd_ = -1;
  }
  if (wakeup_write_fd_ >= 0) {
    ::close(wakeup_write_fd_);
    wakeup_write_fd_ = -1;
  }
}

}  // namespace rocksql
