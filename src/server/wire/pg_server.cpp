// =============================================================================
// server/wire/pg_server.cpp — Multi-Reactor Coroutine PostgreSQL v3 Server
// =============================================================================
//
// Implements `PgServer` using standalone Asio + C++20 coroutines:
//   - `N` independent `ReactorShard` instances (`--io-threads`), each owning
//     a single-threaded `asio::io_context(1)`, `work_guard`, lock-free
//     `InflightWireTaskTracker`, `alignas(128)` `WireIoCounters`, OS thread
//     (`rsql-io-<idx>`), and zero-lock `active_sockets_` map.
//   - Reactor 0 (`reactors_[0]`) runs `TcpAcceptLoop()` and optional
//     `UnixAcceptLoop()`, accepts sockets directly onto round-robin target
//     shard `io_context`s, enforces the global `max_connections_` cap atomically
//     via `active_connections_`, and posts connection startup onto the target
//     shard via `DispatchAcceptedSocket(...)`.
//   - Borrows `Database`'s single unified `CooperativeScheduler` directly
//     (zero duplicate thread pools) to execute offloaded `Session` work under
//     MLFQ core budgets and cooperative yield discipline.
//   - Deterministic FIFO-ordered `Stop()` drains Reactor 0 accept loops BEFORE
//     Reactor 0 posts per-shard client shutdown to shards `0..N-1`, ensuring
//     every in-flight accepted socket handoff is accounted for before
//     `work_guard` release, thread join, and `InflightWireTaskTracker` drain.
// =============================================================================

#include "server/wire/pg_server.hpp"

#include <fcntl.h>
#include <fmt/format.h>
#include <pthread.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <asio/as_tuple.hpp>
#include <asio/awaitable.hpp>
#include <asio/co_spawn.hpp>
#include <asio/detached.hpp>
#include <asio/executor_work_guard.hpp>
#include <asio/generic/stream_protocol.hpp>
#include <asio/io_context.hpp>
#include <asio/ip/tcp.hpp>
#include <asio/local/stream_protocol.hpp>
#include <asio/post.hpp>
#include <asio/use_awaitable.hpp>
#include "common/obs/logging.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/base/config.hpp"
#include "common/base/scope_exit.hpp"
#include "common/obs/session_activity.hpp"
#include "runtime/cooperative_scheduler.hpp"
#include "server/concurrency_policy.hpp"
#include "server/database.hpp"
#include "server/resource_scheduler.hpp"
#include "server/wire/pg_connection.hpp"
#include "server/wire/pg_wire.hpp"
#include "server/wire/pg_wire_async.hpp"

namespace rocksql {
namespace {

constexpr auto kAsTuple = asio::as_tuple(asio::use_awaitable);

// Resolves effective reactor shard count (`0` => `clamp(hw / 2, 1, 4)` with
// `hw` falling back to `4` if unknown; non-zero => `min(requested, kMaxIoThreads)`).
uint32_t ResolveIoThreads(uint32_t requested) noexcept {
  if (requested > 0) {
    return std::min(requested, kMaxIoThreads);
  }
  const uint32_t hw_raw = std::thread::hardware_concurrency();
  const uint32_t hw = (hw_raw > 0) ? hw_raw : 4u;
  return std::clamp<uint32_t>(hw / 2u, 1u, 4u);
}

// Best-effort POSIX thread naming (`rsql-io-<idx>`, truncated to Linux's
// 15-character `TASK_COMM_LEN - 1` limit) for profiler and debugger clarity.
void SetCurrentThreadName(std::string_view name) noexcept {
  char buf[16]{};
  const size_t copy_len = std::min<size_t>(name.size(), sizeof(buf) - 1);
  if (copy_len > 0) {
    std::memcpy(buf, name.data(), copy_len);
  }
  buf[copy_len] = '\0';
#if defined(__APPLE__)
  (void)::pthread_setname_np(buf);
#elif defined(__linux__)
  (void)::pthread_setname_np(::pthread_self(), buf);
#else
  (void)buf;
#endif
}

// Marks `fd` close-on-exec so child processes (e.g. `popen("psql")`) never
// inherit server listener or client sockets across `fork`/`exec`.
void BestEffortSetCloexec(int fd) noexcept {
  if (fd < 0) {
    return;
  }
  const int flags = ::fcntl(fd, F_GETFD, 0);
  if (flags >= 0) {
    (void)::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
  }
}

std::string FormatTcpEndpoint(const asio::ip::tcp::endpoint& ep) {
  if (ep.address().is_v6()) {
    return fmt::format("[{}]:{}", ep.address().to_string(), ep.port());
  }
  return fmt::format("{}:{}", ep.address().to_string(), ep.port());
}

void SuppressProcessSigpipeOnce() {
  static std::once_flag sigpipe_once;
  std::call_once(sigpipe_once, []() { std::signal(SIGPIPE, SIG_IGN); });
}

template <typename SocketType>
bool ShutdownAndCloseSocket(SocketType& sock) noexcept {
  if (!sock.is_open()) {
    return false;
  }
  asio::error_code ec;
  sock.shutdown(asio::socket_base::shutdown_both, ec);
  sock.close(ec);
  return true;
}

void AccumulateWireIoCounters(const wire_async::WireIoCounters& src,
                              WireIoStats* dst) noexcept {
  dst->read_syscalls += src.read_syscalls.load(std::memory_order_relaxed);
  dst->write_syscalls += src.write_syscalls.load(std::memory_order_relaxed);
  dst->scheduler_hops += src.scheduler_hops.load(std::memory_order_relaxed);
  dst->fused_pipeline_hops +=
      src.fused_pipeline_hops.load(std::memory_order_relaxed);
}

}  // namespace

struct PgServer::Impl {
  // Per-reactor cache-line-isolated state (`128` bytes covers both 64B x86
  // and 128B Apple Silicon coherence lines to prevent cross-reactor false
  // sharing). `active_sockets_`, `shutdown_posted_`, and `interrupted_clients_`
  // are accessed strictly on `thread` (zero mutexes on the I/O hot path).
  struct alignas(128) ReactorShard {
    using WorkGuard =
        asio::executor_work_guard<asio::io_context::executor_type>;

    size_t index = 0;
    std::unique_ptr<asio::io_context> io_ctx;
    std::optional<WorkGuard> work_guard;
    std::shared_ptr<InflightWireTaskTracker> inflight_tracker;
    std::shared_ptr<wire_async::WireIoCounters> io_counters;
    std::thread thread;

    // Accessed strictly on `thread` — no mutex required:
    std::unordered_map<uint32_t, std::shared_ptr<wire_async::AsyncStream>>
        active_sockets_;
    bool shutdown_posted_ = false;
    size_t interrupted_clients_ = 0;

    void MaybeReleaseWorkGuard() noexcept {
      if (shutdown_posted_ && active_sockets_.empty()) {
        work_guard.reset();
      }
    }
  };

  Impl(Database* db, std::string host, uint16_t port, uint32_t worker_threads,
       uint32_t max_connections, uint32_t max_worker_threads,
       uint32_t io_threads, std::string unix_socket_dir)
      : db_(db),
        host_(std::move(host)),
        port_(port),
        requested_worker_threads_(worker_threads),
        requested_max_worker_threads_(max_worker_threads),
        max_connections_(max_connections),
        unix_socket_dir_(std::move(unix_socket_dir)) {
    const DbConfig base_cfg = (db != nullptr) ? db->config() : DbConfig{};
    const ConcurrencyPolicy resolved = ConcurrencyPolicy::Resolve(
        base_cfg, /*hw_threads=*/0, worker_threads, max_worker_threads);
    worker_threads_ = resolved.compute_cores;
    max_worker_threads_ = resolved.max_threads;

    const uint32_t effective_io_req =
        (io_threads > 0) ? io_threads : base_cfg.io_threads;
    io_threads_ = ResolveIoThreads(effective_io_req);
  }

  // Atomically reserves one global connection slot against `max_connections_`
  // across all reactor shards (`0` disables the cap).
  [[nodiscard]] bool TryReserveConnectionSlot() noexcept {
    if (max_connections_ == 0) {
      active_connections_.fetch_add(1, std::memory_order_relaxed);
      return true;
    }
    uint32_t current = active_connections_.load(std::memory_order_relaxed);
    while (current < max_connections_) {
      if (active_connections_.compare_exchange_weak(
              current, current + 1, std::memory_order_acq_rel,
              std::memory_order_relaxed)) {
        return true;
      }
    }
    return false;
  }

  void ReleaseConnectionSlot() noexcept {
    active_connections_.fetch_sub(1, std::memory_order_acq_rel);
  }

  // Resolves `(host_, port_)` preferring IPv4 candidates (so `"localhost"`
  // binds `127.0.0.1` cleanly for IPv4 `psql -h 127.0.0.1` clients) and opens
  // `tcp_acceptor_` on Reactor 0 (`reactors_[0]->io_ctx`).
  Status OpenTcpAcceptor() {
    asio::ip::tcp::resolver resolver(*reactors_[0]->io_ctx);
    asio::error_code ec;
    const std::string bind_host = host_.empty() ? "127.0.0.1" : host_;
    const std::string service = std::to_string(port_);

    auto endpoints = resolver.resolve(bind_host, service,
                                      asio::ip::tcp::resolver::passive, ec);
    if (ec) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "resolve({}:{}) failed: {}", bind_host, service,
                            ec.message());
    }

    auto try_bind = [&](bool ipv4_only) -> asio::error_code {
      asio::error_code last_ec = asio::error::address_in_use;
      for (const auto& entry : endpoints) {
        const asio::ip::tcp::endpoint ep = entry.endpoint();
        if (ipv4_only && !ep.address().is_v4()) {
          continue;
        }

        asio::ip::tcp::acceptor candidate(*reactors_[0]->io_ctx);
        asio::error_code step_ec;
        (void)candidate.open(ep.protocol(), step_ec);
        if (step_ec) {
          last_ec = step_ec;
          continue;
        }

        BestEffortSetCloexec(candidate.native_handle());
        (void)candidate.set_option(asio::socket_base::reuse_address(true),
                                   step_ec);
        (void)candidate.bind(ep, step_ec);
        if (step_ec) {
          last_ec = step_ec;
          continue;
        }

        (void)candidate.listen(asio::socket_base::max_listen_connections,
                               step_ec);
        if (step_ec) {
          last_ec = step_ec;
          continue;
        }

        const auto local_ep = candidate.local_endpoint(step_ec);
        if (step_ec) {
          last_ec = step_ec;
          continue;
        }

        bound_port_ = local_ep.port();
        tcp_acceptor_ = std::move(candidate);
        return {};
      }
      return last_ec;
    };

    asio::error_code bind_ec = try_bind(/*ipv4_only=*/true);
    if (bind_ec) {
      bind_ec = try_bind(/*ipv4_only=*/false);
    }
    if (bind_ec) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "failed to bind/listen on {}:{}: {}", bind_host,
                            service, bind_ec.message());
    }

    return Status::Ok();
  }

  // Opens the optional PostgreSQL-compatible Unix domain socket listener at
  // `<unix_socket_dir_>/.s.PGSQL.<bound_port_>` on Reactor 0. Must be called
  // after `OpenTcpAcceptor()` so `bound_port_` is already resolved.
  Status OpenUnixAcceptor() {
    if (unix_socket_dir_.empty()) {
      return Status::Ok();
    }

    std::error_code fs_ec;
    const std::filesystem::path dir_path(unix_socket_dir_);
    const std::filesystem::file_status dir_status =
        std::filesystem::status(dir_path, fs_ec);
    if (fs_ec) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "unix_socket_dir '{}' is not accessible: {}",
                            unix_socket_dir_, fs_ec.message());
    }
    if (!std::filesystem::exists(dir_status) ||
        !std::filesystem::is_directory(dir_status)) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "unix_socket_dir '{}' does not exist or is not a directory",
          unix_socket_dir_);
    }

    const std::string socket_path =
        (dir_path / fmt::format(".s.PGSQL.{}", bound_port_)).string();

    // POSIX `sockaddr_un::sun_path` is a fixed buffer (104 bytes on macOS,
    // 108 on Linux) that must include a trailing NUL byte. Reject oversized
    // paths upfront instead of allowing silent truncation.
    if (socket_path.size() >= sizeof(sockaddr_un::sun_path)) {
      return Status::Errorf(
          SqlState::INTERNAL_ERROR,
          "unix socket path '{}' ({} bytes) exceeds OS sun_path limit ({} "
          "bytes)",
          socket_path, socket_path.size(), sizeof(sockaddr_un::sun_path) - 1);
    }

    // Use `lstat()` so symlinks are never followed or misclassified as sockets.
    struct stat st{};
    if (::lstat(socket_path.c_str(), &st) == 0) {
      if (!S_ISSOCK(st.st_mode)) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "existing non-socket file at '{}'; refusing to overwrite",
            socket_path);
      }

      // Probe the existing socket inode with a non-blocking `AF_UNIX`
      // `connect()` to distinguish a live listening server from a stale socket
      // file left behind after an ungraceful exit.
      const int probe_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
      if (probe_fd < 0) {
        const int err = errno;
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "failed to create AF_UNIX probe socket for '{}': {}", socket_path,
            std::strerror(err));
      }
      ScopeExit close_probe([probe_fd]() noexcept { ::close(probe_fd); });
      BestEffortSetCloexec(probe_fd);

      const int flags = ::fcntl(probe_fd, F_GETFL, 0);
      if (flags < 0 || ::fcntl(probe_fd, F_SETFL, flags | O_NONBLOCK) < 0) {
        const int err = errno;
        return Status::Errorf(
            SqlState::INTERNAL_ERROR,
            "failed to configure non-blocking probe socket for '{}': {}",
            socket_path, std::strerror(err));
      }

      sockaddr_un probe_addr{};
      probe_addr.sun_family = AF_UNIX;
      std::memcpy(probe_addr.sun_path, socket_path.data(),
                  socket_path.size() + 1);

      int rc = 0;
      do {
        rc = ::connect(probe_fd, reinterpret_cast<const sockaddr*>(&probe_addr),
                       sizeof(probe_addr));
      } while (rc != 0 && errno == EINTR);

      if (rc == 0) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR, "unix socket '{}' is already in use ({})",
            socket_path,
            asio::error_code(asio::error::address_in_use).message());
      }

      const int connect_err = errno;
      if (connect_err == EAGAIN || connect_err == EWOULDBLOCK ||
          connect_err == EINPROGRESS || connect_err == EALREADY ||
          connect_err == EISCONN) {
        return Status::Errorf(
            SqlState::INTERNAL_ERROR, "unix socket '{}' is already in use ({})",
            socket_path,
            asio::error_code(asio::error::address_in_use).message());
      }

      if (connect_err != ECONNREFUSED) {
        return Status::Errorf(SqlState::INTERNAL_ERROR,
                              "failed to probe existing unix socket '{}': {}",
                              socket_path, std::strerror(connect_err));
      }

      // `ECONNREFUSED` proves no live process is listening on this socket;
      // safe to unlink the stale inode before rebinding.
      if (::unlink(socket_path.c_str()) != 0) {
        const int unlink_err = errno;
        return Status::Errorf(SqlState::INTERNAL_ERROR,
                              "failed to unlink stale unix socket '{}': {}",
                              socket_path, std::strerror(unlink_err));
      }
    } else {
      const int lstat_err = errno;
      if (lstat_err != ENOENT) {
        return Status::Errorf(SqlState::INTERNAL_ERROR,
                              "failed to stat unix socket path '{}': {}",
                              socket_path, std::strerror(lstat_err));
      }
    }

    asio::local::stream_protocol::acceptor candidate(*reactors_[0]->io_ctx);
    asio::error_code step_ec;
    (void)candidate.open(asio::local::stream_protocol(), step_ec);
    if (step_ec) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "failed to open unix socket acceptor: {}",
                            step_ec.message());
    }
    BestEffortSetCloexec(candidate.native_handle());

    (void)candidate.bind(asio::local::stream_protocol::endpoint(socket_path),
                         step_ec);
    if (step_ec) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "failed to bind unix socket '{}': {}", socket_path,
                            step_ec.message());
    }

    // Record `created_unix_socket_path_` immediately after `bind()` creates the
    // socket inode so any failure in `chmod`/`listen`/thread spawn unlinks it.
    {
      std::lock_guard<std::mutex> path_lock(unix_socket_path_mu_);
      created_unix_socket_path_ = socket_path;
    }

    // Restrict socket access to the owning OS user (`0700`): RockSQL relies on
    // trust auth (`AuthenticationOk`), so owner-only permissions prevent other
    // local users on shared hosts from connecting via `/tmp/.s.PGSQL.<port>`.
    if (::chmod(socket_path.c_str(), 0700) != 0) {
      const int chmod_err = errno;
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "failed to chmod(0700) unix socket '{}': {}",
                            socket_path, std::strerror(chmod_err));
    }

    (void)candidate.listen(asio::socket_base::max_listen_connections, step_ec);
    if (step_ec) {
      return Status::Errorf(SqlState::INTERNAL_ERROR,
                            "failed to listen on unix socket '{}': {}",
                            socket_path, step_ec.message());
    }

    unix_acceptor_ = std::move(candidate);
    return Status::Ok();
  }

  // Cleans up partially initialized `Start()` state on failure (closing any
  // opened acceptors, unlinking any created UDS path, and releasing shards).
  void CleanupStartFailure() noexcept {
    tcp_acceptor_.reset();
    unix_acceptor_.reset();
    bound_port_ = 0;

    std::string sock_to_unlink;
    {
      std::lock_guard<std::mutex> path_lock(unix_socket_path_mu_);
      sock_to_unlink = std::move(created_unix_socket_path_);
      created_unix_socket_path_.clear();
    }
    if (!sock_to_unlink.empty()) {
      (void)::unlink(sock_to_unlink.c_str());
    }

    {
      std::lock_guard<std::mutex> stats_lock(stats_mu_);
      live_shard_counters_.clear();
    }
    for (auto& shard : reactors_) {
      if (shard) {
        shard->work_guard.reset();
        if (shard->inflight_tracker) {
          shard->inflight_tracker->WaitDrained();
          shard->inflight_tracker.reset();
        }
      }
    }
    reactors_.clear();
    scheduler_ = nullptr;
    tcp_accept_running_ = false;
    unix_accept_running_ = false;
    client_shutdown_dispatched_ = false;
    active_connections_.store(0, std::memory_order_release);
    running_.store(false, std::memory_order_release);
  }

  // Runs exclusively on `shard`'s reactor thread. Marks shutdown on `shard`,
  // closes every active client socket owned by `shard`, and releases
  // `shard.work_guard` once no active coroutines remain on `shard`.
  static void InitiateClientShutdownOnShard(ReactorShard& shard) {
    shard.shutdown_posted_ = true;
    shard.interrupted_clients_ = 0;
    for (auto& [pid, stream] : shard.active_sockets_) {
      (void)pid;
      if (stream && ShutdownAndCloseSocket(*stream)) {
        ++shard.interrupted_clients_;
      }
    }
    shard.MaybeReleaseWorkGuard();
  }

  // Runs exclusively on Reactor 0. Once every accept loop on Reactor 0 has
  // exited (`!tcp_accept_running_ && !unix_accept_running_`) and shutdown has
  // been requested, posts `InitiateClientShutdownOnShard` to every shard
  // `0..N-1`.
  //
  // FIFO Ordering Invariant:
  //   All `DispatchAcceptedSocket` calls originate strictly on Reactor 0 inside
  //   the accept loops. Posting `InitiateClientShutdownOnShard` only AFTER
  //   every accept loop has exited guarantees that any `asio::post` handoff
  //   enqueued on `*shard.io_ctx` prior to accept exit executes on `shard`
  //   strictly BEFORE `InitiateClientShutdownOnShard` sets `shutdown_posted_`.
  void MaybeDispatchClientShutdownFromReactor0() {
    if (client_shutdown_dispatched_ ||
        !stop_requested_.load(std::memory_order_acquire) ||
        tcp_accept_running_ || unix_accept_running_) {
      return;
    }
    client_shutdown_dispatched_ = true;

    for (const auto& shard_ptr : reactors_) {
      ReactorShard* shard = shard_ptr.get();
      asio::post(*shard->io_ctx,
                 [shard]() { InitiateClientShutdownOnShard(*shard); });
    }
  }

  // Runs exclusively on Reactor 0. Closes open acceptors so suspended
  // `async_accept` coroutines wake with `operation_aborted` and unwind.
  void InitiateAcceptShutdownOnReactor0() {
    if (tcp_acceptor_.has_value() && tcp_acceptor_->is_open()) {
      asio::error_code ec;
      (void)tcp_acceptor_->close(ec);
    }
    if (unix_acceptor_.has_value() && unix_acceptor_->is_open()) {
      asio::error_code ec;
      (void)unix_acceptor_->close(ec);
    }
    MaybeDispatchClientShutdownFromReactor0();
  }

  ReactorShard& NextTargetShard() noexcept {
    return *reactors_[next_reactor_idx_.fetch_add(1,
                                                  std::memory_order_relaxed) %
                      reactors_.size()];
  }

  // Runs exclusively on Reactor 0. Applies common socket options (`FD_CLOEXEC`,
  // `SO_NOSIGPIPE`), enforces `max_connections_`, wraps the socket in
  // `AsyncStream`, and dispatches it onto `shard`.
  template <typename SocketType>
  void FinishAcceptedSocket(ReactorShard& shard, SocketType& sock,
                            std::string peer_addr) {
    BestEffortSetCloexec(sock.native_handle());
    (void)PgWire::DisableSigpipe(sock.native_handle());

    if (!TryReserveConnectionSlot()) {
      RSQL_LOG(
          AUDIT, WARN, "connection_rejected_max_limit", KV("peer", peer_addr),
          KV("active", active_connections_.load(std::memory_order_relaxed)),
          KV("max", max_connections_));
      (void)ShutdownAndCloseSocket(sock);
      return;
    }

    auto stream = std::make_shared<wire_async::AsyncStream>(std::move(sock));
    DispatchAcceptedSocket(shard, std::move(stream), std::move(peer_addr));
  }

  // Runs exclusively on Reactor 0 (shared by TCP and UDS accept loops).
  // Assigns `backend_pid` and `secret_key` on Reactor 0 and posts connection
  // registration + `PgConnection::Serve` spawning onto `*shard.io_ctx`.
  // Caller MUST have reserved one connection slot via
  // `TryReserveConnectionSlot()`.
  void DispatchAcceptedSocket(ReactorShard& shard,
                              std::shared_ptr<wire_async::AsyncStream> stream,
                              std::string peer_addr) {
    const uint32_t backend_pid =
        next_backend_pid_.fetch_add(1, std::memory_order_relaxed);
    const uint32_t secret_key = NextSecretKey();

    try {
      asio::post(*shard.io_ctx, [this, &shard, stream = std::move(stream),
                                 backend_pid, secret_key,
                                 peer_addr = std::move(peer_addr)]() mutable {
        // Re-check shutdown on the target reactor thread so a socket that
        // crossed paths with `Stop()` drops cleanly without spawning an
        // uninterruptible coroutine.
        if (stop_requested_.load(std::memory_order_acquire) ||
            shard.shutdown_posted_) {
          if (stream) {
            (void)ShutdownAndCloseSocket(*stream);
          }
          ReleaseConnectionSlot();
          shard.MaybeReleaseWorkGuard();
          return;
        }

        shard.active_sockets_.emplace(backend_pid, stream);

        try {
          asio::co_spawn(
              *shard.io_ctx,
              [this, &shard, stream, backend_pid, secret_key,
               peer_addr =
                   std::move(peer_addr)]() mutable -> asio::awaitable<void> {
                ScopeExit on_conn_exit(
                    [this, &shard, stream, backend_pid]() noexcept {
                      shard.active_sockets_.erase(backend_pid);
                      // Release slot BEFORE closing socket so a client
                      // observing EOF immediately sees the freed capacity.
                      ReleaseConnectionSlot();
                      if (stream && stream->is_open()) {
                        asio::error_code close_ec;
                        (void)stream->close(close_ec);
                      }
                      shard.MaybeReleaseWorkGuard();
                    });

                co_await PgConnection::Serve(
                    stream, backend_pid, secret_key, std::move(peer_addr), db_,
                    *scheduler_, stop_requested_, shard.inflight_tracker,
                    shard.io_counters);
              },
              asio::detached);
        } catch (const std::exception& ex) {
          RSQL_LOG(OPS, ERROR, "connection_spawn_failed",
                   KV("conn_id", backend_pid), KV("msg", ex.what()));
          shard.active_sockets_.erase(backend_pid);
          ReleaseConnectionSlot();
          if (stream) {
            (void)ShutdownAndCloseSocket(*stream);
          }
          shard.MaybeReleaseWorkGuard();
        }
      });
    } catch (const std::exception& ex) {
      RSQL_LOG(OPS, ERROR, "connection_dispatch_failed",
               KV("conn_id", backend_pid), KV("msg", ex.what()));
      ReleaseConnectionSlot();
      if (stream) {
        (void)ShutdownAndCloseSocket(*stream);
      }
    }
  }

  // Runs exclusively on Reactor 0 (`reactors_[0]`).
  asio::awaitable<void> TcpAcceptLoop() {
    ScopeExit on_exit([this]() noexcept {
      tcp_accept_running_ = false;
      MaybeDispatchClientShutdownFromReactor0();
    });

    while (!stop_requested_.load(std::memory_order_acquire) &&
           tcp_acceptor_.has_value() && tcp_acceptor_->is_open()) {
      ReactorShard& shard = NextTargetShard();
      asio::ip::tcp::socket tcp_sock(*shard.io_ctx);
      auto [ec] = co_await tcp_acceptor_->async_accept(tcp_sock, kAsTuple);

      // Re-check `stop_requested_` immediately upon resumption: if shutdown
      // already ran while an `async_accept` completion was queued with `!ec`,
      // drop the newly accepted socket instead of dispatching a new connection.
      if (stop_requested_.load(std::memory_order_acquire)) {
        (void)ShutdownAndCloseSocket(tcp_sock);
        break;
      }

      if (ec) {
        if (ec == asio::error::operation_aborted ||
            ec == asio::error::bad_descriptor) {
          break;
        }
        RSQL_LOG(OPS, WARN, "accept_error", KV("msg", ec.message()));
        continue;
      }

      asio::error_code opt_ec;
      (void)tcp_sock.set_option(asio::ip::tcp::no_delay(true), opt_ec);

      asio::error_code ep_ec;
      const auto remote_ep = tcp_sock.remote_endpoint(ep_ec);
      std::string peer_addr =
          ep_ec ? std::string("unknown") : FormatTcpEndpoint(remote_ep);

      FinishAcceptedSocket(shard, tcp_sock, std::move(peer_addr));
    }
  }

  // Runs exclusively on Reactor 0 (`reactors_[0]`).
  asio::awaitable<void> UnixAcceptLoop() {
    ScopeExit on_exit([this]() noexcept {
      unix_accept_running_ = false;
      MaybeDispatchClientShutdownFromReactor0();
    });

    while (!stop_requested_.load(std::memory_order_acquire) &&
           unix_acceptor_.has_value() && unix_acceptor_->is_open()) {
      ReactorShard& shard = NextTargetShard();
      asio::local::stream_protocol::socket unix_sock(*shard.io_ctx);
      auto [ec] = co_await unix_acceptor_->async_accept(unix_sock, kAsTuple);

      // Re-check `stop_requested_` immediately upon resumption so a socket
      // accepted concurrently with `Stop()` is closed instead of spawned.
      if (stop_requested_.load(std::memory_order_acquire)) {
        (void)ShutdownAndCloseSocket(unix_sock);
        break;
      }

      if (ec) {
        if (ec == asio::error::operation_aborted ||
            ec == asio::error::bad_descriptor) {
          break;
        }
        RSQL_LOG(OPS, WARN, "unix_accept_error", KV("msg", ec.message()));
        continue;
      }

      FinishAcceptedSocket(shard, unix_sock, "unix");
    }
  }

  Database* db_ = nullptr;
  std::string host_;
  uint16_t port_ = 0;
  uint16_t bound_port_ = 0;
  uint32_t requested_worker_threads_ = 0;
  uint32_t requested_max_worker_threads_ = 0;
  uint32_t worker_threads_ = 4;
  uint32_t max_worker_threads_ = 64;
  uint32_t max_connections_ = 1024;
  uint32_t io_threads_ = 1;
  std::string unix_socket_dir_;

  mutable std::mutex unix_socket_path_mu_;
  std::string created_unix_socket_path_;

  std::atomic<bool> running_{false};
  std::atomic<bool> stop_requested_{false};
  std::atomic<uint32_t> next_backend_pid_{1000};
  std::atomic<uint32_t> active_connections_{0};
  std::atomic<uint64_t> next_reactor_idx_{0};

  // Serializes `Start()` and `Stop()` so concurrent `Stop()` calls are safely
  // idempotent and never race joining reactor threads or tearing down shards.
  std::mutex lifecycle_mu_;

  // Protects `retired_io_stats_` and `live_shard_counters_` so
  // `GetWireIoStats()` remains race-free even if queried concurrently with
  // `Start()`/`Stop()` while never blocking on `lifecycle_mu_` joins.
  mutable std::mutex stats_mu_;
  WireIoStats retired_io_stats_;
  std::vector<std::shared_ptr<wire_async::WireIoCounters>> live_shard_counters_;

  // Persistent counter bucket for `ServeClientFdForTest()` so socketpair
  // unit tests accumulate cleanly into `GetWireIoStats()`.
  std::shared_ptr<wire_async::WireIoCounters> test_io_counters_ =
      std::make_shared<wire_async::WireIoCounters>();

  // Non-owning pointer borrowed from `db_->resource_scheduler()->scheduler()`.
  // Never stopped by `PgServer::Stop()`; owned exclusively by
  // `ResourceScheduler`.
  CooperativeScheduler* scheduler_ = nullptr;

  // Lifecycle-scoped Multi-Reactor shard array recreated per `Start()`/`Stop()`
  // cycle. Reactor 0 also owns `tcp_acceptor_` and optional `unix_acceptor_`.
  std::vector<std::unique_ptr<ReactorShard>> reactors_;
  std::optional<asio::ip::tcp::acceptor> tcp_acceptor_;
  std::optional<asio::local::stream_protocol::acceptor> unix_acceptor_;

  // Runs exclusively on Reactor 0. Generates a non-zero 32-bit secret key
  // for `BackendKeyData` ('K') so wire `CancelRequest` probes cannot succeed
  // with trivial PID guesswork.
  uint32_t NextSecretKey() noexcept {
    uint32_t key = 0;
    while (key == 0) {
      key = static_cast<uint32_t>(secret_rng_());
    }
    return key;
  }

  // Accessed strictly on Reactor 0 — no mutex required.
  bool tcp_accept_running_ = false;
  bool unix_accept_running_ = false;
  bool client_shutdown_dispatched_ = false;
  std::mt19937 secret_rng_{std::random_device{}()};
};

PgServer::PgServer(Database* db, std::string host, uint16_t port,
                   uint32_t worker_threads, uint32_t max_connections,
                   uint32_t max_worker_threads, uint32_t io_threads,
                   std::string unix_socket_dir)
    : impl_(std::make_unique<Impl>(db, std::move(host), port, worker_threads,
                                   max_connections, max_worker_threads,
                                   io_threads, std::move(unix_socket_dir))) {}

PgServer::~PgServer() {
  Stop();
}

Status PgServer::Start() {
  std::lock_guard<std::mutex> lock(impl_->lifecycle_mu_);

  if (impl_->db_ == nullptr || impl_->db_->resource_scheduler() == nullptr ||
      impl_->db_->scheduler() == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PgServer::Start called with null Database/scheduler");
  }
  if (impl_->running_.load(std::memory_order_acquire)) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "PgServer is already running");
  }

  SuppressProcessSigpipeOnce();

  impl_->stop_requested_.store(false, std::memory_order_release);
  impl_->active_connections_.store(0, std::memory_order_release);
  impl_->next_reactor_idx_.store(0, std::memory_order_relaxed);
  impl_->bound_port_ = 0;
  impl_->tcp_accept_running_ = false;
  impl_->unix_accept_running_ = false;
  impl_->client_shutdown_dispatched_ = false;
  {
    std::lock_guard<std::mutex> path_lock(impl_->unix_socket_path_mu_);
    impl_->created_unix_socket_path_.clear();
  }

  impl_->reactors_.clear();
  impl_->reactors_.reserve(impl_->io_threads_);
  for (uint32_t i = 0; i < impl_->io_threads_; ++i) {
    auto shard = std::make_unique<Impl::ReactorShard>();
    shard->index = i;
    shard->io_ctx = std::make_unique<asio::io_context>(/*concurrency_hint=*/1);
    shard->work_guard.emplace(asio::make_work_guard(*shard->io_ctx));
    shard->inflight_tracker = std::make_shared<InflightWireTaskTracker>();
    shard->io_counters = std::make_shared<wire_async::WireIoCounters>();
    impl_->reactors_.push_back(std::move(shard));
  }

  if (Status st = impl_->OpenTcpAcceptor(); !st.ok()) {
    impl_->CleanupStartFailure();
    return st;
  }

  if (Status st = impl_->OpenUnixAcceptor(); !st.ok()) {
    impl_->CleanupStartFailure();
    return st;
  }

  // Borrow `Database`'s single unified `CooperativeScheduler` directly. When
  // explicit non-zero worker-thread overrides were supplied to `PgServer`,
  // live-reconfigure the shared scheduler limits before ensuring permanent
  // core threads are started.
  CooperativeScheduler* sched = impl_->db_->scheduler();
  if (impl_->requested_worker_threads_ > 0 ||
      impl_->requested_max_worker_threads_ > 0) {
    const ConcurrencyPolicy resolved = ConcurrencyPolicy::Resolve(
        impl_->db_->config(), /*hw_threads=*/0,
        impl_->requested_worker_threads_, impl_->requested_max_worker_threads_);
    impl_->db_->resource_scheduler()->ReconfigureLimits(resolved);
    impl_->worker_threads_ = resolved.compute_cores;
    impl_->max_worker_threads_ = resolved.max_threads;
  }
  sched->EnsureStarted();
  impl_->scheduler_ = sched;

  {
    std::lock_guard<std::mutex> stats_lock(impl_->stats_mu_);
    impl_->live_shard_counters_.clear();
    impl_->live_shard_counters_.reserve(impl_->reactors_.size());
    for (const auto& shard : impl_->reactors_) {
      impl_->live_shard_counters_.push_back(shard->io_counters);
    }
  }

  // Set `tcp_accept_running_ = true` (and `unix_accept_running_ = true` when
  // UDS is open) BEFORE spawning the accept coroutines so an immediate `Stop()`
  // cannot dispatch shard shutdown before an accept loop unwinds on Reactor 0.
  impl_->tcp_accept_running_ = true;
  impl_->unix_accept_running_ =
      impl_->unix_acceptor_.has_value() && impl_->unix_acceptor_->is_open();
  impl_->running_.store(true, std::memory_order_release);

  asio::co_spawn(*impl_->reactors_[0]->io_ctx, impl_->TcpAcceptLoop(),
                 asio::detached);
  if (impl_->unix_accept_running_) {
    asio::co_spawn(*impl_->reactors_[0]->io_ctx, impl_->UnixAcceptLoop(),
                   asio::detached);
  }

  try {
    for (const auto& shard_ptr : impl_->reactors_) {
      Impl::ReactorShard* shard = shard_ptr.get();
      shard->thread = std::thread([shard]() {
        SetCurrentThreadName(fmt::format("rsql-io-{}", shard->index));
        shard->io_ctx->run();
      });
    }
  } catch (const std::exception& ex) {
    impl_->stop_requested_.store(true, std::memory_order_release);
    if (!impl_->reactors_.empty() && impl_->reactors_[0] &&
        impl_->reactors_[0]->thread.joinable()) {
      asio::post(*impl_->reactors_[0]->io_ctx,
                 [this]() { impl_->InitiateAcceptShutdownOnReactor0(); });
    }
    for (auto& shard : impl_->reactors_) {
      if (shard && shard->thread.joinable()) {
        shard->thread.join();
      }
    }
    impl_->CleanupStartFailure();
    return Status::Errorf(SqlState::INTERNAL_ERROR,
                          "failed to start I/O reactor threads: {}", ex.what());
  }

  const CooperativeSchedulerStats stats = sched->GetStats();
  RSQL_LOG(OPS, INFO, "pg_server_listening", KV("host", impl_->host_),
           KV("port", impl_->bound_port_),
           KV("unix_socket", unix_socket_path()),
           KV("io_threads", impl_->io_threads_),
           KV("compute_cores", stats.compute_cores),
           KV("olap_max_cores", stats.olap_max_cores),
           KV("max_threads", stats.max_threads),
           KV("max_connections", impl_->max_connections_));
  return Status::Ok();
}

void PgServer::Stop() {
  std::lock_guard<std::mutex> lock(impl_->lifecycle_mu_);

  const bool was_running =
      impl_->running_.exchange(false, std::memory_order_acq_rel);
  bool any_thread_joinable = false;
  for (const auto& shard : impl_->reactors_) {
    if (shard && shard->thread.joinable()) {
      any_thread_joinable = true;
      break;
    }
  }
  if (!was_running && !any_thread_joinable) {
    return;
  }

  impl_->stop_requested_.store(true, std::memory_order_release);

  // Teardown Ordering Invariant (Multi-Reactor):
  //   1. `CancelAllForShutdown()` interrupts active sessions so workers
  //      blocked in `LockManager`, `SsiManager`, or `pg_sleep` unwind
  //      immediately.
  //   2. `InitiateAcceptShutdownOnReactor0()` closes open acceptors on Reactor
  //      0. Only once ALL accept loops have exited (`!tcp_accept_running_ &&
  //      !unix_accept_running_`) does Reactor 0 post
  //      `InitiateClientShutdownOnShard(i)` onto every shard `0..N-1`,
  //      preserving strict FIFO ordering after any in-flight
  //      `DispatchAcceptedSocket` handoff posts.
  //   3. Each shard closes its `active_sockets_` and releases its `work_guard`
  //      once `shutdown_posted_ && active_sockets_.empty()`.
  //   4. Joining all reactor threads `0..N-1` guarantees zero active connection
  //      coroutines remain to call `CooperativeScheduler::TrySubmit`.
  //   5. `WaitDrained()` on every shard's `inflight_tracker` guarantees every
  //      worker lambda on the borrowed `CooperativeScheduler` has returned
  //      from `asio::post(...)` and dropped its `io_exec` handle.
  //   6. Unlink any created Unix domain socket path and fold live shard
  //      `WireIoCounters` into `retired_io_stats_` before resetting `reactors_`.
  //   7. Never stop `Database`'s shared `CooperativeScheduler` so callers may
  //      keep using `Database` or restart `PgServer`.
  if (impl_->db_ != nullptr && impl_->db_->session_registry() != nullptr) {
    impl_->db_->session_registry()->CancelAllForShutdown();
  }

  if (!impl_->reactors_.empty() && impl_->reactors_[0] &&
      impl_->reactors_[0]->io_ctx) {
    asio::post(*impl_->reactors_[0]->io_ctx,
               [this]() { impl_->InitiateAcceptShutdownOnReactor0(); });
  }

  for (auto& shard : impl_->reactors_) {
    if (shard && shard->thread.joinable()) {
      shard->thread.join();
    }
  }

  for (auto& shard : impl_->reactors_) {
    if (shard && shard->inflight_tracker) {
      shard->inflight_tracker->WaitDrained();
      shard->inflight_tracker.reset();
    }
  }

  std::string sock_to_unlink;
  {
    std::lock_guard<std::mutex> path_lock(impl_->unix_socket_path_mu_);
    sock_to_unlink = std::move(impl_->created_unix_socket_path_);
    impl_->created_unix_socket_path_.clear();
  }
  if (!sock_to_unlink.empty()) {
    (void)::unlink(sock_to_unlink.c_str());
  }

  size_t total_interrupted = 0;
  {
    std::lock_guard<std::mutex> stats_lock(impl_->stats_mu_);
    for (const auto& shard : impl_->reactors_) {
      if (!shard) {
        continue;
      }
      total_interrupted += shard->interrupted_clients_;
      if (shard->io_counters) {
        AccumulateWireIoCounters(*shard->io_counters,
                                 &impl_->retired_io_stats_);
      }
    }
    impl_->live_shard_counters_.clear();
  }

  impl_->scheduler_ = nullptr;
  impl_->tcp_acceptor_.reset();
  impl_->unix_acceptor_.reset();
  impl_->tcp_accept_running_ = false;
  impl_->unix_accept_running_ = false;
  impl_->client_shutdown_dispatched_ = false;
  impl_->active_connections_.store(0, std::memory_order_release);
  impl_->reactors_.clear();

  RSQL_LOG(OPS, INFO, "pg_server_stopped",
           KV("interrupted_clients", total_interrupted));
}

void PgServer::ServeClientFdForTest(int fd, uint32_t backend_pid) {
  if (impl_->db_ == nullptr || impl_->db_->scheduler() == nullptr) {
    return;
  }

  SuppressProcessSigpipeOnce();
  (void)PgWire::DisableSigpipe(fd);

  // Duplicate `fd` so Asio's socket destructor closes only the duplicate and
  // leaves the caller-owned descriptor open upon return.
  const int dup_fd = ::dup(fd);
  if (dup_fd < 0) {
    return;
  }
  BestEffortSetCloexec(dup_fd);
  (void)PgWire::DisableSigpipe(dup_fd);

  CooperativeScheduler* sched = impl_->db_->scheduler();
  sched->EnsureStarted();

  asio::io_context test_io(/*concurrency_hint=*/1);
  auto tracker = std::make_shared<InflightWireTaskTracker>();
  const std::atomic<bool> test_stop{false};

  auto stream = std::make_shared<wire_async::AsyncStream>(test_io);
  asio::error_code ec;
  (void)stream->assign(asio::generic::stream_protocol(AF_UNIX, SOCK_STREAM),
                       dup_fd, ec);
  if (ec) {
    ::close(dup_fd);
    return;
  }

  const uint32_t secret_key = (backend_pid ^ 0x524f434bU) != 0
                                  ? (backend_pid ^ 0x524f434bU)
                                  : 0x12345678u;

  auto work_guard = asio::make_work_guard(test_io);
  asio::co_spawn(
      test_io,
      [this, stream, backend_pid, secret_key, sched, &test_stop, tracker,
       &work_guard]() -> asio::awaitable<void> {
        ScopeExit on_exit([stream, &work_guard]() noexcept {
          if (stream && stream->is_open()) {
            // Shut down before closing `dup_fd` so the caller's socketpair peer
            // observes EOF immediately even while `SocketPairGuard` retains
            // the original `fd`.
            (void)ShutdownAndCloseSocket(*stream);
          }
          work_guard.reset();
        });

        co_await PgConnection::Serve(
            stream, backend_pid, secret_key, "socketpair", impl_->db_, *sched,
            test_stop, tracker, impl_->test_io_counters_);
      },
      asio::detached);

  test_io.run();
  tracker->WaitDrained();
}

uint16_t PgServer::bound_port() const noexcept {
  return impl_->bound_port_;
}

uint32_t PgServer::worker_threads() const noexcept {
  return impl_->worker_threads_;
}

uint32_t PgServer::max_worker_threads() const noexcept {
  return impl_->max_worker_threads_;
}

uint32_t PgServer::max_connections() const noexcept {
  return impl_->max_connections_;
}

uint32_t PgServer::io_threads() const noexcept {
  return impl_->io_threads_;
}

std::string PgServer::unix_socket_path() const {
  std::lock_guard<std::mutex> path_lock(impl_->unix_socket_path_mu_);
  return impl_->created_unix_socket_path_;
}

bool PgServer::is_running() const noexcept {
  return impl_->running_.load(std::memory_order_acquire);
}

CooperativeSchedulerStats PgServer::GetSchedulerStats() const noexcept {
  if (impl_->db_ == nullptr || impl_->db_->scheduler() == nullptr) {
    return CooperativeSchedulerStats{};
  }
  return impl_->db_->scheduler()->GetStats();
}

WireIoStats PgServer::GetWireIoStats() const noexcept {
  WireIoStats total;
  {
    std::lock_guard<std::mutex> stats_lock(impl_->stats_mu_);
    total = impl_->retired_io_stats_;
    for (const auto& counters : impl_->live_shard_counters_) {
      if (counters) {
        AccumulateWireIoCounters(*counters, &total);
      }
    }
  }
  if (impl_->test_io_counters_) {
    AccumulateWireIoCounters(*impl_->test_io_counters_, &total);
  }
  return total;
}

}  // namespace rocksql
