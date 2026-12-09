// =============================================================================
// server/wire/pg_server.cpp — Asio Coroutine PostgreSQL v3 TCP Server Implementation
// =============================================================================
//
// Implements `PgServer` using standalone Asio + C++20 coroutines:
//   - Single `asio::io_context` reactor thread running `AcceptLoop()` and all
//     per-connection `PgConnection::Serve` coroutines.
//   - Borrows `Database`'s single unified `CooperativeScheduler` directly
//     (zero duplicate thread pools) to execute offloaded `Session` work under
//     MLFQ core budgets and cooperative yield discipline.
//   - Zero-lock active socket tracking strictly on the `io_context` thread with
//     `asio::executor_work_guard` plus `InflightWireTaskTracker` guaranteeing
//     `io_ctx_` is never destroyed while any borrowed worker thread still holds
//     an `io_exec` handle.
// =============================================================================

#include "server/wire/pg_server.hpp"

#include <asio/as_tuple.hpp>
#include <asio/awaitable.hpp>
#include <asio/co_spawn.hpp>
#include <asio/detached.hpp>
#include <asio/executor_work_guard.hpp>
#include <asio/generic/stream_protocol.hpp>
#include <asio/io_context.hpp>
#include <asio/ip/tcp.hpp>
#include <asio/post.hpp>
#include <asio/use_awaitable.hpp>
#include <fcntl.h>
#include <fmt/format.h>
#include <spdlog/spdlog.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <csignal>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>

#include "common/cooperative_scheduler.hpp"
#include "common/scope_exit.hpp"
#include "common/session_activity.hpp"
#include "server/concurrency_policy.hpp"
#include "server/database.hpp"
#include "server/resource_scheduler.hpp"
#include "server/wire/pg_connection.hpp"
#include "server/wire/pg_wire.hpp"
#include "server/wire/pg_wire_async.hpp"

namespace rocksql {
namespace {

constexpr auto kAsTuple = asio::as_tuple(asio::use_awaitable);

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

}  // namespace

struct PgServer::Impl {
  using WorkGuard =
      asio::executor_work_guard<asio::io_context::executor_type>;

  Impl(Database* db, std::string host, uint16_t port, uint32_t worker_threads,
       uint32_t max_connections, uint32_t max_worker_threads)
      : db_(db),
        host_(std::move(host)),
        port_(port),
        requested_worker_threads_(worker_threads),
        requested_max_worker_threads_(max_worker_threads),
        max_connections_(max_connections) {
    const DbConfig base_cfg = (db != nullptr) ? db->config() : DbConfig{};
    const ConcurrencyPolicy resolved = ConcurrencyPolicy::Resolve(
        base_cfg, /*hw_threads=*/0, worker_threads, max_worker_threads);
    worker_threads_ = resolved.compute_cores;
    max_worker_threads_ = resolved.max_threads;
  }

  // Resolves `(host_, port_)` preferring IPv4 candidates (so `"localhost"`
  // binds `127.0.0.1` cleanly for IPv4 `psql -h 127.0.0.1` clients) and opens
  // `acceptor_`.
  Status OpenAcceptor() {
    asio::ip::tcp::resolver resolver(*io_ctx_);
    asio::error_code ec;
    const std::string bind_host = host_.empty() ? "127.0.0.1" : host_;
    const std::string service = std::to_string(port_);

    auto endpoints = resolver.resolve(
        bind_host, service, asio::ip::tcp::resolver::passive, ec);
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

        asio::ip::tcp::acceptor candidate(*io_ctx_);
        asio::error_code step_ec;
        candidate.open(ep.protocol(), step_ec);
        if (step_ec) {
          last_ec = step_ec;
          continue;
        }

        BestEffortSetCloexec(candidate.native_handle());
        candidate.set_option(asio::socket_base::reuse_address(true), step_ec);
        candidate.bind(ep, step_ec);
        if (step_ec) {
          last_ec = step_ec;
          continue;
        }

        candidate.listen(asio::socket_base::max_listen_connections, step_ec);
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
        acceptor_ = std::move(candidate);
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

  // Runs exclusively on `io_thread_`. Releases `work_guard_` once shutdown has
  // been requested, `AcceptLoop` has exited, and all client coroutines have
  // finished unwinding.
  void MaybeReleaseWorkGuard() noexcept {
    if (stop_requested_.load(std::memory_order_acquire) && !accept_running_ &&
        active_sockets_.empty()) {
      work_guard_.reset();
    }
  }

  // Runs exclusively on `io_thread_`.
  asio::awaitable<void> AcceptLoop() {
    ScopeExit on_exit([this]() noexcept {
      accept_running_ = false;
      MaybeReleaseWorkGuard();
    });

    while (!stop_requested_.load(std::memory_order_acquire) &&
           acceptor_.has_value() && acceptor_->is_open()) {
      asio::ip::tcp::socket tcp_sock(*io_ctx_);
      auto [ec] = co_await acceptor_->async_accept(tcp_sock, kAsTuple);

      // Re-check `stop_requested_` immediately upon resumption: if shutdown
      // already ran while an `async_accept` completion was queued with `!ec`,
      // drop the newly accepted socket instead of spawning a new connection
      // that would never be interrupted.
      if (stop_requested_.load(std::memory_order_acquire)) {
        if (!ec && tcp_sock.is_open()) {
          asio::error_code close_ec;
          tcp_sock.shutdown(asio::socket_base::shutdown_both, close_ec);
          tcp_sock.close(close_ec);
        }
        break;
      }

      if (ec) {
        if (ec == asio::error::operation_aborted ||
            ec == asio::error::bad_descriptor) {
          break;
        }
        spdlog::warn("accept_error msg=\"{}\"", ec.message());
        continue;
      }

      BestEffortSetCloexec(tcp_sock.native_handle());
      (void)PgWire::DisableSigpipe(tcp_sock.native_handle());

      asio::error_code opt_ec;
      tcp_sock.set_option(asio::ip::tcp::no_delay(true), opt_ec);

      asio::error_code ep_ec;
      const auto remote_ep = tcp_sock.remote_endpoint(ep_ec);
      const std::string peer_addr =
          ep_ec ? std::string("unknown") : FormatTcpEndpoint(remote_ep);

      if (max_connections_ > 0 && active_sockets_.size() >= max_connections_) {
        spdlog::warn("connection_rejected_max_limit peer={} active={} max={}",
                     peer_addr, active_sockets_.size(), max_connections_);
        asio::error_code close_ec;
        tcp_sock.shutdown(asio::socket_base::shutdown_both, close_ec);
        tcp_sock.close(close_ec);
        continue;
      }

      const uint32_t backend_pid =
          next_backend_pid_.fetch_add(1, std::memory_order_relaxed);
      const uint32_t secret_key = NextSecretKey();
      auto stream =
          std::make_shared<wire_async::AsyncStream>(std::move(tcp_sock));
      active_sockets_.emplace(backend_pid, stream);

      try {
        asio::co_spawn(
            *io_ctx_,
            [this, stream, backend_pid, secret_key,
             peer_addr = std::move(peer_addr)]() mutable
                -> asio::awaitable<void> {
              ScopeExit on_conn_exit([this, stream, backend_pid]() noexcept {
                asio::error_code close_ec;
                if (stream->is_open()) {
                  stream->close(close_ec);
                }
                active_sockets_.erase(backend_pid);
                MaybeReleaseWorkGuard();
              });

              co_await PgConnection::Serve(
                  stream, backend_pid, secret_key, std::move(peer_addr), db_,
                  *scheduler_, stop_requested_, inflight_tracker_,
                  io_counters_);
            },
            asio::detached);
      } catch (const std::exception& ex) {
        spdlog::error("connection_spawn_failed conn_id={} msg=\"{}\"",
                      backend_pid, ex.what());
        asio::error_code close_ec;
        if (stream->is_open()) {
          stream->close(close_ec);
        }
        active_sockets_.erase(backend_pid);
      }
    }
  }

  // Runs exclusively on `io_thread_`.
  void InitiateShutdownOnIoThread() {
    if (acceptor_.has_value() && acceptor_->is_open()) {
      asio::error_code ec;
      acceptor_->close(ec);
    }

    interrupted_clients_ = 0;
    for (auto& [pid, stream] : active_sockets_) {
      (void)pid;
      if (stream && stream->is_open()) {
        asio::error_code ec;
        stream->shutdown(asio::socket_base::shutdown_both, ec);
        stream->close(ec);
        ++interrupted_clients_;
      }
    }

    MaybeReleaseWorkGuard();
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

  std::atomic<bool> running_{false};
  std::atomic<bool> stop_requested_{false};
  std::atomic<uint32_t> next_backend_pid_{1000};

  // Serializes `Start()` and `Stop()` so concurrent `Stop()` calls are safely
  // idempotent and never race joining `io_thread_` or tearing down `io_ctx_`.
  std::mutex lifecycle_mu_;

  // Non-owning pointer borrowed from `db_->resource_scheduler()->scheduler()`.
  // Never stopped by `PgServer::Stop()`; owned exclusively by
  // `ResourceScheduler`.
  CooperativeScheduler* scheduler_ = nullptr;

  // Lifecycle-scoped Asio runtime recreated cleanly per `Start()`/`Stop()`
  // cycle, paired with `inflight_tracker_` so `io_ctx_` is never destroyed
  // while any borrowed worker lambda is still returning from `asio::post(...)`.
  std::unique_ptr<asio::io_context> io_ctx_;
  std::optional<WorkGuard> work_guard_;
  std::optional<asio::ip::tcp::acceptor> acceptor_;
  std::shared_ptr<InflightWireTaskTracker> inflight_tracker_;
  std::shared_ptr<wire_async::WireIoCounters> io_counters_ =
      std::make_shared<wire_async::WireIoCounters>();
  std::thread io_thread_;

  // Runs exclusively on `io_thread_`. Generates a non-zero 32-bit secret key
  // for `BackendKeyData` ('K') so wire `CancelRequest` probes cannot succeed
  // with trivial PID guesswork.
  uint32_t NextSecretKey() noexcept {
    uint32_t key = 0;
    while (key == 0) {
      key = static_cast<uint32_t>(secret_rng_());
    }
    return key;
  }

  // Accessed strictly on `io_thread_` — no mutex required.
  bool accept_running_ = false;
  std::mt19937 secret_rng_{std::random_device{}()};
  std::unordered_map<uint32_t, std::shared_ptr<wire_async::AsyncStream>>
      active_sockets_;
  size_t interrupted_clients_ = 0;
};

PgServer::PgServer(Database* db, std::string host, uint16_t port,
                   uint32_t worker_threads, uint32_t max_connections,
                   uint32_t max_worker_threads)
    : impl_(std::make_unique<Impl>(db, std::move(host), port, worker_threads,
                                   max_connections, max_worker_threads)) {}

PgServer::~PgServer() { Stop(); }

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
  impl_->interrupted_clients_ = 0;
  impl_->io_ctx_ = std::make_unique<asio::io_context>(/*concurrency_hint=*/1);
  impl_->work_guard_.emplace(asio::make_work_guard(*impl_->io_ctx_));
  impl_->inflight_tracker_ = std::make_shared<InflightWireTaskTracker>();

  if (Status st = impl_->OpenAcceptor(); !st.ok()) {
    impl_->work_guard_.reset();
    impl_->acceptor_.reset();
    impl_->inflight_tracker_.reset();
    impl_->io_ctx_.reset();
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
        impl_->db_->config(), /*hw_threads=*/0, impl_->requested_worker_threads_,
        impl_->requested_max_worker_threads_);
    impl_->db_->resource_scheduler()->ReconfigureLimits(resolved);
    impl_->worker_threads_ = resolved.compute_cores;
    impl_->max_worker_threads_ = resolved.max_threads;
  }
  sched->EnsureStarted();
  impl_->scheduler_ = sched;

  // Set `accept_running_ = true` BEFORE spawning `AcceptLoop` so an immediate
  // `Stop()` cannot release `work_guard_` before `AcceptLoop` runs its first
  // line.
  impl_->accept_running_ = true;
  impl_->running_.store(true, std::memory_order_release);

  asio::co_spawn(*impl_->io_ctx_, impl_->AcceptLoop(), asio::detached);

  impl_->io_thread_ = std::thread([this]() { impl_->io_ctx_->run(); });

  const CooperativeSchedulerStats stats = sched->GetStats();
  spdlog::info(
      "pg_server_listening host={} port={} compute_cores={} olap_max_cores={} "
      "max_threads={} max_connections={}",
      impl_->host_, impl_->bound_port_, stats.compute_cores,
      stats.olap_max_cores, stats.max_threads, impl_->max_connections_);
  return Status::Ok();
}

void PgServer::Stop() {
  std::lock_guard<std::mutex> lock(impl_->lifecycle_mu_);

  const bool was_running =
      impl_->running_.exchange(false, std::memory_order_acq_rel);
  if (!was_running && !impl_->io_thread_.joinable()) {
    return;
  }

  impl_->stop_requested_.store(true, std::memory_order_release);

  // Teardown Ordering Invariant:
  //   1. `CancelAllForShutdown()` interrupts active sessions so workers
  //      blocked in `LockManager`, `SsiManager`, or `pg_sleep` unwind
  //      immediately.
  //   2. `InitiateShutdownOnIoThread()` closes the acceptor and active client
  //      sockets on `io_ctx_`.
  //   3. `io_thread_.join()` waits until `AcceptLoop` and every
  //      `PgConnection::Serve` coroutine has completely exited — guaranteeing
  //      zero active coroutines remain to call `CooperativeScheduler::TrySubmit`.
  //   4. `inflight_tracker_->WaitDrained()` waits until every in-flight wire
  //      task lambda on the borrowed `CooperativeScheduler` has completely
  //      returned from `asio::post(...)` and dropped its `io_exec` handle.
  //   5. Tear down `io_ctx_` WITHOUT calling `scheduler_->Stop()`, because
  //      `ResourceScheduler` owns `scheduler_` and callers may keep using
  //      `Database` or restart `PgServer`.
  if (impl_->db_ != nullptr && impl_->db_->session_registry() != nullptr) {
    impl_->db_->session_registry()->CancelAllForShutdown();
  }

  if (impl_->io_ctx_) {
    asio::post(*impl_->io_ctx_,
               [this]() { impl_->InitiateShutdownOnIoThread(); });
  }

  if (impl_->io_thread_.joinable()) {
    impl_->io_thread_.join();
  }

  if (impl_->inflight_tracker_) {
    impl_->inflight_tracker_->WaitDrained();
    impl_->inflight_tracker_.reset();
  }

  impl_->scheduler_ = nullptr;
  impl_->acceptor_.reset();
  impl_->work_guard_.reset();
  impl_->active_sockets_.clear();
  impl_->accept_running_ = false;
  impl_->io_ctx_.reset();

  spdlog::info("pg_server_stopped interrupted_clients={}",
               impl_->interrupted_clients_);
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
  stream->assign(asio::generic::stream_protocol(AF_UNIX, SOCK_STREAM), dup_fd,
                 ec);
  if (ec) {
    ::close(dup_fd);
    return;
  }

  const uint32_t secret_key =
      (backend_pid ^ 0x524f434bU) != 0 ? (backend_pid ^ 0x524f434bU)
                                       : 0x12345678u;

  auto work_guard = asio::make_work_guard(test_io);
  asio::co_spawn(
      test_io,
      [this, stream, backend_pid, secret_key, sched, &test_stop, tracker,
       &work_guard]() -> asio::awaitable<void> {
        ScopeExit on_exit([stream, &work_guard]() noexcept {
          asio::error_code close_ec;
          if (stream->is_open()) {
            // Shut down before closing `dup_fd` so the caller's socketpair peer
            // observes EOF immediately even while `SocketPairGuard` retains
            // the original `fd`.
            stream->shutdown(asio::socket_base::shutdown_both, close_ec);
            stream->close(close_ec);
          }
          work_guard.reset();
        });

        co_await PgConnection::Serve(stream, backend_pid, secret_key,
                                     "socketpair", impl_->db_, *sched,
                                     test_stop, tracker, impl_->io_counters_);
      },
      asio::detached);

  test_io.run();
  tracker->WaitDrained();
}

uint16_t PgServer::bound_port() const noexcept { return impl_->bound_port_; }

uint32_t PgServer::worker_threads() const noexcept {
  return impl_->worker_threads_;
}

uint32_t PgServer::max_worker_threads() const noexcept {
  return impl_->max_worker_threads_;
}

uint32_t PgServer::max_connections() const noexcept {
  return impl_->max_connections_;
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
  if (!impl_->io_counters_) {
    return WireIoStats{};
  }
  return WireIoStats{
      .read_syscalls =
          impl_->io_counters_->read_syscalls.load(std::memory_order_relaxed),
      .write_syscalls =
          impl_->io_counters_->write_syscalls.load(std::memory_order_relaxed),
      .scheduler_hops =
          impl_->io_counters_->scheduler_hops.load(std::memory_order_relaxed),
      .fused_pipeline_hops = impl_->io_counters_->fused_pipeline_hops.load(
          std::memory_order_relaxed),
  };
}

}  // namespace rocksql
