#pragma once

// =============================================================================
// tests/unit/wire_test_utils.hpp — Synchronous Test Driver for `wire_async`
// =============================================================================
//
// Runs `wire_async::*` coroutines over an existing POSIX `socketpair()` file
// descriptor by duplicating the descriptor into a temporary Asio
// `wire_async::AsyncStream` bound to a local `asio::io_context`. Duplicating
// the fd leaves ownership cleanly with the caller's `SocketPairGuard` while
// exercising the exact production `wire_async` coroutine codec.
// =============================================================================

#include <sys/socket.h>
#include <unistd.h>

#include <optional>
#include <type_traits>
#include <utility>

#include <asio/co_spawn.hpp>
#include <asio/detached.hpp>
#include <asio/generic/stream_protocol.hpp>
#include <asio/io_context.hpp>

#include "server/wire/pg_wire_async.hpp"

namespace rocksql::wire_test {

// Executes an `asio::awaitable<T>` factory `coro_fn(wire_async::AsyncStream&)`
// synchronously on a single-threaded local `asio::io_context` over `fd`.
template <typename Fn>
auto RunOnFd(int fd, Fn&& coro_fn) {
  asio::io_context io;
  wire_async::AsyncStream stream(io);

  const int dup_fd = ::dup(fd);
  stream.assign(asio::generic::stream_protocol(AF_UNIX, SOCK_STREAM), dup_fd);

  using AwaitableT = std::invoke_result_t<Fn, wire_async::AsyncStream&>;
  using ResultT = typename AwaitableT::value_type;
  std::optional<ResultT> out;

  asio::co_spawn(
      io,
      [&]() -> asio::awaitable<void> {
        out = co_await coro_fn(stream);
      },
      asio::detached);

  io.run();
  return std::move(*out);
}

// Convenience wrapper matching the old startup-only test helper while driving
// `wire_async::ReadStartupOrCancel`.
[[nodiscard]] inline Result<StartupPacket> ReadStartup(int fd) {
  auto outcome_res = RunOnFd(fd, [](wire_async::AsyncStream& s) {
    return wire_async::ReadStartupOrCancel(s);
  });
  if (!outcome_res.ok()) {
    return outcome_res.status();
  }

  if (std::holds_alternative<CancelRequestPacket>(outcome_res.value())) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "query cancellation is not supported");
  }

  return std::get<StartupPacket>(std::move(outcome_res).value());
}

}  // namespace rocksql::wire_test
