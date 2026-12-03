#pragma once

// =============================================================================
// server/wire/pg_wire_async.hpp — Async Asio C++20 Coroutine PostgreSQL v3 Codec
// =============================================================================
//
// Private header shared strictly inside `src/server/` (`pg_wire.cpp`,
// `pg_connection.cpp`, `pg_server.cpp`). Isolates `<asio.hpp>` from public
// headers (`pg_wire.hpp`, `pg_server.hpp`) while reusing 100% of `pg_wire.cpp`'s
// protocol framing and payload decoders over `asio::awaitable`.
//
// All async operations use `asio::as_tuple(asio::use_awaitable)` so socket EOF,
// peer resets, and graceful-shutdown cancellations return structured `Status`
// or `EofMsg` without throwing exceptions on normal disconnect paths.
// =============================================================================

#include <asio/awaitable.hpp>
#include <asio/generic/stream_protocol.hpp>

#include <cstdint>
#include <vector>

#include "common/status.hpp"
#include "server/wire/pg_wire.hpp"

namespace rocksql::wire_async {

// Unified async stream socket supporting both IPv4/IPv6 TCP sockets accepted
// by `PgServer` and `AF_UNIX` `socketpair()` descriptors used in unit tests.
using AsyncStream = asio::generic::stream_protocol::socket;

// Async equivalents of `PgWire`'s PostgreSQL v3 startup, read, and write
// primitives, implemented in `src/server/pg_wire.cpp`.
[[nodiscard]] asio::awaitable<Result<StartupOutcome>> ReadStartupOrCancel(
    AsyncStream& stream);

[[nodiscard]] asio::awaitable<Result<StartupPacket>> ReadStartup(
    AsyncStream& stream);

[[nodiscard]] asio::awaitable<Status> SendStartupOk(
    AsyncStream& stream, uint32_t backend_pid, uint32_t secret_key = 0,
    std::string_view timezone = "UTC");

[[nodiscard]] asio::awaitable<Status> SendParameterStatus(
    AsyncStream& stream, std::string_view key, std::string_view val);

[[nodiscard]] asio::awaitable<Result<FrontendMessage>> ReadMessage(
    AsyncStream& stream);

[[nodiscard]] asio::awaitable<Status> SendQueryResult(
    AsyncStream& stream, const QueryResult& res,
    const TimeZoneSpec* tz = nullptr);

[[nodiscard]] asio::awaitable<Status> SendPortalExecuteResult(
    AsyncStream& stream, const PortalExecuteResult& res,
    const TimeZoneSpec* tz = nullptr);

// Writes pre-encoded PostgreSQL v3 backend frames (`DataRow`s plus optional
// `CommandComplete` / `PortalSuspended`) directly to `stream`, providing
// non-blocking TCP kernel send-buffer backpressure between streaming batches.
[[nodiscard]] asio::awaitable<Status> SendRawBytes(AsyncStream& stream,
                                                   std::string_view bytes);

[[nodiscard]] asio::awaitable<Status> SendParseComplete(AsyncStream& stream);
[[nodiscard]] asio::awaitable<Status> SendBindComplete(AsyncStream& stream);
[[nodiscard]] asio::awaitable<Status> SendCloseComplete(AsyncStream& stream);

[[nodiscard]] asio::awaitable<Status> SendParameterDescription(
    AsyncStream& stream, const std::vector<LogicalType>& param_types);

[[nodiscard]] asio::awaitable<Status> SendRowDescription(
    AsyncStream& stream, const std::vector<ColumnSchema>& columns);

[[nodiscard]] asio::awaitable<Status> SendNoData(AsyncStream& stream);
[[nodiscard]] asio::awaitable<Status> SendEmptyQueryResponse(
    AsyncStream& stream);
[[nodiscard]] asio::awaitable<Status> SendErrorResponse(AsyncStream& stream,
                                                        const Status& err);
[[nodiscard]] asio::awaitable<Status> SendFatalErrorResponse(
    AsyncStream& stream, const Status& err);
[[nodiscard]] asio::awaitable<Status> SendReadyForQuery(AsyncStream& stream,
                                                        char txn_status = 'I');

}  // namespace rocksql::wire_async
