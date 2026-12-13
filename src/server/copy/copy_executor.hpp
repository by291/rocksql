#pragma once

// =============================================================================
// server/copy/copy_executor.hpp — Transactional COPY IN / COPY OUT Orchestrator
// =============================================================================
//
// Coordinates transactional `COPY ... FROM` (`CopyInSession`) and `COPY ... TO`
// (`CopyOutSession`) over both sandboxed server-side files and PostgreSQL v3
// wire `STDIN` / `STDOUT` streams:
//   - `CopyInSession`: validates options/sandbox, opens `TxnStatementScope` +
//     post-bind sequence MDL, compiles `DEFAULT`/`IDENTITY`, `CHECK`, and
//     `COPY ... WHERE`, instantiates `PhysicalInsert`, and feeds `1,024`-row
//     `DataChunk` batches with full MVCC / SSI / index / columnar / vector /
//     BM25 parity.
//   - `CopyOutSession`: validates options/sandbox/query, opens
//     `OpenStreamingQuery` (handling `PointPlan` fast paths + `ResultBatchSink`
//     streaming), encodes `TEXT`/`CSV`/`JSONL`/`XLSX` chunks with bounded RAM,
//     and performs atomic temp-file write + rename for file exports.
//
// Compile-Firewall Invariant:
//   Uses strict PIMPL so this header never pulls `txn/txn.hpp` or
//   `server/session_internal.hpp` into `session.hpp` or wire TUs.
// =============================================================================

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

#include "common/base/status.hpp"

namespace rocksql {

struct QueryResult;
class Session;

namespace ast {
struct CopyStmt;
}  // namespace ast

namespace copy {

// Wire sub-protocol mode advertised by `Session` to `PgConnection` when a
// `COPY ... FROM STDIN` or `COPY ... TO STDOUT` statement starts.
enum class CopyProtocolMode : uint8_t {
  NONE,
  COPY_IN,
  COPY_OUT,
};

// Metadata returned to `PgConnection` to emit `CopyInResponse` ('G') or
// `CopyOutResponse` ('H') with exact wire format and column count.
struct CopyStartInfo {
  CopyProtocolMode mode = CopyProtocolMode::NONE;
  uint8_t wire_format = 0;  // 0 = text/csv/jsonl, 1 = binary (xlsx)
  uint16_t num_columns = 0;
};

// Active transactional `COPY ... FROM` session (owns `TxnStatementScope`,
// `PhysicalInsert`, compiled `DEFAULT`/`CHECK`/`WHERE`, and `CopyRowReader`).
class CopyInSession {
 public:
  ~CopyInSession() noexcept;

  CopyInSession(const CopyInSession&) = delete;
  CopyInSession& operator=(const CopyInSession&) = delete;

  // Opens a `COPY FROM` session. When `allow_wire_stdin == false`, `FROM STDIN`
  // is rejected with `0A000 FEATURE_NOT_SUPPORTED`.
  [[nodiscard]] static Result<std::unique_ptr<CopyInSession>> Open(
      Session* session, const ast::CopyStmt& stmt, bool allow_wire_stdin);

  [[nodiscard]] CopyStartInfo StartInfo() const noexcept;

  // Executes a server-side file `COPY ... FROM '<file>'` to completion.
  [[nodiscard]] Result<QueryResult> ExecuteFromFile();

  // Feeds one incoming PostgreSQL v3 `CopyData` ('d') chunk.
  [[nodiscard]] Status FeedChunk(std::string_view bytes);

  // Finalizes stream, flushes buffered rows into `PhysicalInsert`, commits
  // statement/transaction, and returns `QueryResult{"COPY N"}`.
  [[nodiscard]] Result<QueryResult> Finish();

  // Aborts the active `COPY FROM` statement/transaction and unlinks any staged
  // temporary `.xlsx` files. Safe and idempotent.
  void Abort(bool fail_in_txn, std::string_view reason = "copy_abort") noexcept;

 private:
  struct Impl;
  explicit CopyInSession(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

// Active transactional `COPY ... TO` session (owns `StreamingQueryState` and
// `CopyRowWriter`).
class CopyOutSession {
 public:
  ~CopyOutSession() noexcept;

  CopyOutSession(const CopyOutSession&) = delete;
  CopyOutSession& operator=(const CopyOutSession&) = delete;

  // Opens a `COPY TO` session. When `allow_wire_stdout == false`, `TO STDOUT`
  // is rejected with `0A000 FEATURE_NOT_SUPPORTED`.
  [[nodiscard]] static Result<std::unique_ptr<CopyOutSession>> Open(
      Session* session, const ast::CopyStmt& stmt, bool allow_wire_stdout);

  [[nodiscard]] CopyStartInfo StartInfo() const noexcept;

  // Executes a server-side file `COPY ... TO '<file>'` atomically (temp file +
  // rename) and returns `QueryResult{"COPY N"}`.
  [[nodiscard]] Result<QueryResult> ExecuteToFile();

  // Pulls the next bounded outbound payload chunk (`<= 64 KiB` target) for
  // PostgreSQL v3 `CopyData` ('d') streaming. Returns `true` when the export
  // has completed (setting `*out_command_tag` to `"COPY N"`).
  [[nodiscard]] Result<bool> PullNextChunk(std::string* out_bytes,
                                           std::string* out_command_tag);

  // Aborts the active `COPY TO` scan/transaction and unlinks any temporary
  // files. Safe and idempotent.
  void Abort(bool fail_in_txn) noexcept;

 private:
  struct Impl;
  explicit CopyOutSession(std::unique_ptr<Impl> impl) noexcept;
  std::unique_ptr<Impl> impl_;
};

}  // namespace copy
}  // namespace rocksql
