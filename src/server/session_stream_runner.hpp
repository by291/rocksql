#pragma once

// =============================================================================
// server/session_stream_runner.hpp — Streaming Query & Simple Query Runner
// =============================================================================
//
// Owns a `Session`'s multi-statement Simple Query streaming cursor
// (`simple_stream_`) and implements the shared incremental pull-based execution
// engine used by both Simple Query batch streaming (`PgConnection`) and
// suspended Extended Query `Portal`s (`ExtendedQueryRegistry`):
//   - Shared streaming core: `OpenStreamingQuery`, `PullStreamingBatch`,
//     `FinishStreamingState`, `AbortStreamingState`,
//     `DrainStreamingStateToChunks`.
//   - Simple Query streaming API: `ExecuteSimpleQueryFirstStep`,
//     `BeginSimpleQueryStream`, `StartNextSimpleStatement`,
//     `FetchNextSimpleBatch`, `AbortSimpleQueryStream`,
//     `ActiveStreamWorkloadTier`, `FinalizeSimpleStreamCopyLifecycle`.
//
// Header Firewall Invariant:
//   This header NEVER includes `txn/txn.hpp`, `server/session_internal.hpp`,
//   `server/session.hpp`, or `server/wire/*`. `SimpleQueryStream` is forward-
//   declared and destroyed out-of-line in `session_stream_runner.cpp`.
//
// Reverse-Order Teardown Invariant:
//   Inside `Session`, `stream_runner_` is declared STRICTLY AFTER
//   `extended_reg_` and `txn_ctrl_`, and STRICTLY BEFORE `copy_coord_`, so
//   wire COPY tears down before `simple_stream_`, and `simple_stream_` tears
//   down before `extended_reg_` and `txn_ctrl_` (`active_txn_`).
// =============================================================================

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "runtime/workload_budget.hpp"

namespace rocksql {

struct DrainedStreamPayload;
struct PlanCacheState;
struct PointDirectSink;
struct QueryResult;
class ResultBatchSink;
class Session;
struct SimpleFirstStepResult;
struct SimpleQueryStream;
struct SimpleStatementStart;
struct StreamBatchStatus;
struct StreamingQueryState;

namespace ast {
struct Statement;
}  // namespace ast

// Per-session incremental streaming query engine and Simple Query stream
// coordinator.
class QueryStreamRunner {
 public:
  enum class StreamPullOutcome {
    YIELD_BATCH,
    PORTAL_SUSPENDED,
    STREAM_EOF,
  };

  explicit QueryStreamRunner(Session* session) noexcept;
  ~QueryStreamRunner();

  QueryStreamRunner(const QueryStreamRunner&) = delete;
  QueryStreamRunner& operator=(const QueryStreamRunner&) = delete;
  QueryStreamRunner(QueryStreamRunner&&) = delete;
  QueryStreamRunner& operator=(QueryStreamRunner&&) = delete;

  // ---------------------------------------------------------------------------
  // Shared Streaming Execution Core (Simple Query + Extended Query Portals)
  // ---------------------------------------------------------------------------

  [[nodiscard]] Result<std::unique_ptr<StreamingQueryState>> OpenStreamingQuery(
      const ast::Statement& stmt, std::string_view sql,
      const std::vector<LogicalType>* param_type_hints,
      const std::vector<Value>* bound_params, PlanCacheState* plan_cache,
      bool* out_streamable, QueryResult* out_non_streaming,
      PointDirectSink* point_direct = nullptr);

  // Shared streaming chunk-slice puller unifying Simple Query and Portal
  // streaming loops with exact `max_rows` 1-chunk lookahead boundary check.
  [[nodiscard]] Result<StreamPullOutcome> PullStreamingBatch(
      StreamingQueryState* state, uint32_t max_rows, bool is_portal,
      uint64_t* rows_fetched_this_execute, ResultBatchSink& sink);

  [[nodiscard]] Result<std::string> FinishStreamingState(
      StreamingQueryState* state);

  void AbortStreamingState(StreamingQueryState* state,
                           bool fail_in_txn) noexcept;

  // Drains any unread residual rows + remaining pipeline chunks from `stream`
  // into non-spillable `OperatorMemoryPool`-tracked owned `DataChunk`s and
  // finalizes `stream` atomically.
  [[nodiscard]] Result<DrainedStreamPayload> DrainStreamingStateToChunks(
      std::unique_ptr<StreamingQueryState> stream);

  // ---------------------------------------------------------------------------
  // Protocol-Agnostic Streaming Simple Query API
  // ---------------------------------------------------------------------------

  [[nodiscard]] Result<SimpleFirstStepResult> ExecuteSimpleQueryFirstStep(
      std::string_view sql, ResultBatchSink& first_batch_sink);

  [[nodiscard]] Status BeginSimpleQueryStream(std::string_view sql);

  [[nodiscard]] Result<SimpleStatementStart> StartNextSimpleStatement();

  [[nodiscard]] Result<StreamBatchStatus> FetchNextSimpleBatch(
      ResultBatchSink& sink);

  void AbortSimpleQueryStream() noexcept;

  // Returns the live runtime MLFQ `WorkloadTier` of the active Simple Query
  // stream or highest-tier suspended portal stream.
  [[nodiscard]] WorkloadTier ActiveStreamWorkloadTier() const noexcept;

  // Disarms statement activity and releases `simple_stream_` once a wire COPY
  // originating from `SimpleQueryStream` finishes or aborts.
  void FinalizeSimpleStreamCopyLifecycle(bool reset_simple_stream) noexcept;

 private:
  [[nodiscard]] Result<SimpleStatementStart> StartNextSimpleStatementInternal(
      ResultBatchSink* direct_point_sink,
      StreamBatchStatus* direct_point_status);

  Session* session_ = nullptr;
  std::unique_ptr<SimpleQueryStream> simple_stream_;
};

}  // namespace rocksql
