#pragma once

// =============================================================================
// server/session_extended_state.hpp — Extended Query Registry & Plan-Cache LRU
// =============================================================================
//
// Owns all PostgreSQL v3 Extended Query protocol state for a `Session`:
//   - Prepared statement registry (`prepared_statements_`) and intrusive O(1)
//     bounded per-session compiled plan-payload LRU (`plan_cache_lru_`,
//     `plan_cache_bytes_`).
//   - Portal registry (`portals_`) holding bound parameters, open streaming
//     cursors (`StreamingQueryState`), and `DataChunk`-only materialized
//     payloads tracked in per-portal non-spillable `OperatorMemoryPool`s.
//   - Protocol operations (`Parse`, `Bind*`, `Describe*`, `ExecutePortal*`,
//     `AbortActivePortalExecute`, `Close*`, `GetPreparedStatementStats`,
//     `OnProtocolError`, `Sync`) and savepoint/transaction portal coordination
//     helpers.
//
// Header Firewall Invariant:
//   This header NEVER includes `txn/txn.hpp`, `server/session_internal.hpp`,
//   `server/session.hpp`, or `server/wire/*`.
//
// Reverse-Order Teardown Invariant:
//   Inside `Session`, `extended_reg_` is declared STRICTLY AFTER `txn_ctrl_`
//   and STRICTLY BEFORE `stream_runner_` and `copy_coord_` so every portal's
//   `StreamingQueryState` (and any live `TxnIterator`s inside it) is destroyed
//   BEFORE `txn_ctrl_` destroys `active_txn_`.
// =============================================================================

#include <ankerl/unordered_dense.h>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/hash_utils.hpp"
#include "common/base/status.hpp"
#include "common/types/timezone.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "common/vector/data_chunk.hpp"
#include "plan/plan_types.hpp"
#include "runtime/memory_pool.hpp"
#include "runtime/workload_budget.hpp"

namespace rocksql {

struct KvDirectPlan;
struct PlanCacheState;
struct PortalExecuteResult;
struct PreparedStatementStats;
class ResultBatchSink;
class Session;
struct StatementDescription;
struct StreamBatchStatus;
struct StreamingQueryState;

namespace ast {
struct Statement;
}  // namespace ast

// Per-session registry of Extended Query prepared statements, portals, and
// bounded compiled plan-cache LRU accounting.
class ExtendedQueryRegistry {
 public:
  using BindParamDecoder = std::function<Result<std::vector<Value>>(
      std::span<const LogicalType> param_types, size_t result_column_count,
      const TimeZoneSpec* tz)>;

  // Immutable metadata shared across `PreparedStatement`, every `Portal` bound
  // from it, `Describe*`, and `ExecutePortalWithSink` so Bind and Execute do
  // zero deep copies of `sql`, `param_types`, or `columns`. Never mutate after
  // construction; runtime schema overrides live on `Portal::columns_override`.
  struct PreparedStatementMeta {
    std::string sql;
    std::vector<LogicalType> param_types;
    std::vector<ColumnSchema> columns;
  };

  struct PreparedStatement {
    std::shared_ptr<const PreparedStatementMeta> meta;
    std::shared_ptr<const ast::Statement> parsed_ast;
    std::shared_ptr<PlanCacheState> plan_cache;
    std::shared_ptr<const KvDirectPlan> kv_plan;
    std::vector<uint32_t> param_oids;
    bool is_empty = false;
    bool returns_rows = false;
    bool is_txn_end = false;
    bool is_rollback_to_savepoint = false;

    // Intrusive tracking into `ExtendedQueryRegistry::plan_cache_lru_` for
    // O(1) MRU refresh and bounded per-session compiled plan-payload eviction.
    bool in_plan_cache_lru = false;
    std::list<std::string>::iterator plan_cache_lru_it;
    uint64_t cached_plan_bytes = 0;
  };

  struct Portal {
    Portal();
    ~Portal();
    Portal(Portal&&) noexcept;
    Portal& operator=(Portal&&) noexcept;

    Portal(const Portal&) = delete;
    Portal& operator=(const Portal&) = delete;

    std::string stmt_name;
    std::shared_ptr<const PreparedStatementMeta> meta;
    std::shared_ptr<const ast::Statement> parsed_ast;
    std::shared_ptr<PlanCacheState> plan_cache;
    std::shared_ptr<const KvDirectPlan> kv_plan;
    // Copy-on-write override populated strictly when runtime execution yields a
    // column schema distinct from immutable `meta->columns`.
    std::optional<std::vector<ColumnSchema>> columns_override;
    std::vector<Value> bound_params;
    bool is_empty = false;
    bool returns_rows = false;
    bool is_txn_end = false;
    bool is_rollback_to_savepoint = false;
    size_t created_at_savepoint_depth = 0;
    bool executed = false;
    std::optional<Status> failed_status;
    std::unique_ptr<StreamingQueryState> stream;
    std::vector<ColumnSchema> materialized_columns;

    [[nodiscard]] const std::vector<ColumnSchema>& effective_columns()
        const noexcept {
      return columns_override.has_value() ? *columns_override : meta->columns;
    }

    void MaybeOverrideColumns(const std::vector<ColumnSchema>& runtime_cols) {
      if (effective_columns() != runtime_cols) {
        columns_override = runtime_cols;
      }
    }

    void MaybeOverrideColumns(std::vector<ColumnSchema>&& runtime_cols) {
      if (effective_columns() != runtime_cols) {
        columns_override = std::move(runtime_cols);
      }
    }

    // Non-spillable query & operator pool accounting for `materialized_chunks`
    // while this portal is suspended; released immediately at EOF
    // (`!suspended`), on error/abort, on re-bind, or on `ClosePortal()` /
    // `~Portal()`.
    std::shared_ptr<QueryMemoryPool> materialized_query_pool;
    std::unique_ptr<OperatorMemoryPool> materialized_pool;
    std::vector<DataChunk> materialized_chunks;
    std::string materialized_command_tag;
    size_t chunk_cursor = 0;
    size_t row_in_chunk_cursor = 0;

    // Clears all materialized state (results, cursors, and tracked RAM).
    void ResetMaterializedState() noexcept {
      materialized_columns.clear();
      materialized_chunks.clear();
      materialized_command_tag.clear();
      chunk_cursor = 0;
      row_in_chunk_cursor = 0;
      materialized_pool.reset();
      materialized_query_pool.reset();
    }

    // Releases materialized chunk buffers and `materialized_pool` once the
    // portal reaches EOF while retaining `materialized_columns` and
    // `materialized_command_tag` for PostgreSQL re-execute semantics.
    void ReleaseMaterializedPayload() noexcept {
      materialized_chunks.clear();
      chunk_cursor = 0;
      row_in_chunk_cursor = 0;
      materialized_pool.reset();
      materialized_query_pool.reset();
    }
  };

  explicit ExtendedQueryRegistry(Session* session) noexcept;
  ~ExtendedQueryRegistry();

  ExtendedQueryRegistry(const ExtendedQueryRegistry&) = delete;
  ExtendedQueryRegistry& operator=(const ExtendedQueryRegistry&) = delete;
  ExtendedQueryRegistry(ExtendedQueryRegistry&&) = delete;
  ExtendedQueryRegistry& operator=(ExtendedQueryRegistry&&) = delete;

  // ---------------------------------------------------------------------------
  // Extended Query Protocol Operations
  // ---------------------------------------------------------------------------

  [[nodiscard]] Status Parse(const std::string& stmt_name, std::string_view sql,
                             const std::vector<uint32_t>& param_oids);

  [[nodiscard]] Status BindWithDecoder(const std::string& portal_name,
                                       const std::string& stmt_name,
                                       const BindParamDecoder& decode_fn);

  [[nodiscard]] Status BindValues(const std::string& portal_name,
                                  const std::string& stmt_name,
                                  std::vector<Value> bound_params);

  [[nodiscard]] Status BindText(
      const std::string& portal_name, const std::string& stmt_name,
      const std::vector<std::optional<std::string>>& text_params = {});

  [[nodiscard]] Result<StatementDescription> DescribeStatement(
      const std::string& stmt_name);

  [[nodiscard]] Result<StatementDescription> DescribePortal(
      const std::string& portal_name);

  [[nodiscard]] Result<PortalExecuteResult> ExecutePortal(
      const std::string& portal_name, uint32_t max_rows);

  [[nodiscard]] Result<StreamBatchStatus> ExecutePortalBatch(
      const std::string& portal_name, uint32_t max_rows, bool is_first_batch,
      uint64_t* rows_fetched_this_execute, ResultBatchSink& sink);

  [[nodiscard]] Result<StreamBatchStatus> ExecutePortalWithSink(
      const std::string& portal_name, uint32_t max_rows, bool is_first_batch,
      uint64_t* rows_fetched_this_execute, ResultBatchSink& sink,
      std::vector<ColumnSchema>* out_columns = nullptr);

  void AbortActivePortalExecute(const std::string& portal_name) noexcept;

  [[nodiscard]] Status CloseStatement(const std::string& stmt_name);

  [[nodiscard]] Status ClosePortal(const std::string& portal_name);

  [[nodiscard]] std::optional<PreparedStatementStats> GetPreparedStatementStats(
      const std::string& stmt_name) const;

  void OnProtocolError() noexcept;
  void Sync() noexcept;

  // ---------------------------------------------------------------------------
  // Wire COPY Portal Coordination
  // ---------------------------------------------------------------------------

  [[nodiscard]] bool IsPreparedStatementCopy(std::string_view stmt_name) const;
  [[nodiscard]] bool IsPortalCopy(std::string_view portal_name) const;
  [[nodiscard]] Portal* FindPortal(const std::string& portal_name) noexcept;
  void ArmPortalExecActivity(std::string_view sql_text);
  void MarkPortalCopyCompleted(std::string_view portal_name,
                               std::string_view command_tag) noexcept;
  void MarkPortalCopyFailed(std::string_view portal_name, Status err) noexcept;
  void DisarmPortalExecActivityIfArmed() noexcept;

  // ---------------------------------------------------------------------------
  // Plan-Cache LRU Observability
  // ---------------------------------------------------------------------------

  [[nodiscard]] size_t CachedPlanCount() const noexcept {
    return plan_cache_lru_.size();
  }
  [[nodiscard]] uint64_t CachedPlanBytes() const noexcept {
    return plan_cache_bytes_;
  }

  // ---------------------------------------------------------------------------
  // Portal Stream Materialization, Workload Tier & Transaction Coordination
  // ---------------------------------------------------------------------------

  [[nodiscard]] Status CloseOrAbortPortalStream(Portal* portal);
  [[nodiscard]] Status MaterializePortalStream(const std::string& portal_name);
  [[nodiscard]] Status MaterializeSuspendedInTxnPortals(
      const std::string* skip_portal_name = nullptr);
  [[nodiscard]] Status MaterializeSuspendedIdlePortals(
      const std::string* skip_portal_name = nullptr);
  [[nodiscard]] Status CloseAllStreamingPortals(bool abort_txns);

  // Savepoint & transaction boundary portal coordination called by
  // `SessionTxnController`.
  void ClearPortals() noexcept { portals_.clear(); }
  void ClampPortalSavepointDepths(size_t target_depth) noexcept;
  [[nodiscard]] Status PreparePortalsForRollbackToSavepoint(size_t target_depth,
                                                            bool in_failed_txn);
  void PrunePortalsAfterSavepoint(size_t target_depth) noexcept;

  [[nodiscard]] WorkloadTier PortalWorkloadTier(
      const std::string& portal_name) const noexcept;
  [[nodiscard]] WorkloadTier MaxActivePortalWorkloadTier() const noexcept;
  [[nodiscard]] bool HasActivePortalStream(
      const std::string& portal_name) const noexcept;

 private:
  [[nodiscard]] Status MaterializeSuspendedPortals(
      bool want_idle_autocommit, const std::string* skip_portal_name);
  void RemovePreparedFromPlanCacheLru(PreparedStatement* entry) noexcept;
  void ErasePreparedStatement(const std::string& stmt_name) noexcept;
  void SyncPreparedPlanCacheLru(const std::string& stmt_name,
                                bool move_to_front);
  void EvictPlanCacheLruIfNeeded(std::string_view protect_stmt_name) noexcept;

  Session* session_ = nullptr;
  ankerl::unordered_dense::map<std::string, PreparedStatement,
                               TransparentStringHash, std::equal_to<>>
      prepared_statements_;
  std::list<std::string> plan_cache_lru_;
  uint64_t plan_cache_bytes_ = 0;

  ankerl::unordered_dense::map<std::string, Portal, TransparentStringHash,
                               std::equal_to<>>
      portals_;
  std::chrono::steady_clock::time_point active_portal_exec_started_at_;
  bool active_portal_exec_armed_ = false;
};

}  // namespace rocksql
