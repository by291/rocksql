// =============================================================================
// server/session.cpp — Per-Session SQL Execution & Transaction State Machine
// =============================================================================
//
// Implements `Session`'s Simple Query lifecycle, PG transaction state machine
// (`IDLE` / `IN_TXN` / `FAILED_TXN`), DDL, `VACUUM`, `ANALYZE`, `EXPLAIN`, and
// plan execution inside MVCC transactions. PG v3 Extended Query protocol
// handlers (`Parse`/`Bind`/`Describe`/`ExecutePortal`/`Close`/`Sync`) live in
// `src/server/session_extended.cpp`.
// =============================================================================

#include "server/session.hpp"

#include <fmt/format.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/logging.hpp"
#include "execution/exec_context.hpp"
#include "execution/operator.hpp"
#include "execution/pipeline.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

std::string_view StmtBlockRejectionName(ast::StmtKind kind) noexcept {
  switch (kind) {
    case ast::StmtKind::CREATE_TABLE:
      return "CREATE TABLE";
    case ast::StmtKind::DROP_TABLE:
      return "DROP TABLE";
    case ast::StmtKind::CREATE_INDEX:
      return "CREATE INDEX";
    case ast::StmtKind::DROP_INDEX:
      return "DROP INDEX";
    case ast::StmtKind::VACUUM:
      return "VACUUM";
    case ast::StmtKind::ANALYZE:
      return "ANALYZE";
    default:
      return "statement";
  }
}

bool IsDdlStmt(ast::StmtKind kind) noexcept {
  return kind == ast::StmtKind::CREATE_TABLE ||
         kind == ast::StmtKind::DROP_TABLE ||
         kind == ast::StmtKind::CREATE_INDEX ||
         kind == ast::StmtKind::DROP_INDEX;
}

std::string_view IsolationLevelName(IsolationLevel iso) noexcept {
  switch (iso) {
    case IsolationLevel::REPEATABLE_READ:
      return "repeatable_read";
    case IsolationLevel::READ_COMMITTED:
      return "read_committed";
  }
  return "unknown";
}

std::string_view AccessModeName(AccessMode mode) noexcept {
  switch (mode) {
    case AccessMode::READ_WRITE:
      return "read_write";
    case AccessMode::READ_ONLY:
      return "read_only";
  }
  return "unknown";
}

// Cap exact per-column distinct-key tracking at 65,536 encoded keys so
// `ANALYZE` keeps bounded memory on high-cardinality columns while remaining
// exact up to 65,536 distinct values and extrapolating linearly above that.
constexpr uint64_t kMaxExactNdvSamples = 65536;

struct ColumnStatsAccumulator {
  uint64_t null_count = 0;
  uint64_t non_null_count = 0;
  std::unordered_set<std::string> distinct_keys;
  bool distinct_capped = false;
  uint64_t non_null_at_cap = 0;
  bool has_min_max = false;
  std::string min_key;
  std::string max_key;
  std::optional<Value> min_val;
  std::optional<Value> max_val;
};

// Scans live committed rows of `table` through the pinned MVCC snapshot `txn`
// (`REPEATABLE_READ`, so `OldestActiveReadTs()` stays <= `txn.read_ts()` and
// concurrent `MvccGc` / `VACUUM` cannot reclaim versions visible to `ANALYZE`)
// and computes `TableStats` across all user columns (excluding hidden `_rowid`).
//
// `KeyCodec::EncodeValueAsc(val)` gives a canonical MemComparable byte string
// for every SQL type:
//   - Bytewise lexicographical order matches PostgreSQL ascending sort order
//     across INT4, INT8, FLOAT8, TEXT, NUMERIC(p, s), DATE, TIMESTAMP, BOOLEAN.
//   - Canonicalizes `FLOAT8` `-0.0 == +0.0` and all `NaN` payloads into a
//     single positive quiet NaN sorting above `+Infinity`, keeping NDV and
//     `min_val`/`max_val` 100% consistent with `KeyCodec` & index ordering.
Result<TableStats> AnalyzeSingleTable(const Transaction& txn,
                                      const TableCatalogEntry& table) {
  const size_t total_cols = table.columns.size();
  const size_t user_col_count =
      (table.has_hidden_rowid && total_cols > 0) ? (total_cols - 1)
                                                 : total_cols;

  std::vector<LogicalType> full_schema;
  full_schema.reserve(total_cols);
  for (const ColumnDef& col : table.columns) {
    full_schema.push_back(col.type);
  }

  std::vector<uint32_t> projected_cols;
  projected_cols.reserve(user_col_count);
  for (size_t i = 0; i < user_col_count; ++i) {
    projected_cols.push_back(static_cast<uint32_t>(i));
  }

  const std::string table_prefix = KeyCodec::EncodeTablePrefix(table.table_id);
  std::unique_ptr<TxnIterator> iter = txn.ScanPrefix(table_prefix);
  if (!iter) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::ExecuteAnalyze failed to open MVCC prefix iterator");
  }

  std::vector<ColumnStatsAccumulator> accs(user_col_count);
  uint64_t row_count = 0;
  std::string encoded_key;

  for (; iter->Valid(); iter->Next()) {
    auto decoded =
        RowCodec::DecodeRow(iter->Value(), full_schema, projected_cols);
    if (!decoded.ok()) {
      return decoded.status();
    }

    ++row_count;
    const std::vector<Value>& row_vals = decoded.value();

    for (size_t c = 0; c < user_col_count; ++c) {
      const Value& val = row_vals[c];
      ColumnStatsAccumulator& acc = accs[c];
      if (val.IsNull()) {
        ++acc.null_count;
        continue;
      }

      ++acc.non_null_count;
      encoded_key.clear();
      KeyCodec::EncodeValueAsc(val, &encoded_key);

      if (!acc.has_min_max) {
        acc.min_key = encoded_key;
        acc.max_key = encoded_key;
        acc.min_val = val;
        acc.max_val = val;
        acc.has_min_max = true;
      } else {
        if (encoded_key < acc.min_key) {
          acc.min_key = encoded_key;
          acc.min_val = val;
        }
        if (encoded_key > acc.max_key) {
          acc.max_key = encoded_key;
          acc.max_val = val;
        }
      }

      if (!acc.distinct_capped) {
        acc.distinct_keys.insert(encoded_key);
        if (acc.distinct_keys.size() >= kMaxExactNdvSamples) {
          acc.distinct_capped = true;
          acc.non_null_at_cap = acc.non_null_count;
        }
      }
    }
  }
  if (!iter->status().ok()) {
    return iter->status();
  }

  TableStats stats;
  stats.table_id = table.table_id;
  stats.row_count = row_count;
  stats.column_stats.reserve(user_col_count);

  for (size_t c = 0; c < user_col_count; ++c) {
    ColumnStatsAccumulator& acc = accs[c];
    ColumnStats cs;
    cs.col_id = table.columns[c].col_id;
    cs.null_frac = (row_count == 0)
                       ? 0.0
                       : static_cast<double>(acc.null_count) /
                             static_cast<double>(row_count);

    if (!acc.distinct_capped) {
      cs.ndv = static_cast<uint64_t>(acc.distinct_keys.size());
    } else {
      // Scale observed distinct density linearly across all non-NULL values,
      // clamped cleanly to [kMaxExactNdvSamples, non_null_count].
      const double scaled =
          static_cast<double>(kMaxExactNdvSamples) *
          (static_cast<double>(acc.non_null_count) /
           static_cast<double>(acc.non_null_at_cap));
      const uint64_t est =
          (scaled >= static_cast<double>(acc.non_null_count))
              ? acc.non_null_count
              : static_cast<uint64_t>(std::llround(scaled));
      cs.ndv = std::clamp(est, kMaxExactNdvSamples, acc.non_null_count);
    }

    cs.min_val = std::move(acc.min_val);
    cs.max_val = std::move(acc.max_val);
    stats.column_stats.push_back(std::move(cs));
  }

  return stats;
}

// Lowers a bound DML/SELECT statement through M1-M3 logical optimization (using
// persisted CBO statistics when `catalog` is non-null) into a `PhysicalPlanNode`
// tree ready for `EXPLAIN` formatting or `PipelineBuilder::BuildExecutor`.
Result<std::unique_ptr<PhysicalPlanNode>> BuildPhysicalPlan(
    const BoundStatement& bound, const Catalog* catalog) {
  auto logical_res = Planner::CreateLogicalPlan(bound);
  if (!logical_res.ok()) {
    return logical_res.status();
  }

  std::unique_ptr<LogicalPlanNode> optimized =
      Planner::OptimizeLogicalPlan(std::move(logical_res).value(), catalog);

  return Planner::CreatePhysicalPlan(*optimized, catalog);
}

// Lowers `physical_plan` into a multi-pipeline `PipelineExecutor`, executes all
// stages in topological order inside `txn`, rolls back only `stmt_write_set_`
// on runtime failure, and promotes statement writes into `txn_write_set_` on
// success.
Result<std::unique_ptr<PipelineExecutor>> ExecutePhysicalPlanInTxn(
    const PhysicalPlanNode& physical_plan, Transaction* txn, Catalog* catalog,
    bool collect_telemetry, const ExecContext* exec_ctx,
    double* out_elapsed_ms) {
  auto exec_res = PipelineBuilder::BuildExecutor(
      physical_plan, txn, catalog, collect_telemetry, exec_ctx);
  if (!exec_res.ok()) {
    return exec_res.status();
  }
  std::unique_ptr<PipelineExecutor> exec = std::move(exec_res).value();

  const auto t0 = std::chrono::steady_clock::now();
  Status exec_st = exec->Execute();
  const auto t1 = std::chrono::steady_clock::now();
  if (!exec_st.ok()) {
    txn->RollbackStatement();
    return exec_st;
  }

  if (out_elapsed_ms != nullptr) {
    *out_elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
  }

  // Promote buffered `stmt_write_set_` writes into `txn_write_set_` so
  // subsequent statements in an explicit transaction observe their own writes
  // while leaving `txn` open until `COMMIT` / `ROLLBACK`.
  txn->CommitStatement();
  return exec;
}

QueryResult FormatExplainQueryResult(const std::string& plan_text) {
  QueryResult result;
  result.command_tag = "EXPLAIN";
  result.columns.push_back(
      ColumnSchema{"QUERY PLAN", LogicalType{TypeId::TEXT}});

  // Split indented multi-line physical plan text into 1-column `TEXT` rows,
  // matching PostgreSQL's `EXPLAIN` output framing.
  std::istringstream lines(plan_text);
  std::string line;
  while (std::getline(lines, line)) {
    result.rows.push_back({Value::MakeText(std::move(line))});
  }

  return result;
}

}  // namespace

Session::Session(Database* db, uint32_t conn_id)
    : db_(db), conn_id_(conn_id) {}

Session::~Session() {
  // Always abort & destroy `active_txn_` BEFORE unlocking `txn_schema_lock_`
  // so no concurrent DDL (`DROP TABLE` / `CREATE INDEX`) can acquire exclusive
  // `schema_lock_` while an uncommitted `Transaction` still lives or reads.
  AbortAndResetExplicitTxn("disconnect");
}

bool Session::ShouldLogQueryComplete(double elapsed_ms) const noexcept {
  const uint64_t threshold_ms =
      (db_ != nullptr) ? db_->config().slow_query_ms : 0;
  const bool is_slow =
      (threshold_ms > 0 && elapsed_ms >= static_cast<double>(threshold_ms));
  return is_slow || spdlog::should_log(spdlog::level::debug);
}

void Session::LogQueryComplete(std::string_view protocol, std::string_view sql,
                               uint64_t txn_id, std::string_view tag,
                               uint64_t rows, double elapsed_ms) const {
  const uint64_t threshold_ms =
      (db_ != nullptr) ? db_->config().slow_query_ms : 0;
  const bool is_slow =
      (threshold_ms > 0 && elapsed_ms >= static_cast<double>(threshold_ms));
  const bool need_debug = spdlog::should_log(spdlog::level::debug);

  // Skip SQL string sanitization completely on fast queries in INFO mode.
  if (!is_slow && !need_debug) {
    return;
  }

  const std::string sql_summary = FormatSqlForLog(sql);
  if (need_debug) {
    spdlog::debug(
        "query_complete protocol={} conn_id={} txn_id={} tag=\"{}\" rows={} "
        "elapsed_ms={:.2f} sql=\"{}\"",
        protocol, conn_id_, txn_id, tag, rows, elapsed_ms, sql_summary);
  }

  if (is_slow) {
    spdlog::warn(
        "slow_query protocol={} conn_id={} txn_id={} tag=\"{}\" rows={} "
        "elapsed_ms={:.2f} threshold_ms={} sql=\"{}\"",
        protocol, conn_id_, txn_id, tag, rows, elapsed_ms, threshold_ms,
        sql_summary);
  }
}

void Session::LogQueryError(std::string_view protocol, std::string_view sql,
                            uint64_t txn_id, const Status& err,
                            double elapsed_ms) const {
  const SqlState state = err.sql_state();
  spdlog::level::level_enum level = spdlog::level::debug;
  if (state == SqlState::INTERNAL_ERROR) {
    level = spdlog::level::err;
  } else if (state == SqlState::SERIALIZATION_FAILURE ||
             state == SqlState::PROTOCOL_VIOLATION) {
    level = spdlog::level::warn;
  }

  if (!spdlog::should_log(level)) {
    return;
  }

  spdlog::log(
      level,
      "query_error protocol={} conn_id={} txn_id={} sqlstate={} "
      "elapsed_ms={:.2f} msg=\"{}\" sql=\"{}\"",
      protocol, conn_id_, txn_id, SqlStateCode(state), elapsed_ms,
      err.message(), FormatSqlForLog(sql));
}

char Session::TransactionStatusChar() const noexcept {
  switch (txn_state_) {
    case TxnState::IDLE:
      return 'I';
    case TxnState::IN_TXN:
      return 'T';
    case TxnState::FAILED_TXN:
      return 'E';
  }
  return 'I';
}

bool Session::IsTxnEndStatement(const ast::Statement& stmt) noexcept {
  return stmt.kind == ast::StmtKind::COMMIT ||
         stmt.kind == ast::StmtKind::ROLLBACK;
}

bool Session::IsRollbackToSavepointStatement(
    const ast::Statement& stmt) noexcept {
  return stmt.kind == ast::StmtKind::ROLLBACK_TO_SAVEPOINT;
}

Status Session::CheckReadOnlyReject(const ast::Statement& stmt,
                                    AccessMode mode) {
  if (mode != AccessMode::READ_ONLY) {
    return Status::Ok();
  }

  switch (stmt.kind) {
    case ast::StmtKind::INSERT:
      return Status::Error(
          SqlState::READ_ONLY_SQL_TRANSACTION,
          "cannot execute INSERT in a read-only transaction");
    case ast::StmtKind::UPDATE:
      return Status::Error(
          SqlState::READ_ONLY_SQL_TRANSACTION,
          "cannot execute UPDATE in a read-only transaction");
    case ast::StmtKind::DELETE:
      return Status::Error(
          SqlState::READ_ONLY_SQL_TRANSACTION,
          "cannot execute DELETE in a read-only transaction");
    case ast::StmtKind::CREATE_TABLE:
    case ast::StmtKind::DROP_TABLE:
    case ast::StmtKind::CREATE_INDEX:
    case ast::StmtKind::DROP_INDEX:
      return Status::Errorf(
          SqlState::READ_ONLY_SQL_TRANSACTION,
          "cannot execute {} in a read-only transaction",
          StmtBlockRejectionName(stmt.kind));
    case ast::StmtKind::EXPLAIN: {
      // Plain `EXPLAIN <DML>` only builds and prints the physical plan without
      // mutating storage, so PostgreSQL permits it even in `READ ONLY`.
      // `EXPLAIN ANALYZE <DML>` executes the plan and must fail with `25006`,
      // whereas `EXPLAIN ANALYZE SELECT` remains permitted.
      const auto& exp = static_cast<const ast::ExplainStmt&>(stmt);
      if (exp.analyze && exp.inner != nullptr) {
        return CheckReadOnlyReject(*exp.inner, mode);
      }
      return Status::Ok();
    }
    default:
      return Status::Ok();
  }
}

Status Session::FailInTxn(Status err) {
  if (txn_state_ == TxnState::IN_TXN) {
    txn_state_ = TxnState::FAILED_TXN;
  }
  return err;
}

Status Session::HandleParseError(Status err) {
  // PostgreSQL aborts an active transaction block even on syntax (`42601`),
  // unsupported-feature (`0A000`), or parse-time numeric overflow (`22003`)
  // failures.
  if (txn_state_ == TxnState::IN_TXN) {
    txn_state_ = TxnState::FAILED_TXN;
  } else if (txn_state_ == TxnState::FAILED_TXN &&
             (err.sql_state() == SqlState::FEATURE_NOT_SUPPORTED ||
              err.sql_state() == SqlState::NUMERIC_OUT_OF_RANGE)) {
    // Valid PostgreSQL SQL that RockSQL rejects at parse time with `0A000`
    // or `22003` would be ignored with `25P02` in an already-failed
    // transaction block.
    return Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block");
  }
  return err;
}

void Session::AbortAndResetExplicitTxn(std::string_view reason) {
  if (active_txn_) {
    const uint64_t txn_id = active_txn_->txn_id();
    if (db_ != nullptr && db_->txn_manager() != nullptr) {
      db_->txn_manager()->Abort(active_txn_.get());
    }
    spdlog::debug("txn_rollback conn_id={} txn_id={} reason={}", conn_id_,
                  txn_id, reason);
    active_txn_.reset();
  }

  if (txn_schema_lock_.owns_lock()) {
    txn_schema_lock_.unlock();
  }

  // `SET SESSION CHARACTERISTICS` is transactional in PostgreSQL: when an
  // explicit transaction aborts (full ROLLBACK, failed COMMIT, or disconnect),
  // restore the session defaults saved when that transaction began.
  if (txn_saved_session_chars_.has_value()) {
    session_default_txn_chars_ = *txn_saved_session_chars_;
    txn_saved_session_chars_.reset();
  }
  savepoint_session_chars_.clear();

  txn_state_ = TxnState::IDLE;
  portals_.clear();
}

Status Session::BeginChainedTxn(TxnCharacteristics chars) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();

  // DDL fairness invariant: always release `txn_schema_lock_` BEFORE acquiring
  // the chained transaction's shared lock. `SharedGate::lock_shared()` blocks
  // whenever `waiting_writers_ > 0`, so dropping and re-acquiring the shared
  // lock gives any queued DDL writer (`CREATE/DROP TABLE|INDEX`) immediate
  // priority between chained transactions instead of starving it indefinitely.
  // `active_txn_` is always reset/aborted prior to calling `BeginChainedTxn`
  // so no `Transaction` handle ever outlives its shared schema lock.
  if (txn_schema_lock_.owns_lock()) {
    txn_schema_lock_.unlock();
  }

  std::shared_lock<SharedGate> schema_lock = catalog->AcquireSchemaSharedLock();

  std::unique_ptr<Transaction> txn =
      txn_mgr->Begin(chars.isolation_level, chars.access_mode);
  if (!txn) {
    txn_state_ = TxnState::IDLE;
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session failed to begin chained transaction");
  }

  txn_schema_lock_ = std::move(schema_lock);
  active_txn_ = std::move(txn);
  txn_state_ = TxnState::IN_TXN;
  txn_saved_session_chars_ = session_default_txn_chars_;
  savepoint_session_chars_.clear();
  last_txn_id_ = active_txn_->txn_id();

  spdlog::debug(
      "txn_begin conn_id={} txn_id={} read_ts={} isolation={} access_mode={} "
      "chained=true",
      conn_id_, active_txn_->txn_id(), active_txn_->read_ts(),
      IsolationLevelName(active_txn_->isolation_level()),
      AccessModeName(active_txn_->access_mode()));
  return Status::Ok();
}

Result<QueryResult> Session::ExecuteRollbackToSavepoint(std::string_view name) {
  if (!active_txn_) {
    return FailInTxn(Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session missing active transaction on ROLLBACK TO SAVEPOINT"));
  }

  // Resolve the savepoint's stack index BEFORE unwinding `active_txn_` so we
  // know the exact index into our parallel `savepoint_session_chars_` stack and
  // which portals (created strictly after that savepoint) must be closed.
  const std::optional<size_t> target_idx =
      active_txn_->FindSavepointIndex(name);
  if (!target_idx.has_value()) {
    return FailInTxn(Status::Errorf(
        SqlState::INVALID_SAVEPOINT_SPECIFICATION,
        "savepoint \"{}\" does not exist", name));
  }

  if (Status st = active_txn_->RollbackToSavepoint(name); !st.ok()) {
    return FailInTxn(std::move(st));
  }

  // `savepoint_session_chars_` stays strictly parallel to `Transaction`'s
  // savepoint stack: index `i` captures the session defaults active right
  // before savepoint `i` was created. Restoring `[target_idx]` and truncating
  // to `target_idx + 1` keeps the target savepoint's snapshot alive on the
  // stack so repeated `ROLLBACK TO <name>` calls remain idempotent.
  if (*target_idx < savepoint_session_chars_.size()) {
    session_default_txn_chars_ = savepoint_session_chars_[*target_idx];
    savepoint_session_chars_.resize(*target_idx + 1);
  }
  assert(savepoint_session_chars_.size() == active_txn_->savepoint_depth());

  // Close portals bound strictly after the target savepoint while preserving
  // portals created at or before it (`created_at_savepoint_depth <= target_idx`).
  std::erase_if(portals_, [target_depth = *target_idx](const auto& item) {
    return item.second.created_at_savepoint_depth > target_depth;
  });

  // `ROLLBACK TO SAVEPOINT` recovers an aborted (`FAILED_TXN` / `'E'`) block
  // back to active `IN_TXN` (`'T'`).
  txn_state_ = TxnState::IN_TXN;

  spdlog::debug(
      "txn_rollback_to_savepoint conn_id={} txn_id={} savepoint=\"{}\" "
      "depth={}",
      conn_id_, active_txn_->txn_id(), name, active_txn_->savepoint_depth());
  return QueryResult{.command_tag = "ROLLBACK"};
}

Result<QueryResult> Session::ExecuteAbortOrRollback(bool chain,
                                                    std::string_view reason) {
  const TxnCharacteristics prev_chars =
      active_txn_ ? active_txn_->characteristics() : session_default_txn_chars_;

  AbortAndResetExplicitTxn(reason);

  if (chain) {
    if (Status st = BeginChainedTxn(prev_chars); !st.ok()) {
      return st;
    }
  }

  return QueryResult{.command_tag = "ROLLBACK"};
}

QueryResult Session::ApplySessionCharacteristics(
    const ast::SetSessionCharacteristicsStmt& stmt) noexcept {
  if (stmt.isolation_level.has_value()) {
    session_default_txn_chars_.isolation_level = *stmt.isolation_level;
  }
  if (stmt.access_mode.has_value()) {
    session_default_txn_chars_.access_mode = *stmt.access_mode;
  }
  return QueryResult{.command_tag = "SET"};
}

Result<std::vector<QueryResult>> Session::Execute(std::string_view sql) {
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::Execute called on uninitialized Database");
  }

  const auto started_at = std::chrono::steady_clock::now();
  last_txn_id_ = active_txn_ ? active_txn_->txn_id() : 0;

  auto elapsed_ms = [&started_at]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - started_at)
        .count();
  };

  auto parsed_res = Parser::Parse(sql);
  if (!parsed_res.ok()) {
    Status err = HandleParseError(parsed_res.status());
    LogQueryError("simple", sql, last_txn_id_, err, elapsed_ms());
    return err;
  }

  const auto& stmts = parsed_res.value();
  std::vector<QueryResult> results;
  results.reserve(stmts.size());

  for (const auto& stmt : stmts) {
    if (stmt == nullptr) {
      Status err = FailInTxn(Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session::Execute encountered null parsed statement"));
      LogQueryError("simple", sql, last_txn_id_, err, elapsed_ms());
      return err;
    }

    auto stmt_res = ExecuteStatement(*stmt);
    if (!stmt_res.ok()) {
      LogQueryError("simple", sql, last_txn_id_, stmt_res.status(),
                    elapsed_ms());
      return stmt_res.status();
    }
    results.push_back(std::move(stmt_res).value());
  }

  if (!results.empty()) {
    const double ms = elapsed_ms();
    if (ShouldLogQueryComplete(ms)) {
      uint64_t total_rows = 0;
      for (const QueryResult& res : results) {
        total_rows +=
            !res.rows.empty() ? static_cast<uint64_t>(res.rows.size())
                              : res.rows_affected;
      }

      if (results.size() == 1) {
        LogQueryComplete("simple", sql, last_txn_id_, results[0].command_tag,
                         total_rows, ms);
      } else {
        const std::string tag = fmt::format("MULTI({})", results.size());
        LogQueryComplete("simple", sql, last_txn_id_, tag, total_rows, ms);
      }
    }
  }

  return results;
}

Result<QueryResult> Session::ExecuteStatement(
    const ast::Statement& stmt,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx) {
  switch (txn_state_) {
    case TxnState::FAILED_TXN:
      return ExecuteInFailedTxnState(stmt);
    case TxnState::IN_TXN:
      return ExecuteInActiveTxnState(stmt, param_type_hints, exec_ctx);
    case TxnState::IDLE:
      return ExecuteInIdleState(stmt, param_type_hints, exec_ctx);
  }
  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Session encountered unknown transaction state");
}

Result<QueryResult> Session::ExecuteInFailedTxnState(
    const ast::Statement& stmt) {
  // `ROLLBACK TO [SAVEPOINT] <name>` is the sole non-ending command allowed in
  // `FAILED_TXN` (`'E'`), unwinding buffered writes and recovering to `'T'`
  // (or raising `3B001` while remaining in `'E'` if the savepoint is missing).
  if (stmt.kind == ast::StmtKind::ROLLBACK_TO_SAVEPOINT) {
    const auto& rb_sp = static_cast<const ast::RollbackToSavepointStmt&>(stmt);
    return ExecuteRollbackToSavepoint(rb_sp.name);
  }

  // In PostgreSQL's `TBLOCK_ABORT` state, both `ROLLBACK` and `COMMIT` clean up
  // the aborted transaction block, restore any pre-BEGIN session defaults,
  // clear open portals, and emit `"ROLLBACK"`. With `AND CHAIN`, immediately
  // begin a replacement transaction inheriting the ended block's isolation
  // level and access mode.
  if (IsTxnEndStatement(stmt)) {
    const bool chain =
        (stmt.kind == ast::StmtKind::COMMIT)
            ? static_cast<const ast::CommitStmt&>(stmt).chain
            : static_cast<const ast::RollbackStmt&>(stmt).chain;
    return ExecuteAbortOrRollback(chain, chain ? "abort_chain" : "rollback");
  }

  return Status::Error(
      SqlState::IN_FAILED_SQL_TRANSACTION,
      "current transaction is aborted, commands ignored until end of "
      "transaction block");
}

Result<QueryResult> Session::ExecuteInIdleState(
    const ast::Statement& stmt,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();

  // ---------------------------------------------------------------------------
  // Transaction Control in IDLE (`'I'`)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::BEGIN) {
    const auto& begin_stmt = static_cast<const ast::BeginStmt&>(stmt);
    const IsolationLevel iso = begin_stmt.isolation_level.value_or(
        session_default_txn_chars_.isolation_level);
    const AccessMode mode =
        begin_stmt.access_mode.value_or(session_default_txn_chars_.access_mode);

    // Pin shared `schema_lock_` BEFORE creating `active_txn_` so DDL can never
    // run mid-transaction, while concurrent explicit transactions share the lock.
    std::shared_lock<SharedGate> schema_lock =
        catalog->AcquireSchemaSharedLock();
    std::unique_ptr<Transaction> txn = txn_mgr->Begin(iso, mode);
    if (!txn) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session::Execute failed to begin transaction");
    }

    txn_schema_lock_ = std::move(schema_lock);
    active_txn_ = std::move(txn);
    txn_state_ = TxnState::IN_TXN;
    txn_saved_session_chars_ = session_default_txn_chars_;
    savepoint_session_chars_.clear();
    last_txn_id_ = active_txn_->txn_id();

    spdlog::debug(
        "txn_begin conn_id={} txn_id={} read_ts={} isolation={} access_mode={}",
        conn_id_, active_txn_->txn_id(), active_txn_->read_ts(),
        IsolationLevelName(active_txn_->isolation_level()),
        AccessModeName(active_txn_->access_mode()));
    return QueryResult{.command_tag = "BEGIN"};
  }

  if (stmt.kind == ast::StmtKind::COMMIT) {
    const auto& commit_stmt = static_cast<const ast::CommitStmt&>(stmt);
    if (commit_stmt.chain) {
      return Status::Error(
          SqlState::NO_ACTIVE_SQL_TRANSACTION,
          "COMMIT AND CHAIN can only be used in transaction blocks");
    }
    portals_.clear();
    return QueryResult{.command_tag = "COMMIT"};
  }

  if (stmt.kind == ast::StmtKind::ROLLBACK) {
    const auto& rb_stmt = static_cast<const ast::RollbackStmt&>(stmt);
    if (rb_stmt.chain) {
      return Status::Error(
          SqlState::NO_ACTIVE_SQL_TRANSACTION,
          "ROLLBACK AND CHAIN can only be used in transaction blocks");
    }
    portals_.clear();
    return QueryResult{.command_tag = "ROLLBACK"};
  }

  if (stmt.kind == ast::StmtKind::SAVEPOINT) {
    return Status::Error(SqlState::NO_ACTIVE_SQL_TRANSACTION,
                         "SAVEPOINT can only be used in transaction blocks");
  }

  if (stmt.kind == ast::StmtKind::ROLLBACK_TO_SAVEPOINT) {
    return Status::Error(
        SqlState::NO_ACTIVE_SQL_TRANSACTION,
        "ROLLBACK TO SAVEPOINT can only be used in transaction blocks");
  }

  if (stmt.kind == ast::StmtKind::RELEASE_SAVEPOINT) {
    return Status::Error(
        SqlState::NO_ACTIVE_SQL_TRANSACTION,
        "RELEASE SAVEPOINT can only be used in transaction blocks");
  }

  if (stmt.kind == ast::StmtKind::SET_TRANSACTION) {
    spdlog::warn(
        "set_transaction_outside_txn conn_id={} "
        "msg=\"SET TRANSACTION can only be used in transaction blocks\"",
        conn_id_);
    return QueryResult{.command_tag = "SET"};
  }

  if (stmt.kind == ast::StmtKind::SET_SESSION_CHARACTERISTICS) {
    return ApplySessionCharacteristics(
        static_cast<const ast::SetSessionCharacteristicsStmt&>(stmt));
  }

  // Placeholder until Task 3 wires transactional GUC execution into Session.
  if (stmt.kind == ast::StmtKind::SET_GUC ||
      stmt.kind == ast::StmtKind::SHOW_GUC) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "feature not supported: SET/SHOW/RESET GUC execution not yet "
        "implemented");
  }

  // ---------------------------------------------------------------------------
  // DDL (`CREATE/DROP TABLE`, `CREATE/DROP INDEX`)
  // ---------------------------------------------------------------------------
  if (IsDdlStmt(stmt.kind)) {
    if (Status ro_st =
            CheckReadOnlyReject(stmt, session_default_txn_chars_.access_mode);
        !ro_st.ok()) {
      return ro_st;
    }
    return ExecuteDdl(stmt);
  }

  // ---------------------------------------------------------------------------
  // `VACUUM` (MVCC Garbage Collection)
  // ---------------------------------------------------------------------------
  // Runs without an exclusive schema lock; `MvccGc` reads `OldestActiveReadTs()`
  // safely and serializes with background GC via `Database::gc_run_mu_`.
  if (stmt.kind == ast::StmtKind::VACUUM) {
    auto gc_res = db_->RunVacuum();
    if (!gc_res.ok()) {
      return gc_res.status();
    }
    return QueryResult{.command_tag = "VACUUM"};
  }

  // ---------------------------------------------------------------------------
  // `ANALYZE [table]` (Table & Column Optimizer Statistics Collection)
  // ---------------------------------------------------------------------------
  // Holds `schema_lock_` SHARED so concurrent SELECT/DML sessions run freely
  // while `DROP TABLE` / DDL serialize around it. `Catalog::UpdateTableStats`
  // takes `cache_mu_` uniquely under shared `schema_lock_` (`schema_lock_` ->
  // `cache_mu_`).
  if (stmt.kind == ast::StmtKind::ANALYZE) {
    auto schema_lock = catalog->AcquireSchemaSharedLock();
    return ExecuteAnalyze(stmt);
  }

  // ---------------------------------------------------------------------------
  // `EXPLAIN [ANALYZE]` (Plan Formatting & Optional Telemetry Execution)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::EXPLAIN) {
    if (Status ro_st =
            CheckReadOnlyReject(stmt, session_default_txn_chars_.access_mode);
        !ro_st.ok()) {
      return ro_st;
    }

    auto schema_lock = catalog->AcquireSchemaSharedLock();
    return ExecuteExplain(stmt, /*active_txn=*/nullptr, param_type_hints,
                          exec_ctx);
  }

  // ---------------------------------------------------------------------------
  // Auto-Commit DML / `SELECT`
  // ---------------------------------------------------------------------------
  if (Status ro_st =
          CheckReadOnlyReject(stmt, session_default_txn_chars_.access_mode);
      !ro_st.ok()) {
    return ro_st;
  }

  // Hold `schema_lock_` SHARED across the full bind -> optimize -> plan ->
  // execute -> commit cycle so concurrent DML/SELECT sessions execute in
  // parallel while DDL serializes cleanly around them.
  auto schema_lock = catalog->AcquireSchemaSharedLock();

  std::unique_ptr<Transaction> txn =
      txn_mgr->Begin(session_default_txn_chars_.isolation_level,
                     session_default_txn_chars_.access_mode);
  if (!txn) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::Execute failed to begin transaction");
  }
  last_txn_id_ = txn->txn_id();

  auto exec_res =
      ExecutePlanInTxn(stmt, txn.get(), param_type_hints, exec_ctx);
  if (!exec_res.ok()) {
    txn_mgr->Abort(txn.get());
    return exec_res.status();
  }

  if (Status commit_st = txn_mgr->Commit(txn.get()); !commit_st.ok()) {
    txn_mgr->Abort(txn.get());
    return commit_st;
  }

  return exec_res;
}

Result<QueryResult> Session::ExecuteInActiveTxnState(
    const ast::Statement& stmt,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx) {
  TxnManager* txn_mgr = db_->txn_manager();

  // ---------------------------------------------------------------------------
  // Transaction Control in IN_TXN (`'T'`)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::BEGIN) {
    txn_state_ = TxnState::FAILED_TXN;
    return Status::Error(SqlState::ACTIVE_SQL_TRANSACTION,
                         "there is already a transaction in progress");
  }

  if (stmt.kind == ast::StmtKind::ROLLBACK) {
    const auto& rb_stmt = static_cast<const ast::RollbackStmt&>(stmt);
    return ExecuteAbortOrRollback(
        rb_stmt.chain, rb_stmt.chain ? "rollback_chain" : "rollback");
  }

  if (stmt.kind == ast::StmtKind::COMMIT) {
    if (!active_txn_) {
      AbortAndResetExplicitTxn("missing_active_txn");
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session missing active transaction on COMMIT");
    }

    const auto& commit_stmt = static_cast<const ast::CommitStmt&>(stmt);
    const uint64_t txn_id = active_txn_->txn_id();
    const size_t write_count = active_txn_->write_count();
    const TxnCharacteristics prev_chars = active_txn_->characteristics();
    last_txn_id_ = txn_id;

    // Attempt MVCC commit BEFORE releasing `txn_schema_lock_`. Regardless of
    // whether Commit succeeds or fails (e.g. `40001` / `23505`), PostgreSQL
    // ends the transaction block, clears open portals, and restores `'I'`
    // (without chaining on commit failure).
    Status commit_st = txn_mgr->Commit(active_txn_.get());
    if (!commit_st.ok()) {
      AbortAndResetExplicitTxn("commit_failed");
      return commit_st;
    }

    spdlog::debug("txn_commit conn_id={} txn_id={} writes={} global_ts={}",
                  conn_id_, txn_id, write_count, txn_mgr->CurrentTimestamp());

    active_txn_.reset();
    txn_saved_session_chars_.reset();
    savepoint_session_chars_.clear();
    portals_.clear();

    if (commit_stmt.chain) {
      if (Status chain_st = BeginChainedTxn(prev_chars); !chain_st.ok()) {
        return chain_st;
      }
      return QueryResult{.command_tag = "COMMIT"};
    }

    if (txn_schema_lock_.owns_lock()) {
      txn_schema_lock_.unlock();
    }
    txn_state_ = TxnState::IDLE;
    return QueryResult{.command_tag = "COMMIT"};
  }

  if (stmt.kind == ast::StmtKind::SAVEPOINT) {
    if (!active_txn_) {
      return FailInTxn(Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session missing active transaction on SAVEPOINT"));
    }

    const auto& sp_stmt = static_cast<const ast::SavepointStmt&>(stmt);

    // Maintain `savepoint_session_chars_` strictly parallel to `active_txn_`'s
    // savepoint stack so `ROLLBACK TO` restores pre-savepoint session defaults.
    savepoint_session_chars_.push_back(session_default_txn_chars_);
    active_txn_->Savepoint(sp_stmt.name);
    assert(savepoint_session_chars_.size() == active_txn_->savepoint_depth());

    spdlog::debug("txn_savepoint conn_id={} txn_id={} savepoint=\"{}\" depth={}",
                  conn_id_, active_txn_->txn_id(), sp_stmt.name,
                  active_txn_->savepoint_depth());
    return QueryResult{.command_tag = "SAVEPOINT"};
  }

  if (stmt.kind == ast::StmtKind::ROLLBACK_TO_SAVEPOINT) {
    const auto& rb_sp = static_cast<const ast::RollbackToSavepointStmt&>(stmt);
    return ExecuteRollbackToSavepoint(rb_sp.name);
  }

  if (stmt.kind == ast::StmtKind::RELEASE_SAVEPOINT) {
    if (!active_txn_) {
      return FailInTxn(Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session missing active transaction on RELEASE SAVEPOINT"));
    }

    const auto& rel_sp = static_cast<const ast::ReleaseSavepointStmt&>(stmt);
    const std::optional<size_t> target_idx =
        active_txn_->FindSavepointIndex(rel_sp.name);
    if (!target_idx.has_value()) {
      return FailInTxn(Status::Errorf(
          SqlState::INVALID_SAVEPOINT_SPECIFICATION,
          "savepoint \"{}\" does not exist", rel_sp.name));
    }

    if (Status st = active_txn_->ReleaseSavepoint(rel_sp.name); !st.ok()) {
      return FailInTxn(std::move(st));
    }

    // Truncate `savepoint_session_chars_` without reverting
    // `session_default_txn_chars_` so session changes made inside the released
    // savepoint persist into the enclosing scope.
    if (*target_idx < savepoint_session_chars_.size()) {
      savepoint_session_chars_.resize(*target_idx);
    }
    assert(savepoint_session_chars_.size() == active_txn_->savepoint_depth());

    // Clamp surviving portals' depths down to `target_idx` so rolling back a
    // future sibling savepoint at `target_idx` will not mistakenly drop portals
    // created before that sibling savepoint.
    for (auto& [portal_name, portal] : portals_) {
      (void)portal_name;
      portal.created_at_savepoint_depth =
          std::min(portal.created_at_savepoint_depth, *target_idx);
    }

    spdlog::debug(
        "txn_release_savepoint conn_id={} txn_id={} savepoint=\"{}\" depth={}",
        conn_id_, active_txn_->txn_id(), rel_sp.name,
        active_txn_->savepoint_depth());
    return QueryResult{.command_tag = "RELEASE"};
  }

  if (stmt.kind == ast::StmtKind::SET_TRANSACTION) {
    if (!active_txn_) {
      return FailInTxn(Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session missing active transaction on SET TRANSACTION"));
    }

    const auto& set_txn = static_cast<const ast::SetTransactionStmt&>(stmt);
    if (Status st = txn_mgr->SetTransactionCharacteristics(
            active_txn_.get(), set_txn.isolation_level, set_txn.access_mode);
        !st.ok()) {
      return FailInTxn(std::move(st));
    }
    return QueryResult{.command_tag = "SET"};
  }

  if (stmt.kind == ast::StmtKind::SET_SESSION_CHARACTERISTICS) {
    return ApplySessionCharacteristics(
        static_cast<const ast::SetSessionCharacteristicsStmt&>(stmt));
  }

  // Placeholder until Task 3 wires transactional GUC execution into Session.
  if (stmt.kind == ast::StmtKind::SET_GUC ||
      stmt.kind == ast::StmtKind::SHOW_GUC) {
    return FailInTxn(Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "feature not supported: SET/SHOW/RESET GUC execution not yet "
        "implemented"));
  }

  // ---------------------------------------------------------------------------
  // Disallowed Inside Explicit Transaction: DDL, `VACUUM` & `ANALYZE`
  // ---------------------------------------------------------------------------
  // Reject immediately without trying to acquire exclusive `schema_lock_` while
  // holding shared `txn_schema_lock_` — preventing self-deadlock on
  // `SharedGate` and disallowing non-transactional maintenance inside a
  // transaction block. Transitions the block to `FAILED_TXN` (`'E'`).
  if (IsDdlStmt(stmt.kind) || stmt.kind == ast::StmtKind::VACUUM ||
      stmt.kind == ast::StmtKind::ANALYZE) {
    txn_state_ = TxnState::FAILED_TXN;
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "{} cannot run inside a transaction block",
                          StmtBlockRejectionName(stmt.kind));
  }

  // ---------------------------------------------------------------------------
  // `EXPLAIN [ANALYZE]` Inside `IN_TXN` (Reuses Held `txn_schema_lock_`)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::EXPLAIN) {
    if (!active_txn_) {
      txn_state_ = TxnState::FAILED_TXN;
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session missing active transaction");
    }

    if (Status ro_st = CheckReadOnlyReject(stmt, active_txn_->access_mode());
        !ro_st.ok()) {
      return FailInTxn(std::move(ro_st));
    }

    auto explain_res =
        ExecuteExplain(stmt, active_txn_.get(), param_type_hints, exec_ctx);
    if (!explain_res.ok()) {
      txn_state_ = TxnState::FAILED_TXN;
      return explain_res.status();
    }
    return explain_res;
  }

  // ---------------------------------------------------------------------------
  // DML & `SELECT` Inside `IN_TXN` (Reuses Held `txn_schema_lock_`)
  // ---------------------------------------------------------------------------
  if (!active_txn_) {
    txn_state_ = TxnState::FAILED_TXN;
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session missing active transaction");
  }

  if (Status ro_st = CheckReadOnlyReject(stmt, active_txn_->access_mode());
      !ro_st.ok()) {
    return FailInTxn(std::move(ro_st));
  }

  // Record that a snapshot-consuming query/DML ran in this transaction so any
  // subsequent `SET TRANSACTION` rejects with `25001`.
  active_txn_->MarkQueryExecuted();

  // Refresh statement snapshot `read_ts_` if `READ_COMMITTED`.
  txn_mgr->BeginStatement(active_txn_.get());

  auto exec_res =
      ExecutePlanInTxn(stmt, active_txn_.get(), param_type_hints, exec_ctx);
  if (!exec_res.ok()) {
    // Discard only the failing statement's buffered mutations, then mark the
    // explicit transaction block aborted (`'E'`) until `ROLLBACK`/`COMMIT`.
    active_txn_->RollbackStatement();
    txn_state_ = TxnState::FAILED_TXN;
    return exec_res.status();
  }

  return exec_res;
}

Result<QueryResult> Session::ExecuteDdl(const ast::Statement& stmt) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  const auto t0 = std::chrono::steady_clock::now();

  auto elapsed_ms = [&t0]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };

  // Acquire `schema_lock_` EXCLUSIVELY so no concurrent DML/SELECT transaction
  // reads or writes a table while its catalog definition, index metadata, or
  // keyspace range is modified. Lock order: `schema_lock_` -> `cache_mu_` ->
  // `commit_mutex_`.
  auto schema_lock = catalog->AcquireSchemaExclusiveLock();

  auto bound_res = Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    return bound_res.status();
  }

  const BoundStatement& bound = *bound_res.value();
  switch (bound.kind) {
    case BoundStmtKind::CREATE_TABLE: {
      const auto& create = static_cast<const BoundCreateTable&>(bound);
      auto tbl_res = catalog->CreateTable(create.request);
      if (!tbl_res.ok()) {
        return tbl_res.status();
      }
      spdlog::info(
          "ddl_create_table conn_id={} schema={} table={} cols={} "
          "elapsed_ms={:.2f}",
          conn_id_, create.request.schema_name, create.request.table_name,
          create.request.columns.size(), elapsed_ms());
      return QueryResult{.command_tag = "CREATE TABLE"};
    }

    case BoundStmtKind::DROP_TABLE: {
      const auto& drop = static_cast<const BoundDropTable&>(bound);
      if (Status st = catalog->DropTable(drop.schema_name, drop.table_name,
                                         drop.if_exists);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_table conn_id={} schema={} table={} if_exists={} "
          "elapsed_ms={:.2f}",
          conn_id_, drop.schema_name, drop.table_name, drop.if_exists,
          elapsed_ms());
      return QueryResult{.command_tag = "DROP TABLE"};
    }

    case BoundStmtKind::CREATE_INDEX: {
      const auto& create_idx = static_cast<const BoundCreateIndex&>(bound);
      auto idx_res = catalog->CreateIndex(create_idx.request, txn_mgr);
      if (!idx_res.ok()) {
        return idx_res.status();
      }
      spdlog::info(
          "ddl_create_index conn_id={} schema={} index={} table={} unique={} "
          "elapsed_ms={:.2f}",
          conn_id_, create_idx.request.schema_name,
          create_idx.request.index_name, create_idx.request.table_name,
          create_idx.request.is_unique, elapsed_ms());
      return QueryResult{.command_tag = "CREATE INDEX"};
    }

    case BoundStmtKind::DROP_INDEX: {
      const auto& drop_idx = static_cast<const BoundDropIndex&>(bound);
      if (Status st = catalog->DropIndex(
              drop_idx.schema_name, drop_idx.index_name, drop_idx.if_exists);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_index conn_id={} schema={} index={} if_exists={} "
          "elapsed_ms={:.2f}",
          conn_id_, drop_idx.schema_name, drop_idx.index_name,
          drop_idx.if_exists, elapsed_ms());
      return QueryResult{.command_tag = "DROP INDEX"};
    }

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session::ExecuteDdl encountered non-DDL statement");
  }
}

Result<QueryResult> Session::ExecuteAnalyze(const ast::Statement& stmt) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  const auto t0 = std::chrono::steady_clock::now();

  auto bound_res = Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  if (bound_res.value()->kind != BoundStmtKind::ANALYZE) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteAnalyze expected BoundAnalyze");
  }

  const auto& bound = static_cast<const BoundAnalyze&>(*bound_res.value());
  std::vector<std::shared_ptr<const TableCatalogEntry>> targets;
  if (bound.table.has_value()) {
    targets.push_back(*bound.table);
  } else {
    targets = catalog->ListTables();
  }

  // Pin a read-only REPEATABLE_READ snapshot in `TxnManager::ActiveTxnRegistry`
  // so `OldestActiveReadTs()` stays `<= txn->read_ts()` throughout the scan
  // across one or all tables, preventing concurrent `MvccGc` / `VACUUM` from
  // reclaiming versions visible to `ANALYZE`. Read-only `Commit()` fast-paths
  // without acquiring `commit_mutex_` or touching WAL.
  std::unique_ptr<Transaction> txn =
      txn_mgr->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_ONLY);
  if (!txn) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteAnalyze failed to begin transaction");
  }
  last_txn_id_ = txn->txn_id();

  uint64_t total_rows = 0;
  size_t analyzed_tables = 0;

  for (const auto& table : targets) {
    if (!table) {
      continue;
    }

    auto stats_res = AnalyzeSingleTable(*txn, *table);
    if (!stats_res.ok()) {
      txn_mgr->Abort(txn.get());
      return stats_res.status();
    }

    total_rows += stats_res.value().row_count;
    ++analyzed_tables;

    if (Status st = catalog->UpdateTableStats(stats_res.value()); !st.ok()) {
      txn_mgr->Abort(txn.get());
      return st;
    }
  }

  if (Status commit_st = txn_mgr->Commit(txn.get()); !commit_st.ok()) {
    txn_mgr->Abort(txn.get());
    return commit_st;
  }

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - t0)
          .count();
  spdlog::info(
      "analyze_complete conn_id={} tables={} total_rows={} elapsed_ms={:.2f}",
      conn_id_, analyzed_tables, total_rows, elapsed_ms);

  return QueryResult{.command_tag = "ANALYZE"};
}

Result<QueryResult> Session::ExecuteExplain(
    const ast::Statement& stmt, Transaction* active_txn,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();

  auto bound_res =
      (param_type_hints != nullptr)
          ? Binder::BindWithParams(stmt, *catalog, *param_type_hints, nullptr)
          : Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  if (bound_res.value()->kind != BoundStmtKind::EXPLAIN) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteExplain expected BoundExplain");
  }

  const auto& explain = static_cast<const BoundExplain&>(*bound_res.value());
  if (explain.inner == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteExplain missing inner statement");
  }

  auto physical_res = BuildPhysicalPlan(*explain.inner, catalog);
  if (!physical_res.ok()) {
    return physical_res.status();
  }
  const PhysicalPlanNode& physical_plan = *physical_res.value();

  if (!explain.analyze) {
    return FormatExplainQueryResult(Planner::FormatExplain(physical_plan));
  }

  // `EXPLAIN ANALYZE`: execute the inner plan with per-operator telemetry inside
  // the active explicit transaction (leaving it open for subsequent COMMIT or
  // ROLLBACK) or inside a dedicated auto-commit transaction (committing DML
  // changes immediately upon completion, matching PostgreSQL). Because
  // `EXPLAIN ANALYZE` actually consumes the MVCC snapshot, it marks
  // `query_executed_` (unlike plain `EXPLAIN`, which only formats the plan).
  Transaction* run_txn = active_txn;
  std::unique_ptr<Transaction> owned_txn;
  if (run_txn == nullptr) {
    owned_txn = txn_mgr->Begin(session_default_txn_chars_.isolation_level,
                               session_default_txn_chars_.access_mode);
    if (!owned_txn) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session::ExecuteExplain failed to begin transaction");
    }
    last_txn_id_ = owned_txn->txn_id();
    run_txn = owned_txn.get();
  } else {
    run_txn->MarkQueryExecuted();
    // Refresh statement snapshot `read_ts_` if `READ_COMMITTED`.
    txn_mgr->BeginStatement(run_txn);
  }

  double elapsed_ms = 0.0;
  auto exec_res = ExecutePhysicalPlanInTxn(
      physical_plan, run_txn, catalog, /*collect_telemetry=*/true, exec_ctx,
      &elapsed_ms);
  if (!exec_res.ok()) {
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return exec_res.status();
  }

  if (owned_txn) {
    if (Status commit_st = txn_mgr->Commit(owned_txn.get()); !commit_st.ok()) {
      txn_mgr->Abort(owned_txn.get());
      return commit_st;
    }
  }

  const std::string plan_text = Planner::FormatExplain(
      physical_plan, &exec_res.value()->telemetry(), elapsed_ms);
  return FormatExplainQueryResult(plan_text);
}

Result<QueryResult> Session::ExecutePlanInTxn(
    const ast::Statement& stmt, Transaction* txn,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx) {
  Catalog* catalog = db_->catalog();

  auto bound_res =
      (param_type_hints != nullptr)
          ? Binder::BindWithParams(stmt, *catalog, *param_type_hints, nullptr)
          : Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  const BoundStatement& bound = *bound_res.value();

  auto physical_res = BuildPhysicalPlan(bound, catalog);
  if (!physical_res.ok()) {
    return physical_res.status();
  }
  const PhysicalPlanNode& physical_plan = *physical_res.value();

  auto exec_res = ExecutePhysicalPlanInTxn(
      physical_plan, txn, catalog, /*collect_telemetry=*/false, exec_ctx,
      nullptr);
  if (!exec_res.ok()) {
    return exec_res.status();
  }
  std::unique_ptr<PipelineExecutor> exec = std::move(exec_res).value();

  QueryResult result;
  if (physical_plan.kind == PhysicalPlanKind::INSERT) {
    const uint64_t affected = exec->rows_affected();
    result.command_tag = fmt::format("INSERT 0 {}", affected);
    result.rows_affected = affected;
    return result;
  }

  if (physical_plan.kind == PhysicalPlanKind::UPDATE) {
    const uint64_t affected = exec->rows_affected();
    result.command_tag = fmt::format("UPDATE {}", affected);
    result.rows_affected = affected;
    return result;
  }

  if (physical_plan.kind == PhysicalPlanKind::DELETE) {
    const uint64_t affected = exec->rows_affected();
    result.command_tag = fmt::format("DELETE {}", affected);
    result.rows_affected = affected;
    return result;
  }

  result.columns = physical_plan.schema;
  result.rows = exec->TakeResultRows();
  result.command_tag = fmt::format("SELECT {}", result.rows.size());
  return result;
}

}  // namespace rocksql
