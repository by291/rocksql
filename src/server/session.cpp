// =============================================================================
// server/session.cpp — Per-Session SQL Execution & Transaction State Machine
// =============================================================================

#include "server/session.hpp"

#include <algorithm>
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

bool IsTxnEndStmt(ast::StmtKind kind) noexcept {
  return kind == ast::StmtKind::COMMIT || kind == ast::StmtKind::ROLLBACK;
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

Status ValidateWireFormatCodes(const std::vector<int16_t>& formats,
                               size_t expected_count,
                               std::string_view kind_name) {
  // PG v3 format code rules:
  //   - 0 entries: default text (0) for all items
  //   - 1 entry:   broadcast format code to all items
  //   - N entries: 1:1 per item
  if (formats.size() > 1 && formats.size() != expected_count) {
    return Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "bind message has " + std::to_string(formats.size()) + " " +
            std::string(kind_name) + " format codes but expected " +
            std::to_string(expected_count));
  }

  for (int16_t fmt : formats) {
    if (fmt == 1) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "binary " + std::string(kind_name) + " format is not supported");
    }
    if (fmt != 0) {
      return Status::Error(
          SqlState::PROTOCOL_VIOLATION,
          "unsupported " + std::string(kind_name) +
              " format code: " + std::to_string(fmt));
    }
  }

  return Status::Ok();
}

}  // namespace

Session::Session(Database* db) : db_(db) {}

Session::~Session() {
  // Always abort & destroy `active_txn_` BEFORE unlocking `txn_schema_lock_`
  // so no concurrent DDL (`DROP TABLE` / `CREATE INDEX`) can acquire exclusive
  // `schema_lock_` while an uncommitted `Transaction` still lives or reads.
  AbortAndResetExplicitTxn();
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

void Session::OnProtocolError() noexcept {
  if (txn_state_ == TxnState::IN_TXN) {
    txn_state_ = TxnState::FAILED_TXN;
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

void Session::AbortAndResetExplicitTxn() {
  if (active_txn_) {
    if (db_ != nullptr && db_->txn_manager() != nullptr) {
      db_->txn_manager()->Abort(active_txn_.get());
    }
    active_txn_.reset();
  }

  if (txn_schema_lock_.owns_lock()) {
    txn_schema_lock_.unlock();
  }

  txn_state_ = TxnState::IDLE;
  portals_.clear();
}

Result<std::vector<QueryResult>> Session::Execute(std::string_view sql) {
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::Execute called on uninitialized Database");
  }

  auto parsed_res = Parser::Parse(sql);
  if (!parsed_res.ok()) {
    return HandleParseError(parsed_res.status());
  }

  const auto& stmts = parsed_res.value();
  std::vector<QueryResult> results;
  results.reserve(stmts.size());

  for (const auto& stmt : stmts) {
    if (stmt == nullptr) {
      return FailInTxn(Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session::Execute encountered null parsed statement"));
    }

    auto stmt_res = ExecuteStatement(*stmt);
    if (!stmt_res.ok()) {
      return stmt_res.status();
    }
    results.push_back(std::move(stmt_res).value());
  }

  return results;
}

Status Session::Parse(const std::string& stmt_name, std::string_view sql,
                      const std::vector<uint32_t>& param_oids) {
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::Parse called on uninitialized Database");
  }

  auto parsed_res = Parser::Parse(sql);
  if (!parsed_res.ok()) {
    Status err = HandleParseError(parsed_res.status());
    // Do not clobber a previously active unnamed statement when `25P02`
    // rejects a command in an already-aborted transaction block.
    if (stmt_name.empty() &&
        err.sql_state() != SqlState::IN_FAILED_SQL_TRANSACTION) {
      prepared_statements_.erase("");
    }
    return err;
  }

  const auto& stmts = parsed_res.value();
  if (stmts.size() > 1) {
    if (stmt_name.empty() && txn_state_ != TxnState::FAILED_TXN) {
      prepared_statements_.erase("");
    }
    return FailInTxn(Status::Error(
        SqlState::SYNTAX_ERROR,
        "cannot insert multiple commands into a prepared statement"));
  }

  if (txn_state_ == TxnState::FAILED_TXN && !stmts.empty() &&
      stmts[0] != nullptr && !IsTxnEndStmt(stmts[0]->kind)) {
    return Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block");
  }

  // Unnamed prepared statement is replaced even if subsequent binding fails,
  // deferred until after the `FAILED_TXN` guard so `25P02` cannot clobber it.
  if (stmt_name.empty()) {
    prepared_statements_.erase("");
  }

  // Named statements cannot be silently overwritten without Close ('C').
  if (!stmt_name.empty() && prepared_statements_.contains(stmt_name)) {
    return FailInTxn(Status::Error(
        SqlState::DUPLICATE_PREPARED_STATEMENT,
        "prepared statement \"" + stmt_name + "\" already exists"));
  }

  std::vector<LogicalType> param_hints;
  param_hints.reserve(param_oids.size());
  for (size_t i = 0; i < param_oids.size(); ++i) {
    const LogicalType t = LogicalType::FromPgOid(param_oids[i]);
    if (t.id == TypeId::INVALID) {
      return FailInTxn(Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "unsupported PostgreSQL parameter type OID " +
              std::to_string(param_oids[i]) + " for parameter $" +
              std::to_string(i + 1)));
    }
    param_hints.push_back(t);
  }

  PreparedStatement entry;
  entry.sql = std::string(sql);
  entry.param_oids = param_oids;

  if (stmts.empty()) {
    for (size_t i = 0; i < param_hints.size(); ++i) {
      if (param_hints[i].id == TypeId::SQL_NULL) {
        return FailInTxn(Status::Error(
            SqlState::INDETERMINATE_DATATYPE,
            "could not determine data type of parameter $" +
                std::to_string(i + 1)));
      }
    }
    entry.param_types = std::move(param_hints);
    entry.is_empty = true;
    prepared_statements_.insert_or_assign(stmt_name, std::move(entry));
    return Status::Ok();
  }

  if (stmts[0] == nullptr) {
    return FailInTxn(Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::Parse encountered null parsed statement"));
  }

  // Acquire shared `schema_lock_` only when IDLE; inside IN_TXN (or FAILED_TXN)
  // `txn_schema_lock_` is already held and std::shared_mutex is non-reentrant.
  Catalog* catalog = db_->catalog();
  std::shared_lock<std::shared_mutex> parse_schema_lock;
  if (!txn_schema_lock_.owns_lock()) {
    parse_schema_lock = catalog->AcquireSchemaSharedLock();
  }

  std::vector<LogicalType> resolved_params;
  auto bound_res = Binder::BindWithParams(*stmts[0], *catalog, param_hints,
                                          &resolved_params);
  if (!bound_res.ok()) {
    return FailInTxn(bound_res.status());
  }

  const BoundStatement& bound = *bound_res.value();
  entry.param_types = std::move(resolved_params);
  entry.is_txn_end = IsTxnEndStmt(stmts[0]->kind);

  if (bound.kind == BoundStmtKind::SELECT) {
    auto logical_res = Planner::CreateLogicalPlan(bound);
    if (!logical_res.ok()) {
      return FailInTxn(logical_res.status());
    }
    entry.columns = logical_res.value()->schema;
    entry.returns_rows = true;
  } else if (bound.kind == BoundStmtKind::EXPLAIN) {
    entry.columns = {ColumnSchema{"QUERY PLAN", LogicalType{TypeId::TEXT}}};
    entry.returns_rows = true;
  }

  prepared_statements_.insert_or_assign(stmt_name, std::move(entry));
  return Status::Ok();
}

Status Session::Bind(
    const std::string& portal_name, const std::string& stmt_name,
    const std::vector<int16_t>& param_formats,
    const std::vector<std::optional<std::string>>& param_values,
    const std::vector<int16_t>& result_formats) {
  if (db_ == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::Bind called on uninitialized Database");
  }

  const auto stmt_it = prepared_statements_.find(stmt_name);
  if (stmt_it == prepared_statements_.end()) {
    if (portal_name.empty() && txn_state_ != TxnState::FAILED_TXN) {
      portals_.erase("");
    }
    return FailInTxn(Status::Error(
        SqlState::INVALID_SQL_STATEMENT_NAME,
        "prepared statement \"" + stmt_name + "\" does not exist"));
  }
  const PreparedStatement& stmt = stmt_it->second;

  if (txn_state_ == TxnState::FAILED_TXN && !stmt.is_empty &&
      !stmt.is_txn_end) {
    return Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block");
  }

  // Defer clearing any active unnamed portal until after the `FAILED_TXN`
  // guard so `25P02` errors cannot clobber it.
  if (portal_name.empty()) {
    portals_.erase("");
  }

  if (param_values.size() != stmt.param_types.size()) {
    return FailInTxn(Status::Error(
        SqlState::PROTOCOL_VIOLATION,
        "bind message supplies " + std::to_string(param_values.size()) +
            " parameters, but prepared statement \"" + stmt_name +
            "\" requires " + std::to_string(stmt.param_types.size())));
  }

  if (Status st = ValidateWireFormatCodes(param_formats, param_values.size(),
                                          "parameter");
      !st.ok()) {
    return FailInTxn(std::move(st));
  }

  if (Status st = ValidateWireFormatCodes(result_formats, stmt.columns.size(),
                                          "result");
      !st.ok()) {
    return FailInTxn(std::move(st));
  }

  std::vector<Value> bound_params;
  bound_params.reserve(param_values.size());
  for (size_t i = 0; i < param_values.size(); ++i) {
    if (!param_values[i].has_value()) {
      bound_params.push_back(Value::Null(stmt.param_types[i]));
      continue;
    }

    auto parsed_val =
        Value::ParseFromText(stmt.param_types[i], *param_values[i]);
    if (!parsed_val.ok()) {
      return FailInTxn(parsed_val.status());
    }
    bound_params.push_back(std::move(parsed_val).value());
  }

  // Snapshot SQL and type metadata onto the portal so closing `stmt_name`
  // after Bind cannot invalidate an already-bound portal.
  Portal portal;
  portal.stmt_name = stmt_name;
  portal.sql = stmt.sql;
  portal.param_types = stmt.param_types;
  portal.columns = stmt.columns;
  portal.bound_params = std::move(bound_params);
  portal.is_empty = stmt.is_empty;
  portal.returns_rows = stmt.returns_rows;
  portal.is_txn_end = stmt.is_txn_end;

  portals_.insert_or_assign(portal_name, std::move(portal));
  return Status::Ok();
}

Result<StatementDescription> Session::DescribeStatement(
    const std::string& stmt_name) {
  const auto it = prepared_statements_.find(stmt_name);
  if (it == prepared_statements_.end()) {
    return FailInTxn(Status::Error(
        SqlState::INVALID_SQL_STATEMENT_NAME,
        "prepared statement \"" + stmt_name + "\" does not exist"));
  }

  StatementDescription desc;
  desc.param_types = it->second.param_types;
  desc.columns = it->second.columns;
  desc.returns_rows = it->second.returns_rows;
  return desc;
}

Result<StatementDescription> Session::DescribePortal(
    const std::string& portal_name) {
  const auto it = portals_.find(portal_name);
  if (it == portals_.end()) {
    return FailInTxn(Status::Error(
        SqlState::INVALID_CURSOR_NAME,
        "cursor \"" + portal_name + "\" does not exist"));
  }

  StatementDescription desc;
  desc.columns = it->second.columns;
  desc.returns_rows = it->second.returns_rows;
  return desc;
}

Result<PortalExecuteResult> Session::ExecutePortal(
    const std::string& portal_name, uint32_t max_rows) {
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::ExecutePortal called on uninitialized Database");
  }

  const auto it = portals_.find(portal_name);
  if (it == portals_.end()) {
    return FailInTxn(Status::Error(
        SqlState::INVALID_CURSOR_NAME,
        "cursor \"" + portal_name + "\" does not exist"));
  }
  Portal& portal = it->second;

  if (portal.is_empty) {
    portal.executed = true;
    return PortalExecuteResult{.empty_query = true};
  }

  if (txn_state_ == TxnState::FAILED_TXN && !portal.is_txn_end) {
    return Status::Error(
        SqlState::IN_FAILED_SQL_TRANSACTION,
        "current transaction is aborted, commands ignored until end of "
        "transaction block");
  }

  if (!portal.executed) {
    // Re-parse and re-bind from `portal.sql` under `schema_lock_` on first
    // execution so any concurrent DDL (e.g. `DROP TABLE`) between `Parse` and
    // `Execute` fails cleanly with `42P01` and never touches stale catalog
    // pointers. Copy metadata locally because `COMMIT`/`ROLLBACK` clears
    // `portals_`, destroying `portal`.
    const std::string sql = portal.sql;
    const std::vector<LogicalType> param_types = portal.param_types;
    const std::vector<Value> bound_params = portal.bound_params;
    const bool is_txn_end = portal.is_txn_end;

    auto parsed_res = Parser::Parse(sql);
    if (!parsed_res.ok()) {
      return FailInTxn(parsed_res.status());
    }
    const auto& stmts = parsed_res.value();
    if (stmts.empty()) {
      portal.executed = true;
      return PortalExecuteResult{.empty_query = true};
    }
    if (stmts.size() > 1 || stmts[0] == nullptr) {
      return FailInTxn(Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session::ExecutePortal encountered invalid prepared statement AST"));
    }

    ExecContext exec_ctx;
    exec_ctx.params = &bound_params;

    auto exec_res = ExecuteStatement(*stmts[0], &param_types, &exec_ctx);
    if (!exec_res.ok()) {
      return exec_res.status();
    }

    if (is_txn_end) {
      // `COMMIT` / `ROLLBACK` cleared `portals_`, including this entry.
      PortalExecuteResult out;
      out.command_tag = std::move(exec_res.value().command_tag);
      out.suspended = false;
      return out;
    }

    portal.materialized_result = std::move(exec_res).value();
    portal.executed = true;
    portal.row_cursor = 0;
  }

  const auto& all_rows = portal.materialized_result.rows;
  const size_t total = all_rows.size();
  const size_t start = std::min(portal.row_cursor, total);
  const size_t remaining = total - start;
  const size_t count =
      (max_rows == 0) ? remaining : std::min<size_t>(max_rows, remaining);
  const size_t end = start + count;

  PortalExecuteResult out;
  out.columns = portal.materialized_result.columns;
  out.rows.reserve(count);
  for (size_t i = start; i < end; ++i) {
    out.rows.push_back(all_rows[i]);
  }

  portal.row_cursor = end;
  out.suspended = (portal.row_cursor < total);
  if (!out.suspended) {
    out.command_tag = portal.materialized_result.command_tag;
  }

  return out;
}

Status Session::CloseStatement(const std::string& stmt_name) {
  prepared_statements_.erase(stmt_name);
  return Status::Ok();
}

Status Session::ClosePortal(const std::string& portal_name) {
  portals_.erase(portal_name);
  return Status::Ok();
}

void Session::Sync() {
  // Auto-commit transactions already complete per statement in `ExecutePortal`,
  // while explicit transactions, prepared statements, and suspended portals
  // persist across `Sync` per PG v3 semantics.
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
  // In PostgreSQL's `TBLOCK_ABORT` state, both `ROLLBACK` and `COMMIT` clean up
  // the aborted transaction block, clear open portals, restore `IDLE` ('I'),
  // and return `"ROLLBACK"`.
  if (IsTxnEndStmt(stmt.kind)) {
    AbortAndResetExplicitTxn();
    return QueryResult{.command_tag = "ROLLBACK"};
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

    // Pin shared `schema_lock_` BEFORE creating `active_txn_` so DDL can never
    // run mid-transaction, while concurrent explicit transactions share the lock.
    std::shared_lock<std::shared_mutex> schema_lock =
        catalog->AcquireSchemaSharedLock();
    std::unique_ptr<Transaction> txn =
        txn_mgr->Begin(begin_stmt.isolation_level);
    if (!txn) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session::Execute failed to begin transaction");
    }

    txn_schema_lock_ = std::move(schema_lock);
    active_txn_ = std::move(txn);
    txn_state_ = TxnState::IN_TXN;
    return QueryResult{.command_tag = "BEGIN"};
  }

  if (stmt.kind == ast::StmtKind::COMMIT) {
    portals_.clear();
    return QueryResult{.command_tag = "COMMIT"};
  }

  if (stmt.kind == ast::StmtKind::ROLLBACK) {
    portals_.clear();
    return QueryResult{.command_tag = "ROLLBACK"};
  }

  // ---------------------------------------------------------------------------
  // DDL (`CREATE/DROP TABLE`, `CREATE/DROP INDEX`)
  // ---------------------------------------------------------------------------
  if (IsDdlStmt(stmt.kind)) {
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
    auto schema_lock = catalog->AcquireSchemaSharedLock();
    return ExecuteExplain(stmt, /*active_txn=*/nullptr, param_type_hints,
                          exec_ctx);
  }

  // ---------------------------------------------------------------------------
  // Auto-Commit DML / `SELECT`
  // ---------------------------------------------------------------------------
  // Hold `schema_lock_` SHARED across the full bind -> optimize -> plan ->
  // execute -> commit cycle so concurrent DML/SELECT sessions execute in
  // parallel while DDL serializes cleanly around them.
  auto schema_lock = catalog->AcquireSchemaSharedLock();

  std::unique_ptr<Transaction> txn =
      txn_mgr->Begin(IsolationLevel::REPEATABLE_READ);
  if (!txn) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::Execute failed to begin transaction");
  }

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
    AbortAndResetExplicitTxn();
    return QueryResult{.command_tag = "ROLLBACK"};
  }

  if (stmt.kind == ast::StmtKind::COMMIT) {
    if (!active_txn_) {
      AbortAndResetExplicitTxn();
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session missing active transaction on COMMIT");
    }

    // Attempt MVCC commit BEFORE releasing `txn_schema_lock_`. Regardless of
    // whether Commit succeeds or fails (e.g. `40001` / `23505`), PostgreSQL
    // ends the transaction block, clears open portals, and restores `'I'`.
    Status commit_st = txn_mgr->Commit(active_txn_.get());
    if (!commit_st.ok()) {
      AbortAndResetExplicitTxn();
      return commit_st;
    }

    active_txn_.reset();
    if (txn_schema_lock_.owns_lock()) {
      txn_schema_lock_.unlock();
    }
    txn_state_ = TxnState::IDLE;
    portals_.clear();
    return QueryResult{.command_tag = "COMMIT"};
  }

  // ---------------------------------------------------------------------------
  // Disallowed Inside Explicit Transaction: DDL, `VACUUM` & `ANALYZE`
  // ---------------------------------------------------------------------------
  // Reject immediately without trying to acquire exclusive `schema_lock_` while
  // holding shared `txn_schema_lock_` — preventing self-deadlock on
  // `std::shared_mutex` and disallowing non-transactional maintenance inside a
  // transaction block. Transitions the block to `FAILED_TXN` (`'E'`).
  if (IsDdlStmt(stmt.kind) || stmt.kind == ast::StmtKind::VACUUM ||
      stmt.kind == ast::StmtKind::ANALYZE) {
    txn_state_ = TxnState::FAILED_TXN;
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        std::string(StmtBlockRejectionName(stmt.kind)) +
            " cannot run inside a transaction block");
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
      return QueryResult{.command_tag = "CREATE TABLE"};
    }

    case BoundStmtKind::DROP_TABLE: {
      const auto& drop = static_cast<const BoundDropTable&>(bound);
      if (Status st = catalog->DropTable(drop.schema_name, drop.table_name,
                                         drop.if_exists);
          !st.ok()) {
        return st;
      }
      return QueryResult{.command_tag = "DROP TABLE"};
    }

    case BoundStmtKind::CREATE_INDEX: {
      const auto& create_idx = static_cast<const BoundCreateIndex&>(bound);
      auto idx_res = catalog->CreateIndex(create_idx.request, txn_mgr);
      if (!idx_res.ok()) {
        return idx_res.status();
      }
      return QueryResult{.command_tag = "CREATE INDEX"};
    }

    case BoundStmtKind::DROP_INDEX: {
      const auto& drop_idx = static_cast<const BoundDropIndex&>(bound);
      if (Status st = catalog->DropIndex(
              drop_idx.schema_name, drop_idx.index_name, drop_idx.if_exists);
          !st.ok()) {
        return st;
      }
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
      txn_mgr->Begin(IsolationLevel::REPEATABLE_READ);
  if (!txn) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteAnalyze failed to begin transaction");
  }

  for (const auto& table : targets) {
    if (!table) {
      continue;
    }

    auto stats_res = AnalyzeSingleTable(*txn, *table);
    if (!stats_res.ok()) {
      txn_mgr->Abort(txn.get());
      return stats_res.status();
    }

    if (Status st = catalog->UpdateTableStats(stats_res.value()); !st.ok()) {
      txn_mgr->Abort(txn.get());
      return st;
    }
  }

  if (Status commit_st = txn_mgr->Commit(txn.get()); !commit_st.ok()) {
    txn_mgr->Abort(txn.get());
    return commit_st;
  }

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
  // changes immediately upon completion, matching PostgreSQL).
  Transaction* run_txn = active_txn;
  std::unique_ptr<Transaction> owned_txn;
  if (run_txn == nullptr) {
    owned_txn = txn_mgr->Begin(IsolationLevel::REPEATABLE_READ);
    if (!owned_txn) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session::ExecuteExplain failed to begin transaction");
    }
    run_txn = owned_txn.get();
  } else {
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
    result.command_tag = "INSERT 0 " + std::to_string(affected);
    result.rows_affected = affected;
    return result;
  }

  if (physical_plan.kind == PhysicalPlanKind::UPDATE) {
    const uint64_t affected = exec->rows_affected();
    result.command_tag = "UPDATE " + std::to_string(affected);
    result.rows_affected = affected;
    return result;
  }

  if (physical_plan.kind == PhysicalPlanKind::DELETE) {
    const uint64_t affected = exec->rows_affected();
    result.command_tag = "DELETE " + std::to_string(affected);
    result.rows_affected = affected;
    return result;
  }

  result.columns = physical_plan.schema;
  result.rows = exec->TakeResultRows();
  result.command_tag = "SELECT " + std::to_string(result.rows.size());
  return result;
}

}  // namespace rocksql
