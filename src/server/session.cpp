// =============================================================================
// server/session.cpp — Per-Session SQL Execution & Transaction State Machine
// =============================================================================

#include "server/session.hpp"

#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "execution/operator.hpp"
#include "execution/pipeline.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "txn/txn.hpp"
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
}

Result<std::vector<QueryResult>> Session::Execute(std::string_view sql) {
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::Execute called on uninitialized Database");
  }

  auto parsed_res = Parser::Parse(sql);
  if (!parsed_res.ok()) {
    // PostgreSQL aborts an active transaction block even on syntax (`42601`),
    // unsupported-feature (`0A000`), or parse-time numeric overflow (`22003`)
    // failures.
    if (txn_state_ == TxnState::IN_TXN) {
      txn_state_ = TxnState::FAILED_TXN;
    } else if (txn_state_ == TxnState::FAILED_TXN &&
               (parsed_res.status().sql_state() ==
                    SqlState::FEATURE_NOT_SUPPORTED ||
                parsed_res.status().sql_state() ==
                    SqlState::NUMERIC_OUT_OF_RANGE)) {
      // Valid PostgreSQL SQL that RockSQL rejects at parse time with `0A000`
      // or `22003` would be ignored with `25P02` in an already-failed
      // transaction block.
      return Status::Error(
          SqlState::IN_FAILED_SQL_TRANSACTION,
          "current transaction is aborted, commands ignored until end of "
          "transaction block");
    }
    return parsed_res.status();
  }

  const auto& stmts = parsed_res.value();
  std::vector<QueryResult> results;
  results.reserve(stmts.size());

  for (const auto& stmt : stmts) {
    if (stmt == nullptr) {
      if (txn_state_ == TxnState::IN_TXN) {
        txn_state_ = TxnState::FAILED_TXN;
      }
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session::Execute encountered null parsed statement");
    }

    auto stmt_res = ExecuteStatement(*stmt);
    if (!stmt_res.ok()) {
      return stmt_res.status();
    }
    results.push_back(std::move(stmt_res).value());
  }

  return results;
}

Result<QueryResult> Session::ExecuteStatement(const ast::Statement& stmt) {
  switch (txn_state_) {
    case TxnState::FAILED_TXN:
      return ExecuteInFailedTxnState(stmt);
    case TxnState::IN_TXN:
      return ExecuteInActiveTxnState(stmt);
    case TxnState::IDLE:
      return ExecuteInIdleState(stmt);
  }
  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Session encountered unknown transaction state");
}

Result<QueryResult> Session::ExecuteInFailedTxnState(
    const ast::Statement& stmt) {
  // In PostgreSQL's `TBLOCK_ABORT` state, both `ROLLBACK` and `COMMIT` clean up
  // the aborted transaction block, restore `IDLE` ('I'), and return `"ROLLBACK"`.
  if (stmt.kind == ast::StmtKind::ROLLBACK ||
      stmt.kind == ast::StmtKind::COMMIT) {
    AbortAndResetExplicitTxn();
    return QueryResult{.command_tag = "ROLLBACK"};
  }

  return Status::Error(
      SqlState::IN_FAILED_SQL_TRANSACTION,
      "current transaction is aborted, commands ignored until end of "
      "transaction block");
}

Result<QueryResult> Session::ExecuteInIdleState(const ast::Statement& stmt) {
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
    return QueryResult{.command_tag = "COMMIT"};
  }

  if (stmt.kind == ast::StmtKind::ROLLBACK) {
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
  // `EXPLAIN` (Bind -> Optimize -> Physical Plan Formatting Only)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::EXPLAIN) {
    auto schema_lock = catalog->AcquireSchemaSharedLock();
    return ExecuteExplain(stmt);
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

  auto exec_res = ExecutePlanInTxn(stmt, txn.get());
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
    const ast::Statement& stmt) {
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
    // ends the transaction block and restores `'I'` (`IDLE`).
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
    return QueryResult{.command_tag = "COMMIT"};
  }

  // ---------------------------------------------------------------------------
  // Disallowed Inside Explicit Transaction: DDL & `VACUUM`
  // ---------------------------------------------------------------------------
  // Reject immediately without trying to acquire exclusive `schema_lock_` while
  // holding shared `txn_schema_lock_` — preventing self-deadlock on
  // `std::shared_mutex`. Transitions the block to `FAILED_TXN` (`'E'`).
  if (IsDdlStmt(stmt.kind) || stmt.kind == ast::StmtKind::VACUUM) {
    txn_state_ = TxnState::FAILED_TXN;
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        std::string(StmtBlockRejectionName(stmt.kind)) +
            " cannot run inside a transaction block");
  }

  // ---------------------------------------------------------------------------
  // `EXPLAIN` Inside `IN_TXN` (Reuses Held `txn_schema_lock_`)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::EXPLAIN) {
    auto explain_res = ExecuteExplain(stmt);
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

  auto exec_res = ExecutePlanInTxn(stmt, active_txn_.get());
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

Result<QueryResult> Session::ExecuteExplain(const ast::Statement& stmt) const {
  const Catalog* catalog = db_->catalog();

  auto bound_res = Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  if (bound_res.value()->kind != BoundStmtKind::EXPLAIN) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteExplain expected BoundExplain");
  }

  const auto& explain = static_cast<const BoundExplain&>(*bound_res.value());
  if (explain.analyze) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "feature not supported: EXPLAIN ANALYZE execution not yet implemented");
  }
  if (explain.inner == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteExplain missing inner statement");
  }

  auto logical_res = Planner::CreateLogicalPlan(*explain.inner);
  if (!logical_res.ok()) {
    return logical_res.status();
  }

  std::unique_ptr<LogicalPlanNode> optimized =
      Planner::OptimizeLogicalPlan(std::move(logical_res).value());

  auto physical_res = Planner::CreatePhysicalPlan(*optimized);
  if (!physical_res.ok()) {
    return physical_res.status();
  }

  const std::string plan_text = Planner::FormatExplain(*physical_res.value());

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

Result<QueryResult> Session::ExecutePlanInTxn(const ast::Statement& stmt,
                                              Transaction* txn) {
  Catalog* catalog = db_->catalog();

  auto bound_res = Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  const BoundStatement& bound = *bound_res.value();

  auto logical_res = Planner::CreateLogicalPlan(bound);
  if (!logical_res.ok()) {
    return logical_res.status();
  }

  std::unique_ptr<LogicalPlanNode> optimized =
      Planner::OptimizeLogicalPlan(std::move(logical_res).value());

  auto physical_res = Planner::CreatePhysicalPlan(*optimized);
  if (!physical_res.ok()) {
    return physical_res.status();
  }
  const PhysicalPlanNode& physical_plan = *physical_res.value();

  auto pipeline_res = PipelineBuilder::Build(physical_plan, txn, catalog);
  if (!pipeline_res.ok()) {
    return pipeline_res.status();
  }
  std::unique_ptr<Pipeline> pipeline = std::move(pipeline_res).value();

  if (Status exec_st = pipeline->Execute(); !exec_st.ok()) {
    txn->RollbackStatement();
    return exec_st;
  }

  // Promote buffered `stmt_write_set_` writes into `txn_write_set_` so
  // subsequent statements in an explicit transaction observe their own writes
  // while leaving `txn` open until `COMMIT` / `ROLLBACK`.
  txn->CommitStatement();

  QueryResult result;
  if (physical_plan.kind == PhysicalPlanKind::INSERT) {
    const auto* insert_sink =
        static_cast<const PhysicalInsert*>(pipeline->sink());
    const uint64_t affected = insert_sink->rows_inserted();
    result.command_tag = "INSERT 0 " + std::to_string(affected);
    result.rows_affected = affected;
    return result;
  }

  if (physical_plan.kind == PhysicalPlanKind::UPDATE) {
    const auto* update_sink =
        static_cast<const PhysicalUpdate*>(pipeline->sink());
    const uint64_t affected = update_sink->rows_updated();
    result.command_tag = "UPDATE " + std::to_string(affected);
    result.rows_affected = affected;
    return result;
  }

  if (physical_plan.kind == PhysicalPlanKind::DELETE) {
    const auto* delete_sink =
        static_cast<const PhysicalDelete*>(pipeline->sink());
    const uint64_t affected = delete_sink->rows_deleted();
    result.command_tag = "DELETE " + std::to_string(affected);
    result.rows_affected = affected;
    return result;
  }

  auto* result_sink = static_cast<QueryResultSink*>(pipeline->sink());
  result.columns = physical_plan.schema;
  result.rows = result_sink->TakeRows();
  result.command_tag = "SELECT " + std::to_string(result.rows.size());
  return result;
}

}  // namespace rocksql
