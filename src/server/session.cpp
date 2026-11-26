// =============================================================================
// server/session.cpp — Per-Session SQL Execution & Transaction Lifecycle
// =============================================================================

#include "server/session.hpp"

#include <memory>
#include <utility>

#include "binder/binder.hpp"
#include "catalog/catalog.hpp"
#include "execution/operator.hpp"
#include "execution/pipeline.hpp"
#include "parser/parser.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {

Session::Session(Database* db) : db_(db) {}

Result<std::vector<QueryResult>> Session::Execute(std::string_view sql) {
  if (db_ == nullptr || db_->catalog() == nullptr ||
      db_->txn_manager() == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::Execute called on uninitialized Database");
  }

  auto parsed_res = Parser::Parse(sql);
  if (!parsed_res.ok()) {
    return parsed_res.status();
  }

  const auto& stmts = parsed_res.value();
  std::vector<QueryResult> results;
  results.reserve(stmts.size());

  for (const auto& stmt : stmts) {
    if (stmt == nullptr) {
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
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();

  // ---------------------------------------------------------------------------
  // DDL Statements (`CREATE TABLE`, `DROP TABLE`)
  // ---------------------------------------------------------------------------
  // Acquire `schema_lock_` EXCLUSIVELY so no concurrent DML/query transaction
  // reads or writes a table while its catalog definition or keyspace range is
  // being created or dropped. Lock order: `schema_lock_` -> `cache_mu_`.
  if (stmt.kind == ast::StmtKind::CREATE_TABLE ||
      stmt.kind == ast::StmtKind::DROP_TABLE) {
    auto schema_lock = catalog->AcquireSchemaExclusiveLock();

    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }

    const BoundStatement& bound = *bound_res.value();
    if (bound.kind == BoundStmtKind::CREATE_TABLE) {
      const auto& create = static_cast<const BoundCreateTable&>(bound);
      auto tbl_res = catalog->CreateTable(create.request);
      if (!tbl_res.ok()) {
        return tbl_res.status();
      }
      QueryResult res;
      res.command_tag = "CREATE TABLE";
      return res;
    }

    const auto& drop = static_cast<const BoundDropTable&>(bound);
    if (Status st = catalog->DropTable(drop.schema_name, drop.table_name,
                                       drop.if_exists);
        !st.ok()) {
      return st;
    }
    QueryResult res;
    res.command_tag = "DROP TABLE";
    return res;
  }

  // ---------------------------------------------------------------------------
  // DML & Query Statements (`INSERT`, `SELECT`)
  // ---------------------------------------------------------------------------
  // Hold `schema_lock_` SHARED across the full bind -> optimize -> plan ->
  // execute -> commit cycle. Multiple DML/SELECT sessions execute concurrently
  // while DDL remains serialized cleanly around them.
  auto schema_lock = catalog->AcquireSchemaSharedLock();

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

  // M1 executes each DML/SELECT statement in an isolated auto-commit MVCC
  // transaction. Any mid-statement failure rolls back `stmt_write_set_` and
  // aborts the transaction so zero partial rows become visible.
  std::unique_ptr<Transaction> txn =
      txn_mgr->Begin(IsolationLevel::REPEATABLE_READ);
  if (!txn) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::Execute failed to begin transaction");
  }

  auto pipeline_res = PipelineBuilder::Build(physical_plan, txn.get(), catalog);
  if (!pipeline_res.ok()) {
    txn_mgr->Abort(txn.get());
    return pipeline_res.status();
  }
  std::unique_ptr<Pipeline> pipeline = std::move(pipeline_res).value();

  if (Status exec_st = pipeline->Execute(); !exec_st.ok()) {
    txn->RollbackStatement();
    txn_mgr->Abort(txn.get());
    return exec_st;
  }

  txn->CommitStatement();
  if (Status commit_st = txn_mgr->Commit(txn.get()); !commit_st.ok()) {
    txn_mgr->Abort(txn.get());
    return commit_st;
  }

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
