// =============================================================================
// server/session_utility.cpp — Session DDL Bridges, `ANALYZE`, and `EXPLAIN`
// =============================================================================
//
// Bridges `Session` to the standalone `src/ddl/` and `src/execution/stats/`
// subsystems while retaining session-scoped MDL/transaction orchestration:
//   - `Session::ExecuteDdl` / `Session::ExecuteDdlInTxn`: acquires statement
//     MDL, manages implicit autocommit transactions or internal savepoints
//     (`kInternalSp`), constructs a narrow `ddl::DdlContext`, and delegates to
//     `ddl::ExecuteDdlStatement`.
//   - `Session::ExecuteAnalyze`: acquires per-table `SHARE_UPDATE_EXCLUSIVE`
//     MDL for bare `ANALYZE` and delegates each table to
//     `RunTableAnalyzePass` (`src/execution/stats/`).
//   - `Session::ExecuteExplain`: formats physical plans and runs optional
//     `EXPLAIN ANALYZE` telemetry inside the active or auto-commit transaction.
// =============================================================================

#include "server/session.hpp"
#include "server/session_internal.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/status.hpp"
#include "ddl/ddl_context.hpp"
#include "ddl/ddl_executor.hpp"
#include "execution/exec_context.hpp"
#include "execution/stats/stats_analyzer.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/psp_dispatcher.hpp"
#include "parser/ast.hpp"
#include "planner/physical_plan.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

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

QueryResult WrapDdlResult(ddl::DdlResult res) {
  QueryResult qr;
  qr.command_tag = std::move(res.command_tag);
  qr.rows_affected = res.rows_affected;
  return qr;
}

}  // namespace

ddl::DdlContext Session::BuildDdlContext(Transaction* txn,
                                         const ExecContext* exec_ctx) noexcept {
  const SessionGucs& eff = config_.effective();

  ddl::DdlContext ctx;
  ctx.catalog = (db_ != nullptr) ? db_->catalog() : nullptr;
  ctx.txn = txn;
  ctx.base_exec_ctx = exec_ctx;
  ctx.activity = activity_.get();
  ctx.session_registry = (db_ != nullptr) ? db_->session_registry() : nullptr;
  ctx.seq_state = &seq_state_;
  ctx.memory_manager = (db_ != nullptr) ? db_->memory_manager() : nullptr;
  ctx.parallel_executor =
      (db_ != nullptr) ? db_->parallel_executor() : nullptr;
  ctx.olap_gate = (db_ != nullptr) ? db_->olap_gate() : nullptr;
  ctx.spill_dir = (db_ != nullptr) ? std::string_view(db_->spill_dir())
                                   : std::string_view{};
  ctx.lock_timeout_ms = eff.lock_timeout_ms;
  ctx.optimizer_config = &eff.optimizer;
  ctx.enable_aqe = eff.enable_aqe;
  ctx.enable_spill_compression = eff.enable_spill_compression;
  ctx.conn_id = conn_id_;
  ctx.in_explicit_txn = (active_txn_.get() == txn && txn != nullptr);
  return ctx;
}

Result<QueryResult> Session::ExecuteDdl(const ast::Statement& stmt,
                                        const ExecContext* exec_ctx) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();

  // Acquire `AccessExclusiveLock` MDL strictly on the target table/index-name
  // resources under a temporary `owner_id` so DDL on disjoint tables executes
  // concurrently while same-table DML/SELECT/DDL serializes cleanly.
  const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
  ScopedLockOwnerGuard owner_guard(txn_mgr->lock_manager(), owner_id);
  if (Status mdl_st = AcquireStatementMdl(owner_id, stmt); !mdl_st.ok()) {
    return mdl_st;
  }

  // Every autocommit DDL statement executes through one implicit `Transaction`
  // adopting `owner_id`, unifying standalone and explicit-transaction DDL on
  // the exact same MVCC UDT `cf_meta` (`0x03`) + `TxnDdlJournal` commit path.
  std::unique_ptr<Transaction> txn = txn_mgr->Begin(
      IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE,
      /*deferrable=*/false, conn_id_, owner_id);
  if (!txn) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteDdl failed to begin implicit txn");
  }
  owner_guard.Disarm();
  last_txn_id_ = txn->txn_id();

  Result<ddl::DdlResult> body_res = Status::Error(SqlState::INTERNAL_ERROR, "");
  {
    ScopedCatalogTxnView view(txn.get());
    body_res = ddl::ExecuteDdlStatement(stmt, BuildDdlContext(txn.get(), exec_ctx));
  }
  if (!body_res.ok()) {
    txn_mgr->Abort(txn.get());
    return body_res.status();
  }

  if (Status stmt_st = txn->CommitStatement(); !stmt_st.ok()) {
    txn_mgr->Abort(txn.get());
    return stmt_st;
  }
  if (Status commit_st = txn_mgr->Commit(txn.get(), catalog); !commit_st.ok()) {
    txn_mgr->Abort(txn.get());
    return commit_st;
  }

  return WrapDdlResult(std::move(body_res).value());
}

Result<QueryResult> Session::ExecuteDdlInTxn(const ast::Statement& stmt,
                                             const ExecContext* exec_ctx) {
  if (db_ == nullptr || db_->catalog() == nullptr || !active_txn_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::ExecuteDdlInTxn called without active transaction");
  }

  // Capture an internal statement savepoint so any mid-statement failure
  // (e.g., CTAS `1/0` after `CreateTableInTxn`, multi-action `ALTER TABLE`
  // failing on action 2, two-stage PK rewrite failing in Stage 2, or
  // duplicate-key `CREATE UNIQUE INDEX`) rolls back `TxnWriteBuffer`
  // (`0x01`/`0x02`/`0x03`) AND `TxnDdlJournal` to exact pre-statement state
  // while keeping user savepoints intact.
  constexpr std::string_view kInternalSp = "__rocksql_internal_ddl_stmt";
  active_txn_->Savepoint(std::string(kInternalSp));

  auto body_res = ddl::ExecuteDdlStatement(
      stmt, BuildDdlContext(active_txn_.get(), exec_ctx));
  if (!body_res.ok()) {
    active_txn_->RollbackStatement();
    (void)active_txn_->RollbackToSavepoint(kInternalSp);
    (void)active_txn_->ReleaseSavepoint(kInternalSp);
    return body_res.status();
  }

  if (Status stmt_st = active_txn_->CommitStatement(); !stmt_st.ok()) {
    active_txn_->RollbackStatement();
    (void)active_txn_->RollbackToSavepoint(kInternalSp);
    (void)active_txn_->ReleaseSavepoint(kInternalSp);
    return stmt_st;
  }

  (void)active_txn_->ReleaseSavepoint(kInternalSp);
  return WrapDdlResult(std::move(body_res).value());
}

Result<QueryResult> Session::ExecuteAnalyze(const ast::Statement& stmt) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  const auto t0 = std::chrono::steady_clock::now();

  if (stmt.kind != ast::StmtKind::ANALYZE) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteAnalyze expected AnalyzeStmt");
  }

  const auto& analyze_stmt = static_cast<const ast::AnalyzeStmt&>(stmt);
  const SessionGucs& eff = config_.effective();
  const ExecContext analyze_ctx = session_detail::BuildEffectiveExecContext(
      /*exec_ctx=*/nullptr, activity_.get(),
      (db_ != nullptr) ? db_->session_registry() : nullptr,
      eff.lock_timeout_ms, &seq_state_,
      (db_ != nullptr) ? db_->memory_manager() : nullptr,
      eff.optimizer.work_mem_bytes,
      (db_ != nullptr) ? std::string_view(db_->spill_dir())
                       : std::string_view{},
      /*parallel_executor=*/nullptr, /*max_parallel_workers=*/0,
      eff.optimizer.toggles.enable_runtime_filter, eff.enable_aqe,
      eff.optimizer.cost.min_parallel_rows,
      eff.optimizer.toggles.enable_hashjoin,
      eff.optimizer.toggles.enable_seqscan, eff.enable_spill_compression,
      (db_ != nullptr) ? db_->olap_gate() : nullptr);

  uint64_t total_rows = 0;
  size_t analyzed_tables = 0;

  auto analyze_one_table =
      [&](const std::shared_ptr<const TableCatalogEntry>& table) -> Status {
    if (!table) {
      return Status::Ok();
    }

    AnalyzeRunOptions opts;
    opts.exec_ctx = &analyze_ctx;
    opts.session_pid = conn_id_;
    opts.force_bump_version = true;
    opts.out_txn_id = &last_txn_id_;

    auto stats_res = RunTableAnalyzePass(*catalog, *txn_mgr, *table, opts);
    if (!stats_res.ok()) {
      return stats_res.status();
    }

    total_rows += stats_res.value().row_count;
    ++analyzed_tables;
    return Status::Ok();
  };

  if (analyze_stmt.table.has_value()) {
    // Named `ANALYZE [schema.]tbl`: caller (`ExecuteInIdleState`) already
    // holds `SCHEMA(ACCESS_SHARE)` + `TABLE(SHARE_UPDATE_EXCLUSIVE)`.
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    if (bound_res.value()->kind != BoundStmtKind::ANALYZE) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session::ExecuteAnalyze expected BoundAnalyze");
    }
    const auto& bound = static_cast<const BoundAnalyze&>(*bound_res.value());
    if (bound.table.has_value()) {
      if (Status st = analyze_one_table(*bound.table); !st.ok()) {
        return st;
      }
    }
  } else {
    // Bare `ANALYZE;`: snapshot persistent user tables and process ONE table
    // at a time with per-table dynamic `SCHEMA(ACCESS_SHARE)` +
    // `TABLE(SHARE_UPDATE_EXCLUSIVE)` MDL and per-table short MVCC snapshots.
    std::vector<std::shared_ptr<const TableCatalogEntry>> candidates =
        catalog->ListTables();
    std::sort(candidates.begin(), candidates.end(),
              [](const std::shared_ptr<const TableCatalogEntry>& a,
                 const std::shared_ptr<const TableCatalogEntry>& b) {
                if (!a || !b) {
                  return static_cast<bool>(b);
                }
                if (a->schema_name != b->schema_name) {
                  return a->schema_name < b->schema_name;
                }
                if (a->table_name != b->table_name) {
                  return a->table_name < b->table_name;
                }
                return a->table_id < b->table_id;
              });

    if (candidates.empty()) {
      if (Status st = analyze_ctx.CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    for (const auto& candidate : candidates) {
      if (!candidate || candidate->schema_name == Catalog::kPgCatalogSchema) {
        continue;
      }

      const uint32_t tid = candidate->table_id;

      // Retry once if a concurrent `ALTER TABLE RENAME` or `SET SCHEMA`
      // shifted `(schema_name, table_name)` between the lock-free peek and
      // MDL acquisition so we always analyze under the live identity lock.
      for (int attempt = 0; attempt < 2; ++attempt) {
        if (Status st = analyze_ctx.CheckCancelled(); !st.ok()) {
          return st;
        }

        auto peek_res = catalog->GetTableById(tid);
        if (!peek_res.ok() || !peek_res.value()) {
          break;
        }

        const std::string peek_schema = peek_res.value()->schema_name;
        const std::string peek_name = peek_res.value()->table_name;
        if (peek_schema == Catalog::kPgCatalogSchema) {
          break;
        }

        const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
        ScopedLockOwnerGuard owner_guard(txn_mgr->lock_manager(), owner_id);

        std::vector<MdlLockTarget> per_table_targets;
        per_table_targets.push_back(MdlLockTarget{
            LockResourceKind::OBJECT,
            peek_schema,
            "",
            RowLockMode::ACCESS_SHARE,
            MdlObjectDomain::SCHEMA,
        });
        per_table_targets.push_back(MdlLockTarget{
            LockResourceKind::RELATION,
            peek_schema,
            peek_name,
            RowLockMode::SHARE_UPDATE_EXCLUSIVE,
            MdlObjectDomain::TABLE,
        });
        CanonicalizeMdlTargets(&per_table_targets);

        if (Status mdl_st = AcquireMdlTargets(owner_id, per_table_targets);
            !mdl_st.ok()) {
          return mdl_st;
        }

        // Re-verify live table existence and `(schema_name, table_name)` AFTER
        // acquiring MDL to defend against concurrent `DROP TABLE` / `RENAME`.
        auto verified_res = catalog->GetTableById(tid);
        if (!verified_res.ok() || !verified_res.value()) {
          break;
        }
        const std::shared_ptr<const TableCatalogEntry>& verified_table =
            verified_res.value();
        if (verified_table->schema_name != peek_schema ||
            verified_table->table_name != peek_name) {
          continue;
        }

        if (Status st = analyze_one_table(verified_table); !st.ok()) {
          return st;
        }
        break;
      }
    }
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

  const auto* explain_ast =
      (stmt.kind == ast::StmtKind::EXPLAIN)
          ? &static_cast<const ast::ExplainStmt&>(stmt)
          : nullptr;
  const bool ast_analyze = (explain_ast != nullptr && explain_ast->analyze);
  const bool inner_lock_free_admin =
      (explain_ast != nullptr && explain_ast->inner != nullptr &&
       IsLockFreeAdminSelect(*explain_ast->inner));

  // For `IDLE` `EXPLAIN [ANALYZE]`, pre-allocate `owner_id` so MDL locks and
  // any `EXPLAIN ANALYZE` transaction share the exact `LockManager` owner ID
  // (released automatically on scope exit unless adopted by `Begin`).
  ScopedLockOwnerGuard idle_owner_guard(
      txn_mgr->lock_manager(),
      (active_txn == nullptr) ? txn_mgr->AllocateLockOwnerId() : 0);
  std::unique_ptr<Transaction> owned_txn;
  Transaction* run_txn = active_txn;

  // If plain `EXPLAIN` (without `ANALYZE`) runs inside an unstarted
  // `DEFERRABLE` transaction (`NeedsSafeSnapshot(active_txn) == true`), release
  // its transient `SHARE` MDL immediately on return so a subsequent
  // snapshot-consuming `SELECT` never enters `EnsureSafeSnapshot()` holding MDL.
  std::optional<size_t> transient_explain_undo_mark;
  auto rollback_transient_explain_mdl = [&]() {
    if (transient_explain_undo_mark.has_value() && active_txn != nullptr &&
        txn_mgr->lock_manager() != nullptr) {
      txn_mgr->lock_manager()->RollbackToUndoMark(
          active_txn->txn_id(), *transient_explain_undo_mark);
      transient_explain_undo_mark.reset();
    }
  };

  if (active_txn == nullptr) {
    // IDLE `EXPLAIN [ANALYZE]`:
    // When `EXPLAIN ANALYZE` runs on a non-lock-free query under
    // `SERIALIZABLE READ ONLY DEFERRABLE`, start `Transaction` and acquire the
    // safe snapshot BEFORE acquiring MDL so sleeping on `SsiManager::State::cv`
    // holds zero MDL locks and cannot deadlock against concurrent DDL.
    const TxnCharacteristics& def_chars = config_.default_txn_chars();
    const bool defer_mdl =
        ast_analyze && !inner_lock_free_admin &&
        def_chars.isolation_level == IsolationLevel::SERIALIZABLE &&
        def_chars.access_mode == AccessMode::READ_ONLY && def_chars.deferrable;

    if (defer_mdl) {
      if (activity_) {
        if (Status st = activity_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      owned_txn = txn_mgr->Begin(def_chars.isolation_level,
                                 def_chars.access_mode, def_chars.deferrable,
                                 conn_id_, idle_owner_guard.owner_id());
      if (!owned_txn) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Session::ExecuteExplain failed to begin transaction");
      }
      idle_owner_guard.Disarm();
      last_txn_id_ = owned_txn->txn_id();
      run_txn = owned_txn.get();

      if (Status safe_st = EnsureSafeSnapshot(run_txn); !safe_st.ok()) {
        txn_mgr->Abort(owned_txn.get());
        return safe_st;
      }

      if (Status mdl_st = AcquireStatementMdl(run_txn->txn_id(), stmt);
          !mdl_st.ok()) {
        txn_mgr->Abort(owned_txn.get());
        return mdl_st;
      }
    } else {
      if (Status mdl_st = AcquireStatementMdl(idle_owner_guard.owner_id(), stmt);
          !mdl_st.ok()) {
        return mdl_st;
      }

      if (ast_analyze) {
        owned_txn = txn_mgr->Begin(def_chars.isolation_level,
                                   def_chars.access_mode, def_chars.deferrable,
                                   conn_id_, idle_owner_guard.owner_id());
        if (!owned_txn) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "Session::ExecuteExplain failed to begin transaction");
        }
        idle_owner_guard.Disarm();
        last_txn_id_ = owned_txn->txn_id();
        run_txn = owned_txn.get();
      }
    }
  } else if (ast_analyze) {
    if (Status safe_st = EnsureSafeSnapshot(active_txn); !safe_st.ok()) {
      return safe_st;
    }

    if (Status mdl_st = AcquireStatementMdl(active_txn->txn_id(), stmt);
        !mdl_st.ok()) {
      return mdl_st;
    }
  } else {
    if (NeedsSafeSnapshot(active_txn) && txn_mgr->lock_manager() != nullptr) {
      transient_explain_undo_mark =
          txn_mgr->lock_manager()->CaptureUndoMark(active_txn->txn_id());
    }
    if (Status mdl_st = AcquireStatementMdl(active_txn->txn_id(), stmt);
        !mdl_st.ok()) {
      return mdl_st;
    }
  }

  // Finalize snapshot consumption and `READ_COMMITTED` statement `read_ts_`
  // strictly BEFORE `BuildPhysicalPlan` so `IndexSelection` enforces
  // `created_commit_ts <= snapshot_read_ts` using the exact execution snapshot.
  uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max();
  if (ast_analyze) {
    run_txn->MarkQueryExecuted();
    if (active_txn != nullptr) {
      txn_mgr->BeginStatement(run_txn);
    }
    snapshot_read_ts = run_txn->read_ts();
  } else if (active_txn == nullptr) {
    snapshot_read_ts = txn_mgr->CurrentTimestamp();
  } else {
    snapshot_read_ts =
        (active_txn->isolation_level() == IsolationLevel::READ_COMMITTED)
            ? txn_mgr->CurrentTimestamp()
            : active_txn->read_ts();
  }

  auto bound_res =
      (param_type_hints != nullptr)
          ? Binder::BindWithParams(stmt, *catalog, *param_type_hints, nullptr)
          : Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    rollback_transient_explain_mdl();
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return bound_res.status();
  }
  if (bound_res.value()->kind != BoundStmtKind::EXPLAIN) {
    rollback_transient_explain_mdl();
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteExplain expected BoundExplain");
  }

  auto& explain = static_cast<BoundExplain&>(*bound_res.value());
  if (explain.inner == nullptr) {
    rollback_transient_explain_mdl();
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Session::ExecuteExplain missing inner statement");
  }

  const SessionGucs& eff = config_.effective();
  OptimizerContext opt_ctx = BuildOptimizerContext(catalog, snapshot_read_ts);
  if (eff.plan_cache_mode == PlanCacheMode::FORCE_CUSTOM_PLAN &&
      exec_ctx != nullptr && exec_ctx->params != nullptr &&
      !exec_ctx->params->empty()) {
    if (Status sub_st = SubstituteParamsInBoundStatement(explain.inner.get(),
                                                         *exec_ctx->params);
        !sub_st.ok()) {
      rollback_transient_explain_mdl();
      if (owned_txn) {
        txn_mgr->Abort(owned_txn.get());
      }
      return sub_st;
    }
  } else if (eff.plan_cache_mode == PlanCacheMode::AUTO &&
             eff.enable_psp_cache && exec_ctx != nullptr &&
             exec_ctx->params != nullptr && !exec_ctx->params->empty()) {
    const PspStatementProfile psp_prof =
        AnalyzePspSensitivity(*explain.inner, *catalog, snapshot_read_ts);
    if (psp_prof.is_sensitive) {
      opt_ctx.psp_sample_params = exec_ctx->params;
    }
  }

  auto physical_res = session_detail::BuildPhysicalPlan(*explain.inner, opt_ctx);
  if (!physical_res.ok()) {
    rollback_transient_explain_mdl();
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return physical_res.status();
  }
  const PhysicalPlanNode& physical_plan = *physical_res.value();

  if (!explain.analyze) {
    if (active_txn != nullptr) {
      if (transient_explain_undo_mark.has_value()) {
        rollback_transient_explain_mdl();
      } else {
        if (Status commit_stmt_st = active_txn->CommitStatement();
            !commit_stmt_st.ok()) {
          active_txn->RollbackStatement();
          return commit_stmt_st;
        }
      }
    }
    return FormatExplainQueryResult(Planner::FormatExplain(physical_plan));
  }

  if (Status seq_mdl_st =
          AcquirePostBindDmlSequenceMdl(run_txn->txn_id(), *explain.inner);
      !seq_mdl_st.ok()) {
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return seq_mdl_st;
  }

  ExecContext effective_ctx = session_detail::BuildEffectiveExecContext(
      exec_ctx, activity_.get(),
      (db_ != nullptr) ? db_->session_registry() : nullptr,
      eff.lock_timeout_ms, &seq_state_,
      (db_ != nullptr) ? db_->memory_manager() : nullptr,
      eff.optimizer.work_mem_bytes,
      (db_ != nullptr) ? std::string_view(db_->spill_dir())
                       : std::string_view{},
      (db_ != nullptr) ? db_->parallel_executor() : nullptr,
      eff.optimizer.max_parallel_workers,
      eff.optimizer.toggles.enable_runtime_filter, eff.enable_aqe,
      eff.optimizer.cost.min_parallel_rows,
      eff.optimizer.toggles.enable_hashjoin,
      eff.optimizer.toggles.enable_seqscan, eff.enable_spill_compression,
      (db_ != nullptr) ? db_->olap_gate() : nullptr);

  double elapsed_ms = 0.0;
  auto exec_res = session_detail::ExecutePhysicalPlanInTxn(
      physical_plan, run_txn, catalog, /*collect_telemetry=*/true,
      &effective_ctx, &elapsed_ms, /*discard_results=*/true);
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
      physical_plan, &exec_res.value()->telemetry(), elapsed_ms,
      explain.buffers);
  return FormatExplainQueryResult(plan_text);
}

}  // namespace rocksql
