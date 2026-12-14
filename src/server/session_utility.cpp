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

#include "common/obs/logging.hpp"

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
#include "columnar/columnar_manager.hpp"
#include "common/base/status.hpp"
#include "ddl/ddl_context.hpp"
#include "ddl/ddl_executor.hpp"
#include "execution/exec_context.hpp"
#include "execution/stats/stats_analyzer.hpp"
#include "optimizer/optimizer.hpp"
#include "optimizer/planner.hpp"
#include "optimizer/psp_dispatcher.hpp"
#include "parser/ast.hpp"
#include "plan/physical_plan.hpp"
#include "server/database.hpp"
#include "text_index/text_index_manager.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_manager.hpp"
#include "vector_index/vector_index_manager.hpp"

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
  ctx.columnar_manager = (db_ != nullptr) ? db_->columnar_manager() : nullptr;
  ctx.vector_index_manager =
      (db_ != nullptr) ? db_->vector_index_manager() : nullptr;
  ctx.text_index_manager =
      (db_ != nullptr) ? db_->text_index_manager() : nullptr;
  ctx.txn_mgr = (db_ != nullptr) ? db_->txn_manager() : nullptr;
  ctx.txn = txn;
  ctx.base_exec_ctx = exec_ctx;
  ctx.activity = activity_.get();
  ctx.session_registry = (db_ != nullptr) ? db_->session_registry() : nullptr;
  ctx.seq_state = &seq_state_;
  ctx.notify_state = notify_state_.get();
  ctx.memory_pool = (db_ != nullptr) ? db_->memory_pool() : nullptr;
  ctx.spill_engine = (db_ != nullptr) ? db_->spill_engine() : nullptr;
  ctx.scheduler = (db_ != nullptr) ? db_->scheduler() : nullptr;
  ctx.spill_dir = (db_ != nullptr) ? std::string_view(db_->spill_dir())
                                   : std::string_view{};
  ctx.timezone = eff.timezone_spec;
  ctx.search_path = eff.search_path_snapshot;
  ctx.lock_timeout_ms = eff.lock_timeout_ms;
  ctx.optimizer_config = &eff.optimizer;
  ctx.enable_aqe = eff.enable_aqe;
  ctx.spill_compression = eff.spill_compression;
  ctx.conn_id = conn_id_;
  ctx.in_explicit_txn = (active_txn_.get() == txn && txn != nullptr);
  return ctx;
}

Result<QueryResult> Session::ExecuteDdl(const ast::Statement& stmt,
                                        const ExecContext* exec_ctx) {
  // Autocommit DDL runs through one implicit `READ_COMMITTED` / `READ_WRITE`
  // transaction adopting its pre-allocated MDL `owner_id` and committing
  // atomically with `Database::catalog()`.
  auto scope_res =
      TxnStatementScope::BeginForStatement(this, stmt,
                                           TxnScopeOptions{
                                               .is_ddl = true,
                                               .allow_lock_free_admin = false,
                                               .check_read_only = false,
                                           });
  if (!scope_res.ok()) {
    return scope_res.status();
  }
  TxnStatementScope scope = std::move(scope_res).value();

  Result<ddl::DdlResult> body_res =
      ddl::ExecuteDdlStatement(stmt, BuildDdlContext(scope.txn(), exec_ctx));
  if (!body_res.ok()) {
    return scope.Fail(body_res.status());
  }

  ddl::DdlResult ddl_res = std::move(body_res).value();

  if (Status commit_st = scope.Commit(); !commit_st.ok()) {
    // Any `ddl_res.prebuilt_columnar_backfill` RAII destructor immediately
    // deletes `<data_dir>/columnar/r_<new_replica_id>/` on commit failure.
    return commit_st;
  }

  // Activate any prebuilt online sidecar backfill (PAX columnar replica or
  // HNSW vector index) strictly AFTER the DDL transaction committed and
  // released the commit leader lock so it is `READY` immediately upon return!
  if (ddl_res.prebuilt_columnar_backfill.has_value() && db_ != nullptr &&
      db_->catalog() != nullptr && db_->txn_manager() != nullptr) {
    ddl::PrebuiltSidecarBackfill& pb = *ddl_res.prebuilt_columnar_backfill;
    pb.DisarmCleanup();

    if (pb.kind == ddl::SidecarBackfillKind::COLUMNAR_REPLICA &&
        db_->columnar_manager() != nullptr) {
      auto tbl_res = db_->catalog()->GetTableById(pb.table_id);
      if (tbl_res.ok() && tbl_res.value() != nullptr &&
          tbl_res.value()->HasReadyColumnarReplica() &&
          tbl_res.value()->columnar_replica->replica_id == pb.new_replica_id) {
        const uint64_t commit_ts = db_->txn_manager()->CurrentTimestamp();
        Status act_st = db_->columnar_manager()->ActivatePrebuiltReplica(
            tbl_res.value(), std::move(pb.pre_backfill_sub),
            pb.backfill_read_ts, commit_ts);
        if (!act_st.ok()) {
          if (pb.old_replica_id != 0) {
            db_->columnar_manager()->OnReplicaDisabledOrDropped(
                pb.table_id, pb.old_replica_id);
          }
          RSQL_LOG(COLUMNAR, WARN, "columnar_activate_prebuilt_failed",
                   KV("table_id", pb.table_id),
                   KV("replica_id", pb.new_replica_id),
                   KV("msg", act_st.message()),
                   KV("falling_back_to_post_commit_build", true));
          if (Status fb_st =
                  db_->columnar_manager()->OnReplicaCommitted(tbl_res.value());
              !fb_st.ok()) {
            RSQL_LOG(COLUMNAR, WARN, "columnar_fallback_build_failed",
                     KV("table_id", pb.table_id),
                     KV("replica_id", pb.new_replica_id),
                     KV("msg", fb_st.message()));
          }
        }
      }
    } else if (pb.kind == ddl::SidecarBackfillKind::VECTOR_INDEX &&
               db_->vector_index_manager() != nullptr) {
      auto tbl_res = db_->catalog()->GetTableById(pb.table_id);
      if (tbl_res.ok() && tbl_res.value() != nullptr) {
        for (const IndexCatalogEntry& idx : tbl_res.value()->indexes) {
          if (idx.index_id == pb.index_id && idx.IsHnsw() &&
              idx.hnsw_spec->artifact_id == pb.new_replica_id) {
            const uint64_t commit_ts = db_->txn_manager()->CurrentTimestamp();
            Status act_st = db_->vector_index_manager()->ActivatePrebuiltIndex(
                tbl_res.value(), idx, std::move(pb.pre_backfill_sub),
                pb.backfill_read_ts, commit_ts);
            if (!act_st.ok()) {
              RSQL_LOG(OPS, WARN, "vector_index_activate_prebuilt_failed",
                       KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                       KV("artifact_id", pb.new_replica_id),
                       KV("msg", act_st.message()),
                       KV("falling_back_to_post_commit_build", true));
              if (Status fb_st = db_->vector_index_manager()->OnTableCommitted(
                      tbl_res.value());
                  !fb_st.ok()) {
                RSQL_LOG(OPS, WARN, "vector_index_fallback_build_failed",
                         KV("table_id", pb.table_id),
                         KV("index_id", pb.index_id),
                         KV("artifact_id", pb.new_replica_id),
                         KV("msg", fb_st.message()));
              }
            }
            break;
          }
        }
      }
    } else if (pb.kind == ddl::SidecarBackfillKind::TEXT_INDEX &&
               db_->text_index_manager() != nullptr) {
      auto tbl_res = db_->catalog()->GetTableById(pb.table_id);
      if (tbl_res.ok() && tbl_res.value() != nullptr) {
        for (const IndexCatalogEntry& idx : tbl_res.value()->indexes) {
          if (idx.index_id == pb.index_id && idx.IsTextInverted() &&
              idx.TextArtifactId() == pb.new_replica_id) {
            const uint64_t commit_ts = db_->txn_manager()->CurrentTimestamp();
            Status act_st = db_->text_index_manager()->ActivatePrebuiltIndex(
                tbl_res.value(), idx, std::move(pb.pre_backfill_sub),
                pb.backfill_read_ts, commit_ts);
            if (!act_st.ok()) {
              RSQL_LOG(OPS, WARN, "text_index_activate_prebuilt_failed",
                       KV("table_id", pb.table_id), KV("index_id", pb.index_id),
                       KV("artifact_id", pb.new_replica_id),
                       KV("msg", act_st.message()),
                       KV("falling_back_to_post_commit_build", true));
              if (Status fb_st = db_->text_index_manager()->OnTableCommitted(
                      tbl_res.value());
                  !fb_st.ok()) {
                RSQL_LOG(OPS, WARN, "text_index_fallback_build_failed",
                         KV("table_id", pb.table_id),
                         KV("index_id", pb.index_id),
                         KV("artifact_id", pb.new_replica_id),
                         KV("msg", fb_st.message()));
              }
            }
            break;
          }
        }
      }
    }
  }

  return WrapDdlResult(std::move(ddl_res));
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
  ExecContext analyze_ctx =
      BuildExecContext(/*base_ctx=*/nullptr, /*allow_parallel=*/false);
  if (analyze_ctx.services.memory_pool != nullptr &&
      analyze_ctx.state.query_memory_pool == nullptr) {
    analyze_ctx.state.query_memory_pool = std::make_shared<QueryMemoryPool>(
        analyze_ctx.services.memory_pool, MemoryClass::OLTP_SHIELDED);
  }
  if (analyze_ctx.state.workload_budget == nullptr) {
    analyze_ctx.state.workload_budget = std::make_shared<QueryExecutionBudget>(
        analyze_ctx.services.scheduler, analyze_ctx.state.query_memory_pool,
        analyze_ctx.services.activity, WorkloadTier::L0_OLTP,
        /*cancel_flag=*/nullptr);
  }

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
    opts.caller_txn = active_txn_.get();
    opts.out_txn_id = &last_txn_id_;
    opts.sampling_threshold_bytes =
        analyze_ctx.config.analyze_sampling_threshold_bytes;

    auto stats_res = RunTableAnalyzePass(*catalog, *txn_mgr, *table, opts);
    if (!stats_res.ok()) {
      return stats_res.status();
    }

    total_rows += stats_res.value().row_count;
    ++analyzed_tables;
    return Status::Ok();
  };

  const CatalogView analyze_cat_view = MakeCatalogView(active_txn_.get());

  if (analyze_stmt.table.has_value()) {
    // Named `ANALYZE [schema.]tbl`: caller (`ExecuteInIdleState`) already
    // holds `SCHEMA(ACCESS_SHARE)` + `TABLE(SHARE_UPDATE_EXCLUSIVE)`.
    auto bound_res = Binder::Bind(stmt, analyze_cat_view);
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
        analyze_cat_view.ListTables();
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

        auto peek_res = analyze_cat_view.GetTableById(tid);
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
        per_table_targets.emplace_back(LockResourceKind::OBJECT, peek_schema,
                                       "", RowLockMode::ACCESS_SHARE,
                                       MdlObjectDomain::SCHEMA);
        per_table_targets.emplace_back(
            LockResourceKind::RELATION, peek_schema, peek_name,
            RowLockMode::SHARE_UPDATE_EXCLUSIVE, MdlObjectDomain::TABLE);
        CanonicalizeMdlTargets(&per_table_targets);

        if (Status mdl_st = AcquireMdlTargets(owner_id, per_table_targets);
            !mdl_st.ok()) {
          return mdl_st;
        }

        // Re-verify live table existence and `(schema_name, table_name)` AFTER
        // acquiring MDL to defend against concurrent `DROP TABLE` / `RENAME`.
        auto verified_res = analyze_cat_view.GetTableById(tid);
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

  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
  RSQL_LOG(GOVERNANCE, INFO, "analyze_complete", KV("conn_id", conn_id_),
           KV("tables", analyzed_tables), KV("total_rows", total_rows),
           KV("elapsed_ms", LogFixed2{elapsed_ms}));

  return QueryResult{.command_tag = "ANALYZE"};
}

Result<QueryResult> Session::ExecuteExplain(
    const ast::Statement& stmt, Transaction* active_txn,
    const std::vector<LogicalType>* param_type_hints,
    const ExecContext* exec_ctx) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();

  const auto* explain_ast = (stmt.kind == ast::StmtKind::EXPLAIN)
                                ? &static_cast<const ast::ExplainStmt&>(stmt)
                                : nullptr;
  const bool ast_analyze = (explain_ast != nullptr && explain_ast->analyze);
  const bool inner_lock_free_admin =
      (explain_ast != nullptr && explain_ast->inner != nullptr &&
       IsLockFreeAdminSelect(*explain_ast->inner));

  // For `IDLE` `EXPLAIN [ANALYZE]`, pre-allocate `owner_id` inside each retry
  // attempt so MDL locks and any `EXPLAIN ANALYZE` transaction share the exact
  // `LockManager` owner ID (released automatically on scope exit unless
  // adopted by `Begin`).
  std::optional<ScopedLockOwnerGuard> idle_owner_guard;
  std::unique_ptr<Transaction> owned_txn;
  Transaction* run_txn = active_txn;
  uint64_t snapshot_read_ts = std::numeric_limits<uint64_t>::max();
  LockManager* const lm = txn_mgr->lock_manager();
  constexpr int kMaxDdlRecheckRetries = 8;

  // If plain `EXPLAIN` (without `ANALYZE`) runs inside an unstarted
  // `DEFERRABLE` transaction (`NeedsSafeSnapshot(active_txn) == true`), release
  // its transient `SHARE` MDL immediately on return so a subsequent
  // snapshot-consuming `SELECT` never enters `EnsureSafeSnapshot()` holding MDL.
  std::optional<size_t> transient_explain_undo_mark;
  auto rollback_transient_explain_mdl = [&]() {
    if (transient_explain_undo_mark.has_value() && active_txn != nullptr &&
        lm != nullptr) {
      lm->RollbackToUndoMark(active_txn->txn_id(),
                             *transient_explain_undo_mark);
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

      const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
      idle_owner_guard.emplace(lm, owner_id);
      owned_txn =
          txn_mgr->Begin(def_chars.isolation_level, def_chars.access_mode,
                         def_chars.deferrable, conn_id_, owner_id);
      if (!owned_txn) {
        return Status::Error(
            SqlState::INTERNAL_ERROR,
            "Session::ExecuteExplain failed to begin transaction");
      }
      idle_owner_guard->Disarm();
      last_txn_id_ = owned_txn->txn_id();
      run_txn = owned_txn.get();

      if (Status safe_st = EnsureSafeSnapshot(run_txn); !safe_st.ok()) {
        txn_mgr->Abort(owned_txn.get());
        return safe_st;
      }

      if (Status mdl_st = AcquireStatementMdl(
              run_txn->txn_id(), stmt,
              BuildMdlExecContext(run_txn, /*use_latest_committed=*/false));
          !mdl_st.ok()) {
        txn_mgr->Abort(owned_txn.get());
        return mdl_st;
      }
      run_txn->MarkQueryExecuted();
      snapshot_read_ts = run_txn->read_ts();
    } else {
      bool acquired = false;
      for (int attempt = 0; attempt <= kMaxDdlRecheckRetries; ++attempt) {
        const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
        idle_owner_guard.emplace(lm, owner_id);

        uint64_t verified_ddl_epoch = 0;
        if (Status mdl_st = AcquireStatementMdl(
                owner_id, stmt,
                BuildMdlExecContext(/*viewer_txn=*/nullptr,
                                    /*use_latest_committed=*/true),
                /*force_share=*/false, /*out_locked=*/nullptr,
                &verified_ddl_epoch);
            !mdl_st.ok()) {
          return mdl_st;
        }

        if (ast_analyze) {
          owned_txn =
              txn_mgr->Begin(def_chars.isolation_level, def_chars.access_mode,
                             def_chars.deferrable, conn_id_, owner_id);
          if (!owned_txn) {
            return Status::Error(
                SqlState::INTERNAL_ERROR,
                "Session::ExecuteExplain failed to begin transaction");
          }
          idle_owner_guard->Disarm();
          last_txn_id_ = owned_txn->txn_id();
          run_txn = owned_txn.get();
          run_txn->MarkQueryExecuted();
          snapshot_read_ts = run_txn->read_ts();
        } else {
          snapshot_read_ts = txn_mgr->CurrentTimestamp();
        }

        if (catalog == nullptr || catalog->ddl_epoch() == verified_ddl_epoch) {
          acquired = true;
          break;
        }

        if (owned_txn) {
          txn_mgr->Abort(owned_txn.get());
          owned_txn.reset();
          run_txn = nullptr;
        }
        idle_owner_guard.reset();
      }
      if (!acquired) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent DDL");
      }
    }
  } else if (ast_analyze) {
    if (Status safe_st = EnsureSafeSnapshot(active_txn); !safe_st.ok()) {
      return safe_st;
    }

    if (active_txn->isolation_level() == IsolationLevel::READ_COMMITTED) {
      bool acquired = false;
      for (int attempt = 0; attempt <= kMaxDdlRecheckRetries; ++attempt) {
        const size_t stmt_mdl_undo_mark =
            (lm != nullptr) ? lm->CaptureUndoMark(active_txn->txn_id()) : 0;

        uint64_t verified_ddl_epoch = 0;
        if (Status mdl_st = AcquireStatementMdl(
                active_txn->txn_id(), stmt,
                BuildMdlExecContext(active_txn, /*use_latest_committed=*/true),
                /*force_share=*/false, /*out_locked=*/nullptr,
                &verified_ddl_epoch);
            !mdl_st.ok()) {
          return mdl_st;
        }

        active_txn->MarkQueryExecuted();
        txn_mgr->BeginStatement(active_txn);
        snapshot_read_ts = active_txn->read_ts();

        if (catalog == nullptr || catalog->ddl_epoch() == verified_ddl_epoch) {
          acquired = true;
          break;
        }
        if (lm != nullptr) {
          lm->RollbackToUndoMark(active_txn->txn_id(), stmt_mdl_undo_mark);
        }
      }
      if (!acquired) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent DDL");
      }
    } else {
      if (Status mdl_st = AcquireStatementMdl(
              active_txn->txn_id(), stmt,
              BuildMdlExecContext(active_txn, /*use_latest_committed=*/false));
          !mdl_st.ok()) {
        return mdl_st;
      }
      active_txn->MarkQueryExecuted();
      txn_mgr->BeginStatement(active_txn);
      snapshot_read_ts = active_txn->read_ts();
    }
  } else {
    if (NeedsSafeSnapshot(active_txn) && lm != nullptr) {
      transient_explain_undo_mark = lm->CaptureUndoMark(active_txn->txn_id());
    }
    if (active_txn->isolation_level() == IsolationLevel::READ_COMMITTED) {
      bool acquired = false;
      for (int attempt = 0; attempt <= kMaxDdlRecheckRetries; ++attempt) {
        const size_t stmt_mdl_undo_mark =
            (lm != nullptr) ? lm->CaptureUndoMark(active_txn->txn_id()) : 0;

        uint64_t verified_ddl_epoch = 0;
        if (Status mdl_st = AcquireStatementMdl(
                active_txn->txn_id(), stmt,
                BuildMdlExecContext(active_txn, /*use_latest_committed=*/true),
                /*force_share=*/false, /*out_locked=*/nullptr,
                &verified_ddl_epoch);
            !mdl_st.ok()) {
          return mdl_st;
        }

        snapshot_read_ts = txn_mgr->CurrentTimestamp();

        if (catalog == nullptr || catalog->ddl_epoch() == verified_ddl_epoch) {
          acquired = true;
          break;
        }
        if (lm != nullptr) {
          lm->RollbackToUndoMark(active_txn->txn_id(), stmt_mdl_undo_mark);
        }
      }
      if (!acquired) {
        rollback_transient_explain_mdl();
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent DDL");
      }
    } else {
      if (Status mdl_st = AcquireStatementMdl(
              active_txn->txn_id(), stmt,
              BuildMdlExecContext(active_txn, /*use_latest_committed=*/false));
          !mdl_st.ok()) {
        return mdl_st;
      }
      snapshot_read_ts = active_txn->read_ts();
    }
  }

  // Finalize session activity tracking for `EXPLAIN ANALYZE` transactions.
  struct ScopedExplainOwnedTxnActivity {
    SessionActivity* activity = nullptr;
    bool active = false;
    ~ScopedExplainOwnedTxnActivity() noexcept {
      if (active && activity != nullptr) {
        activity->OnTransactionEnd();
      }
    }
  } explain_txn_activity{activity_.get(), false};

  if (ast_analyze) {
    if (active_txn != nullptr && activity_) {
      activity_->SetBackendXmin(run_txn->read_ts());
    } else if (owned_txn && activity_) {
      activity_->OnTransactionStart(owned_txn->txn_id(), owned_txn->read_ts());
      explain_txn_activity.active = true;
    }
  }

  // For plain `EXPLAIN` (without `ANALYZE`) inside an explicit `READ COMMITTED`
  // transaction, `active_txn->read_ts_` still holds the previous statement's
  // timestamp, so bind against `LatestSnapshotWithRyow(active_txn)` consistent
  // with `snapshot_read_ts`.
  const bool explain_use_latest =
      active_txn != nullptr && !ast_analyze &&
      active_txn->isolation_level() == IsolationLevel::READ_COMMITTED;
  const CatalogView explain_cat_view =
      explain_use_latest ? MakeCatalogView(active_txn).WithLatestCommitted()
                         : MakeCatalogView(active_txn);
  auto bound_res = (param_type_hints != nullptr)
                       ? Binder::BindWithParams(stmt, explain_cat_view,
                                                *param_type_hints, nullptr)
                       : Binder::Bind(stmt, explain_cat_view);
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
  OptimizerContext opt_ctx =
      BuildOptimizerContext(explain_cat_view, snapshot_read_ts);
  if (eff.plan_cache_mode == PlanCacheMode::FORCE_CUSTOM_PLAN &&
      exec_ctx != nullptr && exec_ctx->config.params != nullptr &&
      !exec_ctx->config.params->empty()) {
    if (Status sub_st = SubstituteParamsInBoundStatement(
            explain.inner.get(), *exec_ctx->config.params);
        !sub_st.ok()) {
      rollback_transient_explain_mdl();
      if (owned_txn) {
        txn_mgr->Abort(owned_txn.get());
      }
      return sub_st;
    }
  } else if (eff.plan_cache_mode == PlanCacheMode::AUTO &&
             eff.enable_psp_cache && exec_ctx != nullptr &&
             exec_ctx->config.params != nullptr &&
             !exec_ctx->config.params->empty()) {
    const PspStatementProfile psp_prof = AnalyzePspSensitivity(
        *explain.inner, explain_cat_view, snapshot_read_ts);
    if (psp_prof.is_sensitive) {
      opt_ctx.psp_sample_params = exec_ctx->config.params;
    }
  }

  auto physical_res =
      session_detail::BuildPhysicalPlan(*explain.inner, opt_ctx);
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

  ExecContext effective_ctx = BuildExecContext(exec_ctx);
  if (notify_state_ != nullptr) {
    notify_state_->BeginStatement();
  }

  double elapsed_ms = 0.0;
  auto exec_res = session_detail::ExecutePhysicalPlanInTxn(
      physical_plan, run_txn, catalog, /*collect_telemetry=*/true,
      &effective_ctx, &elapsed_ms, /*discard_results=*/true);
  if (!exec_res.ok()) {
    if (notify_state_ != nullptr) {
      notify_state_->RollbackStatement();
    }
    if (owned_txn) {
      txn_mgr->Abort(owned_txn.get());
    }
    return exec_res.status();
  }

  if (owned_txn) {
    if (Status commit_st =
            txn_mgr->Commit(owned_txn.get(),
                            /*participant=*/nullptr, activity_.get());
        !commit_st.ok()) {
      if (notify_state_ != nullptr) {
        notify_state_->RollbackStatement();
      }
      txn_mgr->Abort(owned_txn.get());
      return commit_st;
    }
    if (notify_state_ != nullptr) {
      notify_state_->OnCommit();
    }
  } else if (notify_state_ != nullptr) {
    notify_state_->CommitStatement();
  }

  const std::string plan_text =
      Planner::FormatExplain(physical_plan, &exec_res.value()->telemetry(),
                             elapsed_ms, explain.buffers);
  return FormatExplainQueryResult(plan_text);
}

}  // namespace rocksql
