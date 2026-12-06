// =============================================================================
// server/session_ddl.cpp — DDL, ANALYZE & EXPLAIN Execution
// =============================================================================
//
// Implements `Session`'s schema modification, optimizer statistics collection,
// and query plan inspection handlers:
//   - Unified transactional & standalone DDL (`CREATE/DROP TABLE`,
//     `CREATE/DROP INDEX`, `TRUNCATE`, `CREATE TABLE AS`, `CREATE/ALTER/DROP
//     SEQUENCE`, `CREATE/DROP/ALTER SCHEMA`, `CREATE/DROP/ALTER VIEW`,
//     `CREATE/DROP TYPE`)
//   - `ANALYZE [table]` MVCC snapshot scanning & CBO stats persistence
//   - `EXPLAIN [ANALYZE]` physical plan formatting & telemetry execution
//
// Metadata Lock (MDL) acquisition lives in `src/server/session_mdl.cpp`.
// =============================================================================

#include "server/session.hpp"
#include "server/session_internal.hpp"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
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
#include "common/status.hpp"
#include "execution/exec_context.hpp"
#include "execution/pipeline.hpp"
#include "optimizer/optimizer.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "planner/physical_plan.hpp"
#include "planner/planner.hpp"
#include "server/database.hpp"
#include "server/stats_analyzer.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/lock_manager.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"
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

bool UsesUnifiedTransactionalDdl(ast::StmtKind kind) noexcept {
  return kind == ast::StmtKind::CREATE_SCHEMA ||
         kind == ast::StmtKind::DROP_SCHEMA ||
         kind == ast::StmtKind::ALTER_SCHEMA ||
         kind == ast::StmtKind::CREATE_TYPE ||
         kind == ast::StmtKind::DROP_TYPE ||
         kind == ast::StmtKind::CREATE_VIEW ||
         kind == ast::StmtKind::DROP_VIEW ||
         kind == ast::StmtKind::ALTER_VIEW ||
         kind == ast::StmtKind::DROP_TABLE ||
         kind == ast::StmtKind::DROP_INDEX ||
         kind == ast::StmtKind::TRUNCATE ||
         kind == ast::StmtKind::CREATE_TABLE_AS ||
         kind == ast::StmtKind::ALTER_TABLE ||
         kind == ast::StmtKind::CREATE_STATISTICS ||
         kind == ast::StmtKind::DROP_STATISTICS;
}

}  // namespace

Result<QueryResult> Session::ExecuteUnifiedDdlBody(
    const ast::Statement& stmt, Transaction* txn, const ExecContext* exec_ctx) {
  Catalog* catalog = db_->catalog();
  const uint64_t txn_id = txn->txn_id();
  const size_t sp_depth = txn->savepoint_depth();

  // ---------------------------------------------------------------------------
  // `CREATE SCHEMA [IF NOT EXISTS] schema_name`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_SCHEMA) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& create = static_cast<const BoundCreateSchema&>(*bound_res.value());
    auto sch_res = catalog->CreateSchemaInTxn(
        create.schema_name, create.if_not_exists, txn_id, sp_depth);
    if (!sch_res.ok()) {
      return sch_res.status();
    }
    return QueryResult{.command_tag = "CREATE SCHEMA"};
  }

  // ---------------------------------------------------------------------------
  // `DROP SCHEMA [IF EXISTS] s1 [, s2 ...] [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_SCHEMA) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop = static_cast<const BoundDropSchema&>(*bound_res.value());

    std::vector<std::string> schemas_to_drop;
    std::unordered_set<std::string> drop_schema_set;
    for (const std::string& sch : drop.schema_names) {
      if (!catalog->GetSchema(sch).ok()) {
        if (drop.if_exists) {
          continue;
        }
        return Status::Errorf(SqlState::INVALID_SCHEMA_NAME,
                              "schema \"{}\" does not exist", sch);
      }
      if (drop_schema_set.insert(sch).second) {
        schemas_to_drop.push_back(sch);
      }
    }

    if (schemas_to_drop.empty()) {
      return QueryResult{.command_tag = "DROP SCHEMA"};
    }

    std::vector<std::shared_ptr<const TableCatalogEntry>> in_tables;
    std::unordered_set<uint32_t> in_tids;
    std::vector<std::shared_ptr<const ViewCatalogEntry>> seed_views;
    std::vector<SequenceCatalogEntry> in_seqs;
    std::vector<std::shared_ptr<const CompositeTypeEntry>> in_types;
    std::vector<std::shared_ptr<const TableCatalogEntry>> ext_stat_tables;
    std::unordered_set<uint32_t> ext_stat_tids;

    for (const std::string& sch : schemas_to_drop) {
      for (const auto& tbl : catalog->ListTablesInSchema(sch)) {
        if (in_tids.insert(tbl->table_id).second) {
          in_tables.push_back(tbl);
        }
      }
      for (const auto& view : catalog->ListViewsInSchema(sch)) {
        seed_views.push_back(view);
      }
      for (const SequenceCatalogEntry& seq :
           catalog->ListSequencesInSchema(sch)) {
        in_seqs.push_back(seq);
      }
      for (const auto& ct : catalog->ListCompositeTypesInSchema(sch)) {
        if (ct != nullptr) {
          in_types.push_back(ct);
        }
      }
      for (const auto& ext_tbl :
           catalog->ListTablesWithExtendedStatsInSchema(sch)) {
        if (ext_tbl != nullptr &&
            ext_stat_tids.insert(ext_tbl->table_id).second) {
          ext_stat_tables.push_back(ext_tbl);
        }
      }
    }

    if (!drop.cascade) {
      if (!in_tables.empty() || !seed_views.empty() || !in_seqs.empty() ||
          !in_types.empty() || !ext_stat_tables.empty()) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop schema \"{}\" because other objects depend on it",
            schemas_to_drop.front());
      }
      for (const std::string& sch : schemas_to_drop) {
        if (Status st = catalog->DropSchemaInTxn(sch, /*if_exists=*/false,
                                                 txn_id, sp_depth);
            !st.ok()) {
          return st;
        }
      }
      return QueryResult{.command_tag = "DROP SCHEMA"};
    }

    // Strip cross-schema extended statistics belonging to any dropped schema
    // from surviving external tables before dropping tables/schemas.
    for (const auto& ext_tbl : ext_stat_tables) {
      if (in_tids.contains(ext_tbl->table_id)) {
        continue;
      }
      auto cur_r = catalog->GetTableById(ext_tbl->table_id);
      if (!cur_r.ok() || cur_r.value() == nullptr) {
        continue;
      }
      TableCatalogEntry updated = *cur_r.value();
      std::erase_if(updated.extended_stats, [&](const ExtendedStatDef& def) {
        return drop_schema_set.contains(def.schema_name);
      });
      if (Status st = catalog->StageTableMutationInTxn(
              txn_id, sp_depth,
              std::make_shared<const TableCatalogEntry>(std::move(updated)), {});
          !st.ok()) {
        return st;
      }
    }

    // `DROP SCHEMA ... CASCADE` teardown order:
    //   1. Drop all internal views plus all external views transitively
    //      depending on any dropped table or view (reverse topological order).
    //   2. Strip referencing FKs on surviving external child tables and
    //      cross-table FKs between co-dropped tables.
    //   3. Drop all tables in the dropped schemas (also drops owned sequences).
    //   4. Drop all remaining standalone sequences in the dropped schemas.
    //   5. Drop the schemas themselves.
    for (const auto& tbl : in_tables) {
      for (const auto& dep_view :
           catalog->ListDependentViewsOfTable(tbl->table_id)) {
        seed_views.push_back(dep_view);
      }
    }
    const auto views_to_drop =
        session_detail::CollectTransitiveDependentViewsReverseTopo(*catalog,
                                                                   seed_views);
    for (const auto& v : views_to_drop) {
      if (Status st = catalog->DropViewInTxn(v->schema_name, v->view_name,
                                             /*if_exists=*/false, txn_id,
                                             sp_depth);
          !st.ok()) {
        return st;
      }
    }

    std::unordered_set<uint32_t> external_children_to_strip;
    for (const auto& tbl : in_tables) {
      for (const auto& [child_tbl, fk] :
           catalog->ListReferencingForeignKeys(tbl->table_id)) {
        (void)fk;
        if (!in_tids.contains(child_tbl->table_id)) {
          external_children_to_strip.insert(child_tbl->table_id);
        }
      }
    }

    for (uint32_t child_tid : external_children_to_strip) {
      auto c_res = catalog->GetTableById(child_tid);
      if (!c_res.ok()) {
        continue;
      }
      TableCatalogEntry updated = *c_res.value();
      std::erase_if(updated.foreign_keys, [&](const ForeignKeyConstraintDef& f) {
        return in_tids.contains(f.ref_table_id);
      });
      if (Status st = catalog->StageTableMutationInTxn(
              txn_id, sp_depth,
              std::make_shared<const TableCatalogEntry>(std::move(updated)), {});
          !st.ok()) {
        return st;
      }
    }

    if (in_tables.size() > 1) {
      for (const auto& tbl : in_tables) {
        bool has_cross_drop_fk = false;
        for (const ForeignKeyConstraintDef& fk : tbl->foreign_keys) {
          if (fk.ref_table_id != tbl->table_id &&
              in_tids.contains(fk.ref_table_id)) {
            has_cross_drop_fk = true;
            break;
          }
        }
        if (has_cross_drop_fk) {
          TableCatalogEntry updated = *tbl;
          std::erase_if(updated.foreign_keys,
                        [&](const ForeignKeyConstraintDef& f) {
                          return in_tids.contains(f.ref_table_id);
                        });
          if (Status st = catalog->StageTableMutationInTxn(
                  txn_id, sp_depth,
                  std::make_shared<const TableCatalogEntry>(std::move(updated)),
                  {});
              !st.ok()) {
            return st;
          }
        }
      }
    }

    for (const auto& tbl : in_tables) {
      if (Status st = catalog->DropTableInTxn(tbl->schema_name, tbl->table_name,
                                              /*if_exists=*/false, txn_id,
                                              sp_depth);
          !st.ok()) {
        return st;
      }
    }

    for (const std::string& sch : schemas_to_drop) {
      for (const SequenceCatalogEntry& seq :
           catalog->ListSequencesInSchema(sch)) {
        if (Status st = catalog->DropSequenceInTxn(
                seq.schema_name, seq.seq_name, /*if_exists=*/false, txn_id,
                sp_depth);
            !st.ok()) {
          return st;
        }
      }
    }

    for (const std::string& sch : schemas_to_drop) {
      for (const auto& ct : catalog->ListCompositeTypesInSchema(sch)) {
        if (ct == nullptr) continue;
        if (Status st = catalog->DropCompositeTypeInTxn(
                ct->schema_name, ct->type_name, /*if_exists=*/true,
                /*cascade=*/true, txn_id, sp_depth);
            !st.ok()) {
          return st;
        }
      }
    }

    for (const std::string& sch : schemas_to_drop) {
      if (Status st = catalog->DropSchemaInTxn(sch, /*if_exists=*/false, txn_id,
                                               sp_depth);
          !st.ok()) {
        return st;
      }
    }

    return QueryResult{.command_tag = "DROP SCHEMA"};
  }

  // ---------------------------------------------------------------------------
  // `CREATE TYPE [schema.]name AS (f1 T1, ...)`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_TYPE) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& create = static_cast<const BoundCreateType&>(*bound_res.value());
    auto res = catalog->CreateCompositeTypeInTxn(create.request, txn_id,
                                                 sp_depth);
    if (!res.ok()) {
      return res.status();
    }
    return QueryResult{.command_tag = "CREATE TYPE"};
  }

  // ---------------------------------------------------------------------------
  // `DROP TYPE [IF EXISTS] [schema.]t1 [, t2 ...] [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_TYPE) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop = static_cast<const BoundDropType&>(*bound_res.value());
    for (const auto& t : drop.targets) {
      if (Status st = catalog->DropCompositeTypeInTxn(
              t.schema_name, t.type_name, drop.if_exists, drop.cascade, txn_id,
              sp_depth);
          !st.ok()) {
        return st;
      }
    }
    return QueryResult{.command_tag = "DROP TYPE"};
  }

  // ---------------------------------------------------------------------------
  // `ALTER SCHEMA old_name RENAME TO new_name`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::ALTER_SCHEMA) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& alt = static_cast<const BoundAlterSchema&>(*bound_res.value());
    if (Status st = catalog->RenameSchemaInTxn(alt.old_name, alt.new_name,
                                               txn_id, sp_depth);
        !st.ok()) {
      return st;
    }
    return QueryResult{.command_tag = "ALTER SCHEMA"};
  }

  // ---------------------------------------------------------------------------
  // `CREATE [OR REPLACE] VIEW [schema.]view_name [(cols...)] AS <SelectStmt>`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_VIEW) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& create = static_cast<const BoundCreateView&>(*bound_res.value());
    auto view_res =
        catalog->CreateViewInTxn(create.request, txn_id, sp_depth);
    if (!view_res.ok()) {
      return view_res.status();
    }
    return QueryResult{.command_tag = "CREATE VIEW"};
  }

  // ---------------------------------------------------------------------------
  // `CREATE STATISTICS [IF NOT EXISTS] [[schema.]name] [(kinds)] ON ...`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_STATISTICS) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& create =
        static_cast<const BoundCreateStatistics&>(*bound_res.value());
    auto id_res =
        catalog->CreateExtendedStatInTxn(create.request, txn_id, sp_depth);
    if (!id_res.ok()) {
      return id_res.status();
    }
    return QueryResult{.command_tag = "CREATE STATISTICS"};
  }

  // ---------------------------------------------------------------------------
  // `DROP STATISTICS [IF EXISTS] [schema.]s1 [, s2 ...] [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_STATISTICS) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop =
        static_cast<const BoundDropStatistics&>(*bound_res.value());
    for (const auto& [sch, sname] : drop.targets) {
      if (Status st = catalog->DropExtendedStatInTxn(
              sch, sname, drop.if_exists, txn_id, sp_depth);
          !st.ok()) {
        return st;
      }
    }
    return QueryResult{.command_tag = "DROP STATISTICS"};
  }

  // ---------------------------------------------------------------------------
  // `DROP VIEW [IF EXISTS] v1 [, v2 ...] [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_VIEW) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop = static_cast<const BoundDropView&>(*bound_res.value());

    std::vector<std::shared_ptr<const ViewCatalogEntry>> drop_views;
    std::unordered_set<uint32_t> drop_vids;
    for (const auto& [sch, vname] : drop.targets) {
      auto v_res = catalog->GetView(sch, vname);
      if (!v_res.ok()) {
        if (drop.if_exists &&
            v_res.status().sql_state() == SqlState::UNDEFINED_TABLE) {
          continue;
        }
        return v_res.status();
      }
      if (drop_vids.insert(v_res.value()->view_id).second) {
        drop_views.push_back(v_res.value());
      }
    }

    if (drop_views.empty()) {
      return QueryResult{.command_tag = "DROP VIEW"};
    }

    // Under `RESTRICT`, reject if any surviving view outside `drop_vids`
    // depends on any target view.
    if (!drop.cascade) {
      for (const auto& v : drop_views) {
        for (const auto& dep : catalog->ListDependentViewsOfView(v->view_id)) {
          if (!drop_vids.contains(dep->view_id)) {
            return Status::Errorf(
                SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
                "cannot drop view \"{}\" because view \"{}\" depends on it",
                v->view_name, dep->view_name);
          }
        }
      }
    }

    // Post-order DFS handles both `CASCADE` (including external transitive
    // dependents) and multi-view `DROP VIEW v1, v2` regardless of listed order.
    const auto ordered_drops =
        session_detail::CollectTransitiveDependentViewsReverseTopo(*catalog,
                                                                   drop_views);
    for (const auto& v : ordered_drops) {
      if (!drop.cascade && !drop_vids.contains(v->view_id)) {
        continue;
      }
      if (Status st = catalog->DropViewInTxn(v->schema_name, v->view_name,
                                             /*if_exists=*/false, txn_id,
                                             sp_depth);
          !st.ok()) {
        return st;
      }
    }

    return QueryResult{.command_tag = "DROP VIEW"};
  }

  // ---------------------------------------------------------------------------
  // `ALTER VIEW [IF EXISTS] [schema.]view_name RENAME TO new_name`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::ALTER_VIEW) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& alt = static_cast<const BoundAlterView&>(*bound_res.value());
    if (alt.if_exists &&
        !catalog->GetView(alt.schema_name, alt.view_name).ok()) {
      return QueryResult{.command_tag = "ALTER VIEW"};
    }
    if (Status st = catalog->RenameViewInTxn(alt.schema_name, alt.view_name,
                                             alt.new_name, txn_id, sp_depth);
        !st.ok()) {
      return st;
    }
    return QueryResult{.command_tag = "ALTER VIEW"};
  }

  // ---------------------------------------------------------------------------
  // `ALTER TABLE` (delegated to `session_alter_table.cpp` in Task 4)
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::ALTER_TABLE) {
    return ExecuteAlterTableTxn(static_cast<const ast::AlterTableStmt&>(stmt),
                                txn, exec_ctx);
  }

  // ---------------------------------------------------------------------------
  // `CREATE TABLE [IF NOT EXISTS] t [(cols)] AS <query> [WITH [NO] DATA]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::CREATE_TABLE_AS) {
    const auto& ctas = static_cast<const ast::CreateTableAsStmt&>(stmt);
    if (ctas.table_name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
    }
    if (ctas.schema_name == "pg_catalog") {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "cannot create table in system catalog schema \"pg_catalog\"");
    }

    auto schema_res = catalog->ResolveCreationSchema(ctas.schema_name);
    if (!schema_res.ok()) {
      return schema_res.status();
    }
    const std::string schema = std::move(schema_res).value();

    // PostgreSQL semantics: `CREATE TABLE IF NOT EXISTS` skips BOTH table
    // creation AND query execution when the relation already exists.
    if (catalog->RelationNameExists(schema, ctas.table_name)) {
      if (ctas.if_not_exists) {
        return QueryResult{.command_tag = "SELECT 0"};
      }
      return Status::Error(SqlState::DUPLICATE_TABLE,
                           "relation \"" + ctas.table_name + "\" already exists");
    }

    if (ctas.query == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "CREATE TABLE AS missing query");
    }
    auto bound_query_res = Binder::Bind(*ctas.query, *catalog);
    if (!bound_query_res.ok()) {
      return bound_query_res.status();
    }
    std::unique_ptr<BoundSelect> bound_sel(
        static_cast<BoundSelect*>(bound_query_res.value().release()));

    if (bound_sel->select_list.empty()) {
      return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                           "CREATE TABLE AS query returned zero columns");
    }
    if (ctas.col_names.size() > bound_sel->select_list.size()) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "CREATE TABLE specifies more column names than columns");
    }

    CreateTableRequest create_req;
    create_req.schema_name = schema;
    create_req.table_name = ctas.table_name;
    create_req.if_not_exists = ctas.if_not_exists;
    create_req.columns.reserve(bound_sel->select_list.size());

    std::unordered_set<std::string> seen_cols;
    for (size_t i = 0; i < bound_sel->select_list.size(); ++i) {
      std::string col_name = (i < ctas.col_names.size())
                                 ? ctas.col_names[i]
                                 : bound_sel->select_list[i].name;
      if (col_name.empty()) {
        col_name = "?column?";
      }
      if (!seen_cols.insert(col_name).second) {
        return Status::Error(SqlState::DUPLICATE_COLUMN,
                             "column \"" + col_name +
                                 "\" specified more than once");
      }

      LogicalType col_type = bound_sel->select_list[i].expr->return_type;
      if (col_type.id == TypeId::SQL_NULL || col_type.id == TypeId::INVALID) {
        // PostgreSQL resolves untyped `NULL` columns in CTAS to `TEXT`.
        col_type = LogicalType{TypeId::TEXT};
      }
      create_req.columns.push_back(ColumnDef{static_cast<uint32_t>(i),
                                             std::move(col_name), col_type,
                                             /*nullable=*/true});
    }

    auto new_tbl_res =
        catalog->CreateTableInTxn(create_req, txn_id, txn->savepoint_depth());
    if (!new_tbl_res.ok()) {
      return new_tbl_res.status();
    }

    if (ctas.skip_data) {
      return QueryResult{.command_tag = "SELECT 0"};
    }

    // Pipe the bound `SELECT` directly through `Planner -> Optimizer ->
    // PhysicalInsert` into the newly staged table.
    BoundInsert ins;
    ins.table = new_tbl_res.value();
    ins.column_indices.reserve(bound_sel->select_list.size());
    for (size_t i = 0; i < bound_sel->select_list.size(); ++i) {
      ins.column_indices.push_back(static_cast<uint32_t>(i));
    }
    ins.source_query = std::move(bound_sel);

    auto physical_res = session_detail::BuildPhysicalPlan(
        ins, BuildOptimizerContext(catalog, txn->read_ts()));
    if (!physical_res.ok()) {
      return physical_res.status();
    }
    ExecContext effective_ctx = session_detail::BuildEffectiveExecContext(
        exec_ctx, activity_.get(),
        (db_ != nullptr) ? db_->session_registry() : nullptr,
        gucs_.effective.lock_timeout_ms, &seq_state_,
        (db_ != nullptr) ? db_->memory_manager() : nullptr,
        gucs_.effective.optimizer.work_mem_bytes,
        (db_ != nullptr) ? std::string_view(db_->spill_dir())
                         : std::string_view{},
        (db_ != nullptr) ? db_->parallel_executor() : nullptr,
        gucs_.effective.optimizer.max_parallel_workers,
        gucs_.effective.optimizer.toggles.enable_runtime_filter,
        gucs_.effective.enable_aqe,
        gucs_.effective.optimizer.cost.min_parallel_rows,
        gucs_.effective.optimizer.toggles.enable_hashjoin,
        gucs_.effective.optimizer.toggles.enable_seqscan,
        gucs_.effective.enable_spill_compression,
        (db_ != nullptr) ? db_->olap_gate() : nullptr);

    auto exec_res = session_detail::ExecutePhysicalPlanInTxn(
        *physical_res.value(), txn, catalog, /*collect_telemetry=*/false,
        &effective_ctx, nullptr);
    if (!exec_res.ok()) {
      return exec_res.status();
    }

    const uint64_t rows = exec_res.value()->rows_affected();
    QueryResult res;
    res.command_tag = fmt::format("SELECT {}", rows);
    res.rows_affected = rows;
    return res;
  }

  // ---------------------------------------------------------------------------
  // `DROP TABLE [IF EXISTS] t1 [, t2 ...] [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_TABLE) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop = static_cast<const BoundDropTable&>(*bound_res.value());

    std::vector<std::shared_ptr<const TableCatalogEntry>> drop_tables;
    std::unordered_set<uint32_t> drop_tids;
    for (const auto& [sch, tbl_name] : drop.targets) {
      auto t_res = catalog->GetTable(sch, tbl_name);
      if (!t_res.ok()) {
        if (drop.if_exists &&
            t_res.status().sql_state() == SqlState::UNDEFINED_TABLE) {
          continue;
        }
        return t_res.status();
      }
      if (drop_tids.insert(t_res.value()->table_id).second) {
        drop_tables.push_back(t_res.value());
      }
    }

    // Audit dependent views across all target tables (`RESTRICT` rejects
    // `2BP01`; `CASCADE` collects direct seeds for reverse-topological drop).
    std::vector<std::shared_ptr<const ViewCatalogEntry>> direct_dep_views;
    for (const auto& tbl : drop_tables) {
      for (const auto& dep_view :
           catalog->ListDependentViewsOfTable(tbl->table_id)) {
        if (!drop.cascade) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop table \"{}\" because view \"{}\" depends on it",
              tbl->table_name, dep_view->view_name);
        }
        direct_dep_views.push_back(dep_view);
      }
    }

    // Collect referencing FKs from tables outside `drop_tids` (and strip FKs
    // between tables inside `drop_tids` so multi-table `DROP TABLE p, c` works
    // in any order).
    std::unordered_set<uint32_t> surviving_children_to_strip;
    for (const auto& tbl : drop_tables) {
      for (const auto& [child_tbl, fk] :
           catalog->ListReferencingForeignKeys(tbl->table_id)) {
        if (drop_tids.contains(child_tbl->table_id)) {
          continue;
        }
        if (!drop.cascade) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop table \"{}\" because constraint \"{}\" on table "
              "\"{}\" depends on it",
              tbl->table_name, fk.name, child_tbl->table_name);
        }
        surviving_children_to_strip.insert(child_tbl->table_id);
      }
    }

    // Under `CASCADE`, drop all transitively dependent views in reverse
    // topological order before stripping FKs and dropping base tables.
    if (!direct_dep_views.empty()) {
      const auto ordered_views =
          session_detail::CollectTransitiveDependentViewsReverseTopo(
              *catalog, direct_dep_views);
      for (const auto& v : ordered_views) {
        if (Status st = catalog->DropViewInTxn(v->schema_name, v->view_name,
                                               /*if_exists=*/false, txn_id,
                                               sp_depth);
            !st.ok()) {
          return st;
        }
      }
    }

    // Under `CASCADE`, remove referencing FKs from surviving child tables first
    // (PostgreSQL drops the FK constraint on child, NOT the child table itself).
    for (uint32_t child_tid : surviving_children_to_strip) {
      auto c_res = catalog->GetTableById(child_tid);
      if (!c_res.ok()) {
        continue;
      }
      TableCatalogEntry updated = *c_res.value();
      std::erase_if(updated.foreign_keys, [&](const ForeignKeyConstraintDef& f) {
        return drop_tids.contains(f.ref_table_id);
      });
      if (Status st = catalog->StageTableMutationInTxn(
              txn_id, txn->savepoint_depth(),
              std::make_shared<const TableCatalogEntry>(std::move(updated)), {});
          !st.ok()) {
        return st;
      }
    }

    // Strip internal FKs between co-dropped tables before calling `DropTableInTxn`
    // so `DROP TABLE parent, child` succeeds regardless of listed order.
    if (drop_tables.size() > 1) {
      for (const auto& tbl : drop_tables) {
        bool has_cross_drop_fk = false;
        for (const ForeignKeyConstraintDef& fk : tbl->foreign_keys) {
          if (fk.ref_table_id != tbl->table_id &&
              drop_tids.contains(fk.ref_table_id)) {
            has_cross_drop_fk = true;
            break;
          }
        }
        if (has_cross_drop_fk) {
          TableCatalogEntry updated = *tbl;
          std::erase_if(updated.foreign_keys,
                        [&](const ForeignKeyConstraintDef& f) {
                          return drop_tids.contains(f.ref_table_id);
                        });
          if (Status st = catalog->StageTableMutationInTxn(
                  txn_id, txn->savepoint_depth(),
                  std::make_shared<const TableCatalogEntry>(std::move(updated)),
                  {});
              !st.ok()) {
            return st;
          }
        }
      }
    }

    for (const auto& tbl : drop_tables) {
      if (Status st = catalog->DropTableInTxn(tbl->schema_name, tbl->table_name,
                                              /*if_exists=*/false, txn_id,
                                              txn->savepoint_depth());
          !st.ok()) {
        return st;
      }
    }

    return QueryResult{.command_tag = "DROP TABLE"};
  }

  // ---------------------------------------------------------------------------
  // `DROP INDEX [IF EXISTS] idx [RESTRICT | CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::DROP_INDEX) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& drop_idx =
        static_cast<const BoundDropIndex&>(*bound_res.value());

    if (drop_idx.cascade) {
      if (auto idx_res =
              catalog->GetIndex(drop_idx.schema_name, drop_idx.index_name);
          idx_res.ok() && !idx_res.value().is_constraint &&
          idx_res.value().is_unique) {
        const IndexCatalogEntry& idx = idx_res.value();
        auto owner_res = catalog->GetTableById(idx.table_id);
        if (owner_res.ok()) {
          const TableCatalogEntry& owner = *owner_res.value();
          std::unordered_map<uint32_t, std::unordered_set<uint32_t>>
              fks_to_drop_by_child;
          for (const auto& [child_tbl, fk] :
               catalog->ListReferencingForeignKeys(owner.table_id)) {
            if (!Catalog::HasCoveringUniqueKey(owner, fk.ref_col_ids,
                                               /*excluded_index_id=*/idx.index_id)) {
              fks_to_drop_by_child[child_tbl->table_id].insert(fk.fk_id);
            }
          }
          for (const auto& [child_tid, fk_ids] : fks_to_drop_by_child) {
            auto c_res = catalog->GetTableById(child_tid);
            if (!c_res.ok()) continue;
            TableCatalogEntry updated = *c_res.value();
            std::erase_if(updated.foreign_keys,
                          [&](const ForeignKeyConstraintDef& f) {
                            return fk_ids.contains(f.fk_id);
                          });
            if (Status st = catalog->StageTableMutationInTxn(
                    txn_id, txn->savepoint_depth(),
                    std::make_shared<const TableCatalogEntry>(
                        std::move(updated)),
                    {});
                !st.ok()) {
              return st;
            }
          }
        }
      }
    }

    if (Status st = catalog->DropIndexInTxn(
            drop_idx.schema_name, drop_idx.index_name, drop_idx.if_exists,
            txn_id, txn->savepoint_depth());
        !st.ok()) {
      return st;
    }
    return QueryResult{.command_tag = "DROP INDEX"};
  }

  // ---------------------------------------------------------------------------
  // `TRUNCATE [TABLE] t1 [, t2 ...] [RESTART|CONTINUE IDENTITY] [RESTRICT|CASCADE]`
  // ---------------------------------------------------------------------------
  if (stmt.kind == ast::StmtKind::TRUNCATE) {
    auto bound_res = Binder::Bind(stmt, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    const auto& trunc = static_cast<const BoundTruncate&>(*bound_res.value());

    std::vector<uint32_t> target_order;
    std::unordered_set<uint32_t> target_set;
    for (const auto& [sch, tbl_name] : trunc.targets) {
      auto t_res = catalog->GetTable(sch, tbl_name);
      if (!t_res.ok()) {
        return t_res.status();
      }
      if (target_set.insert(t_res.value()->table_id).second) {
        target_order.push_back(t_res.value()->table_id);
      }
    }

    // Enforce FK `RESTRICT` or BFS-expand transitive children under `CASCADE`.
    for (size_t qi = 0; qi < target_order.size(); ++qi) {
      const uint32_t parent_tid = target_order[qi];
      for (const auto& [child_tbl, fk] :
           catalog->ListReferencingForeignKeys(parent_tid)) {
        (void)fk;
        if (target_set.contains(child_tbl->table_id)) {
          continue;
        }
        if (!trunc.cascade) {
          auto p_res = catalog->GetTableById(parent_tid);
          const std::string pname =
              p_res.ok() ? p_res.value()->table_name : std::string{};
          return Status::Errorf(
              SqlState::FEATURE_NOT_SUPPORTED,
              "cannot truncate a table referenced in a foreign key constraint "
              "(table \"{}\" references \"{}\")",
              child_tbl->table_name, pname);
        }
        target_set.insert(child_tbl->table_id);
        target_order.push_back(child_tbl->table_id);
      }
    }

    // Under `REPEATABLE READ` / `SERIALIZABLE`, reject if any target table has
    // committed writes newer than `txn->read_ts()` (`40001`).
    for (uint32_t tid : target_order) {
      auto post_res = catalog->HasPostSnapshotCommittedWrites(tid, *txn);
      if (!post_res.ok()) {
        return post_res.status();
      }
      if (post_res.value()) {
        return Status::Error(
            SqlState::SERIALIZATION_FAILURE,
            "could not serialize access due to concurrent update on table "
            "during TRUNCATE");
      }
    }

    // Buffer MVCC tombstones for all live rows and secondary/unique index keys,
    // invalidate optimizer stats, and transactionally restart owned sequences.
    for (uint32_t tid : target_order) {
      auto tbl_res = catalog->GetTableById(tid);
      if (!tbl_res.ok()) {
        return tbl_res.status();
      }
      const TableCatalogEntry& tbl = *tbl_res.value();

      // Snapshot compatibility guard (row-rewritten table check).
      if (Status st = Catalog::CheckTableSnapshotCompatible(tbl, *txn);
          !st.ok()) {
        return st;
      }

      const std::string tbl_prefix = KeyCodec::EncodeTablePrefix(tid);
      auto iter = txn->ScanPrefix(tbl_prefix);
      if (!iter) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "TRUNCATE failed to open table scan iterator");
      }
      for (; iter->Valid(); iter->Next()) {
        if (Status st = txn->BufferDelete(std::string(iter->LogicalKey()));
            !st.ok()) {
          return st;
        }
      }
      if (!iter->status().ok()) {
        return iter->status();
      }

      for (const IndexCatalogEntry& idx : tbl.indexes) {
        const std::string idx_prefix =
            KeyCodec::EncodeIndexPrefix(tid, idx.index_id);
        auto idx_iter = txn->ScanPrefix(idx_prefix);
        if (!idx_iter) {
          return Status::Error(SqlState::INTERNAL_ERROR,
                               "TRUNCATE failed to open index scan iterator");
        }
        for (; idx_iter->Valid(); idx_iter->Next()) {
          if (Status st =
                  txn->BufferDelete(std::string(idx_iter->LogicalKey()));
              !st.ok()) {
            return st;
          }
        }
        if (!idx_iter->status().ok()) {
          return idx_iter->status();
        }
      }

      if (Status st =
              catalog->ClearTableStatsInTxn(tid, txn_id, txn->savepoint_depth());
          !st.ok()) {
        return st;
      }

      if (trunc.restart_identity) {
        for (const SequenceCatalogEntry& seq : catalog->ListOwnedSequences(tid)) {
          AlterSequenceRequest sreq;
          sreq.schema_name = seq.schema_name;
          sreq.seq_name = seq.seq_name;
          sreq.has_restart = true;
          if (Status st = catalog->AlterSequenceInTxn(
                  sreq, txn_id, txn->savepoint_depth());
              !st.ok()) {
            return st;
          }
        }
      }
    }

    return QueryResult{.command_tag = "TRUNCATE TABLE"};
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Session::ExecuteUnifiedDdlBody unexpected statement");
}

Result<QueryResult> Session::ExecuteDdl(const ast::Statement& stmt,
                                        const ExecContext* exec_ctx) {
  Catalog* catalog = db_->catalog();
  TxnManager* txn_mgr = db_->txn_manager();
  const auto t0 = std::chrono::steady_clock::now();

  auto elapsed_ms = [&t0]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };

  // Acquire `AccessExclusiveLock` MDL strictly on the target table/index-name
  // resources under a temporary `owner_id` so DDL on disjoint tables executes
  // concurrently while same-table DML/SELECT/DDL serializes cleanly. Lock
  // order: `LockManager::State::mu` -> `Catalog::cache_mu_` -> `Active Leader`.
  const uint64_t owner_id = txn_mgr->AllocateLockOwnerId();
  ScopedLockOwnerGuard owner_guard(txn_mgr->lock_manager(), owner_id);
  if (Status mdl_st = AcquireStatementMdl(owner_id, stmt); !mdl_st.ok()) {
    return mdl_st;
  }

  // Unified transactional DDL path: `DROP TABLE` (multi-table + CASCADE),
  // `DROP INDEX` (CASCADE), `TRUNCATE`, `CREATE TABLE AS`, and `ALTER TABLE`
  // wrap themselves in one implicit `Transaction` adopting `owner_id` so
  // standalone and explicit-transaction execution share identical atomic logic.
  if (UsesUnifiedTransactionalDdl(stmt.kind)) {
    std::unique_ptr<Transaction> txn = txn_mgr->Begin(
        IsolationLevel::READ_COMMITTED, AccessMode::READ_WRITE,
        /*deferrable=*/false, conn_id_, owner_id);
    if (!txn) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session::ExecuteDdl failed to begin implicit txn");
    }
    owner_guard.Disarm();
    last_txn_id_ = txn->txn_id();

    Result<QueryResult> body_res = Status::Error(SqlState::INTERNAL_ERROR, "");
    {
      ScopedCatalogTxnView view(txn->txn_id());
      body_res = ExecuteUnifiedDdlBody(stmt, txn.get(), exec_ctx);
    }
    if (!body_res.ok()) {
      catalog->AbortTxnOverlay(txn->txn_id());
      txn_mgr->Abort(txn.get());
      return body_res.status();
    }

    if (Status stmt_st = txn->CommitStatement(); !stmt_st.ok()) {
      catalog->AbortTxnOverlay(txn->txn_id());
      txn_mgr->Abort(txn.get());
      return stmt_st;
    }
    if (Status commit_st = txn_mgr->Commit(txn.get(), catalog);
        !commit_st.ok()) {
      catalog->AbortTxnOverlay(txn->txn_id());
      txn_mgr->Abort(txn.get());
      return commit_st;
    }

    return body_res;
  }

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
                                         drop.if_exists, txn_mgr);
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
      if (Status st = catalog->DropIndex(drop_idx.schema_name,
                                         drop_idx.index_name,
                                         drop_idx.if_exists, txn_mgr);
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

    case BoundStmtKind::CREATE_SEQUENCE: {
      const auto& create_seq = static_cast<const BoundCreateSequence&>(bound);
      auto seq_res = catalog->CreateSequence(create_seq.request);
      if (!seq_res.ok()) {
        return seq_res.status();
      }
      spdlog::info(
          "ddl_create_sequence conn_id={} schema={} seq={} elapsed_ms={:.2f}",
          conn_id_, create_seq.request.schema_name, create_seq.request.seq_name,
          elapsed_ms());
      return QueryResult{.command_tag = "CREATE SEQUENCE"};
    }

    case BoundStmtKind::ALTER_SEQUENCE: {
      const auto& alter_seq = static_cast<const BoundAlterSequence&>(bound);
      if (Status st = catalog->AlterSequence(alter_seq.request); !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_alter_sequence conn_id={} schema={} seq={} elapsed_ms={:.2f}",
          conn_id_, alter_seq.request.schema_name, alter_seq.request.seq_name,
          elapsed_ms());
      return QueryResult{.command_tag = "ALTER SEQUENCE"};
    }

    case BoundStmtKind::DROP_SEQUENCE: {
      const auto& drop_seq = static_cast<const BoundDropSequence&>(bound);
      if (Status st = catalog->DropSequence(drop_seq.schema_name,
                                            drop_seq.seq_name,
                                            drop_seq.if_exists);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_sequence conn_id={} schema={} seq={} if_exists={} "
          "elapsed_ms={:.2f}",
          conn_id_, drop_seq.schema_name, drop_seq.seq_name, drop_seq.if_exists,
          elapsed_ms());
      return QueryResult{.command_tag = "DROP SEQUENCE"};
    }

    default:
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Session::ExecuteDdl encountered non-DDL statement");
  }
}

Result<QueryResult> Session::ExecuteDdlInTxn(const ast::Statement& stmt,
                                             const ExecContext* exec_ctx) {
  if (db_ == nullptr || db_->catalog() == nullptr || !active_txn_) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "Session::ExecuteDdlInTxn called without active transaction");
  }

  Catalog* catalog = db_->catalog();
  const uint64_t txn_id = active_txn_->txn_id();
  const size_t sp_depth = active_txn_->savepoint_depth();
  const auto t0 = std::chrono::steady_clock::now();

  auto elapsed_ms = [&t0]() {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - t0)
        .count();
  };

  if (UsesUnifiedTransactionalDdl(stmt.kind)) {
    // Capture an internal statement savepoint so any mid-statement failure
    // (e.g., CTAS `1/0` after `CreateTableInTxn`, or multi-action `ALTER TABLE`
    // failing on action 2) rolls back BOTH `TxnCatalogOverlay` and
    // `TxnWriteBuffer` to the exact pre-statement state while keeping user
    // savepoints intact.
    constexpr std::string_view kInternalSp = "__rocksql_internal_ddl_stmt";
    const size_t internal_sp_idx = active_txn_->savepoint_depth();
    active_txn_->Savepoint(std::string(kInternalSp));
    catalog->OnTxnSavepoint(txn_id);

    auto body_res = ExecuteUnifiedDdlBody(stmt, active_txn_.get(), exec_ctx);
    if (!body_res.ok()) {
      active_txn_->RollbackStatement();
      (void)active_txn_->RollbackToSavepoint(kInternalSp);
      catalog->OnTxnRollbackToSavepoint(txn_id, internal_sp_idx);
      (void)active_txn_->ReleaseSavepoint(kInternalSp);
      catalog->OnTxnReleaseSavepoint(txn_id, internal_sp_idx);
      return body_res.status();
    }

    if (Status stmt_st = active_txn_->CommitStatement(); !stmt_st.ok()) {
      active_txn_->RollbackStatement();
      (void)active_txn_->RollbackToSavepoint(kInternalSp);
      catalog->OnTxnRollbackToSavepoint(txn_id, internal_sp_idx);
      (void)active_txn_->ReleaseSavepoint(kInternalSp);
      catalog->OnTxnReleaseSavepoint(txn_id, internal_sp_idx);
      return stmt_st;
    }

    (void)active_txn_->ReleaseSavepoint(kInternalSp);
    catalog->OnTxnReleaseSavepoint(txn_id, internal_sp_idx);
    return body_res;
  }

  // Per-object `AccessExclusiveLock` MDL is already held under `txn_id`, and
  // `Binder::Bind` observes `Catalog`'s per-transaction `txn_overlays_[txn_id]`
  // transparently via `ScopedCatalogTxnView`.
  auto bound_res = Binder::Bind(stmt, *catalog);
  if (!bound_res.ok()) {
    return bound_res.status();
  }

  const BoundStatement& bound = *bound_res.value();
  switch (bound.kind) {
    case BoundStmtKind::CREATE_TABLE: {
      const auto& create = static_cast<const BoundCreateTable&>(bound);
      auto tbl_res =
          catalog->CreateTableInTxn(create.request, txn_id, sp_depth);
      if (!tbl_res.ok()) {
        return tbl_res.status();
      }
      spdlog::info(
          "ddl_create_table conn_id={} txn_id={} in_txn=true schema={} "
          "table={} cols={} elapsed_ms={:.2f}",
          conn_id_, txn_id, create.request.schema_name,
          create.request.table_name, create.request.columns.size(),
          elapsed_ms());
      return QueryResult{.command_tag = "CREATE TABLE"};
    }

    case BoundStmtKind::DROP_TABLE: {
      const auto& drop = static_cast<const BoundDropTable&>(bound);
      if (Status st = catalog->DropTableInTxn(
              drop.schema_name, drop.table_name, drop.if_exists, txn_id,
              sp_depth);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_table conn_id={} txn_id={} in_txn=true schema={} "
          "table={} if_exists={} elapsed_ms={:.2f}",
          conn_id_, txn_id, drop.schema_name, drop.table_name, drop.if_exists,
          elapsed_ms());
      return QueryResult{.command_tag = "DROP TABLE"};
    }

    case BoundStmtKind::CREATE_INDEX: {
      const auto& create_idx = static_cast<const BoundCreateIndex&>(bound);
      auto idx_res = catalog->CreateIndexInTxn(
          create_idx.request, active_txn_.get(), sp_depth);
      if (!idx_res.ok()) {
        return idx_res.status();
      }
      spdlog::info(
          "ddl_create_index conn_id={} txn_id={} in_txn=true schema={} "
          "index={} table={} unique={} elapsed_ms={:.2f}",
          conn_id_, txn_id, create_idx.request.schema_name,
          create_idx.request.index_name, create_idx.request.table_name,
          create_idx.request.is_unique, elapsed_ms());
      return QueryResult{.command_tag = "CREATE INDEX"};
    }

    case BoundStmtKind::DROP_INDEX: {
      const auto& drop_idx = static_cast<const BoundDropIndex&>(bound);
      if (Status st = catalog->DropIndexInTxn(
              drop_idx.schema_name, drop_idx.index_name, drop_idx.if_exists,
              txn_id, sp_depth);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_index conn_id={} txn_id={} in_txn=true schema={} "
          "index={} if_exists={} elapsed_ms={:.2f}",
          conn_id_, txn_id, drop_idx.schema_name, drop_idx.index_name,
          drop_idx.if_exists, elapsed_ms());
      return QueryResult{.command_tag = "DROP INDEX"};
    }

    case BoundStmtKind::CREATE_SEQUENCE: {
      const auto& create_seq = static_cast<const BoundCreateSequence&>(bound);
      auto seq_res =
          catalog->CreateSequenceInTxn(create_seq.request, txn_id, sp_depth);
      if (!seq_res.ok()) {
        return seq_res.status();
      }
      spdlog::info(
          "ddl_create_sequence conn_id={} txn_id={} in_txn=true schema={} "
          "seq={} elapsed_ms={:.2f}",
          conn_id_, txn_id, create_seq.request.schema_name,
          create_seq.request.seq_name, elapsed_ms());
      return QueryResult{.command_tag = "CREATE SEQUENCE"};
    }

    case BoundStmtKind::ALTER_SEQUENCE: {
      const auto& alter_seq = static_cast<const BoundAlterSequence&>(bound);
      if (Status st =
              catalog->AlterSequenceInTxn(alter_seq.request, txn_id, sp_depth);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_alter_sequence conn_id={} txn_id={} in_txn=true schema={} "
          "seq={} elapsed_ms={:.2f}",
          conn_id_, txn_id, alter_seq.request.schema_name,
          alter_seq.request.seq_name, elapsed_ms());
      return QueryResult{.command_tag = "ALTER SEQUENCE"};
    }

    case BoundStmtKind::DROP_SEQUENCE: {
      const auto& drop_seq = static_cast<const BoundDropSequence&>(bound);
      if (Status st = catalog->DropSequenceInTxn(drop_seq.schema_name,
                                                 drop_seq.seq_name,
                                                 drop_seq.if_exists, txn_id,
                                                 sp_depth);
          !st.ok()) {
        return st;
      }
      spdlog::info(
          "ddl_drop_sequence conn_id={} txn_id={} in_txn=true schema={} "
          "seq={} if_exists={} elapsed_ms={:.2f}",
          conn_id_, txn_id, drop_seq.schema_name, drop_seq.seq_name,
          drop_seq.if_exists, elapsed_ms());
      return QueryResult{.command_tag = "DROP SEQUENCE"};
    }

    default:
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session::ExecuteDdlInTxn encountered non-DDL statement");
  }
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
  const ExecContext analyze_ctx = session_detail::BuildEffectiveExecContext(
      /*exec_ctx=*/nullptr, activity_.get(),
      (db_ != nullptr) ? db_->session_registry() : nullptr,
      gucs_.effective.lock_timeout_ms, &seq_state_,
      (db_ != nullptr) ? db_->memory_manager() : nullptr,
      gucs_.effective.optimizer.work_mem_bytes,
      (db_ != nullptr) ? std::string_view(db_->spill_dir())
                       : std::string_view{},
      /*parallel_executor=*/nullptr, /*max_parallel_workers=*/0,
      gucs_.effective.optimizer.toggles.enable_runtime_filter,
      gucs_.effective.enable_aqe,
      gucs_.effective.optimizer.cost.min_parallel_rows,
      gucs_.effective.optimizer.toggles.enable_hashjoin,
      gucs_.effective.optimizer.toggles.enable_seqscan,
      gucs_.effective.enable_spill_compression,
      (db_ != nullptr) ? db_->olap_gate() : nullptr);

  uint64_t total_rows = 0;
  size_t analyzed_tables = 0;

  // Executes the H9-a two-phase short-snapshot statistics refresh for one
  // table while the caller holds `SHARE_UPDATE_EXCLUSIVE` MDL:
  //   1. Snapshot `observed_mods` STRICTLY BEFORE `Begin()`.
  //   2. Phase 1 (`ScanAndSampleTable`) under a short `READ_ONLY`
  //      `REPEATABLE_READ` snapshot (WITHOUT adopting the caller's MDL
  //      `owner_id`), then IMMEDIATELY `Commit()` + `txn.reset()` so
  //      `OldestActiveReadTs()` advances before CPU work or WAL persistence.
  //   3. Phase 2 (`BuildTableStatsFromSample`) + `Catalog::UpdateTableStats`
  //      with zero active MVCC snapshot.
  auto analyze_one_table =
      [&](const std::shared_ptr<const TableCatalogEntry>& table) -> Status {
    if (!table) {
      return Status::Ok();
    }

    const uint64_t observed_mods =
        catalog->SnapshotTableModificationCount(table->table_id);

    std::unique_ptr<Transaction> txn =
        txn_mgr->Begin(IsolationLevel::REPEATABLE_READ, AccessMode::READ_ONLY,
                       /*deferrable=*/false, conn_id_);
    if (!txn) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "Session::ExecuteAnalyze failed to begin transaction");
    }
    last_txn_id_ = txn->txn_id();

    auto sample_res = ScanAndSampleTable(*txn, *table, &analyze_ctx);
    if (!sample_res.ok()) {
      txn_mgr->Abort(txn.get());
      txn.reset();
      return sample_res.status();
    }

    // Immediately unpin our MVCC snapshot in `ActiveTxnRegistry` before
    // CPU-bound MCV/histogram construction and synchronous `cf_meta` WAL
    // persistence so concurrent OLTP MVCC GC / `VACUUM` is never stalled.
    if (Status commit_st = txn_mgr->Commit(txn.get()); !commit_st.ok()) {
      txn_mgr->Abort(txn.get());
      txn.reset();
      return commit_st;
    }
    txn.reset();

    auto stats_res = BuildTableStatsFromSample(
        *table, std::move(sample_res.value()), &analyze_ctx);
    if (!stats_res.ok()) {
      return stats_res.status();
    }

    if (Status st = catalog->UpdateTableStats(stats_res.value(), observed_mods);
        !st.ok()) {
      return st;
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
          // Table was concurrently dropped before we started analyzing it.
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
        // acquiring MDL to defend against concurrent `DROP TABLE` / `RENAME` /
        // `SET SCHEMA`.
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
    const bool defer_mdl =
        ast_analyze && !inner_lock_free_admin &&
        session_default_txn_chars_.isolation_level ==
            IsolationLevel::SERIALIZABLE &&
        session_default_txn_chars_.access_mode == AccessMode::READ_ONLY &&
        session_default_txn_chars_.deferrable;

    if (defer_mdl) {
      if (activity_) {
        if (Status st = activity_->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      owned_txn = txn_mgr->Begin(session_default_txn_chars_.isolation_level,
                                 session_default_txn_chars_.access_mode,
                                 session_default_txn_chars_.deferrable,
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
        owned_txn = txn_mgr->Begin(session_default_txn_chars_.isolation_level,
                                   session_default_txn_chars_.access_mode,
                                   session_default_txn_chars_.deferrable,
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
    // `IN_TXN` `EXPLAIN ANALYZE`: acquire safe snapshot BEFORE acquiring MDL
    // for this statement so `DEFERRABLE` waits hold zero MDL locks, then bind
    // and optimize under the newly acquired `SHARE` MDL.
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

  // In `force_custom_plan` mode over Extended Query with bound parameters,
  // substitute concrete parameter values before optimization so `EXPLAIN`
  // displays the exact Custom Plan (e.g., prefix `LIKE $1` -> `IndexScan`).
  // In `auto` mode with `enable_psp_cache = on`, inspect parameter sensitivity
  // and pass selectivity-only `psp_sample_params` ONLY when the statement is
  // PSP-sensitive (preserving `$n` placeholders!), keeping non-sensitive and
  // `force_generic_plan` plans bit-identical to baseline `EXPLAIN`.
  OptimizerContext opt_ctx = BuildOptimizerContext(catalog, snapshot_read_ts);
  if (gucs_.effective.plan_cache_mode == PlanCacheMode::FORCE_CUSTOM_PLAN &&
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
  } else if (gucs_.effective.plan_cache_mode == PlanCacheMode::AUTO &&
             gucs_.effective.enable_psp_cache && exec_ctx != nullptr &&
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

  // `EXPLAIN ANALYZE`: execute the inner plan with per-operator telemetry inside
  // the active explicit transaction (leaving it open for subsequent COMMIT or
  // ROLLBACK) or inside the dedicated auto-commit transaction (committing DML
  // changes and releasing MDL/row locks upon completion).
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
      gucs_.effective.lock_timeout_ms, &seq_state_,
      (db_ != nullptr) ? db_->memory_manager() : nullptr,
      gucs_.effective.optimizer.work_mem_bytes,
      (db_ != nullptr) ? std::string_view(db_->spill_dir())
                       : std::string_view{},
      (db_ != nullptr) ? db_->parallel_executor() : nullptr,
      gucs_.effective.optimizer.max_parallel_workers,
      gucs_.effective.optimizer.toggles.enable_runtime_filter,
      gucs_.effective.enable_aqe,
      gucs_.effective.optimizer.cost.min_parallel_rows,
      gucs_.effective.optimizer.toggles.enable_hashjoin,
      gucs_.effective.optimizer.toggles.enable_seqscan,
      gucs_.effective.enable_spill_compression,
      (db_ != nullptr) ? db_->olap_gate() : nullptr);

  double elapsed_ms = 0.0;
  // Pass `discard_results = true` so `EXPLAIN ANALYZE` never buffers output
  // rows in `QueryResultSink` (0 result-buffer RAM even under tight caps).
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
