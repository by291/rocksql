// =============================================================================
// ddl/alter_table_executor.cpp — Constraint, Reloption & ALTER TABLE Dispatch
// =============================================================================
//
// Implements:
//   - Metadata-only table/column rename, default, and NOT NULL handlers.
//   - Constraint actions (`ADD CHECK`, `ADD UNIQUE`, `ADD FOREIGN KEY`,
//     `ADD PRIMARY KEY`, `DROP CONSTRAINT`).
//   - Native PAX columnar replica reloption management (`SET` / `RESET`).
//   - Public `ddl::ExecuteAlterTableStatement` multi-action coordinator.
// =============================================================================

#include "ddl/alter_table_executor.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/table_row_codec.hpp"
#include "columnar/columnar_manager.hpp"
#include "common/base/text_utils.hpp"
#include "common/obs/logging.hpp"
#include "ddl/alter_table_internal.hpp"
#include "ddl/ddl_partition_executor.hpp"
#include "execution/exec_context.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "plan/physical_expr.hpp"
#include "storage/key_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

namespace rocksql {
namespace {

using namespace ddl::alter_detail;

// =============================================================================
// Per-Action Handlers
// =============================================================================

// 1. `ALTER TABLE t RENAME TO new_name`
Status HandleRenameTable(const TableCatalogEntry& cur,
                         const ast::AlterTableAction& act, Catalog* catalog,
                         Transaction* txn, const ExecContext* exec_ctx,
                         std::string* current_table_name) {
  const CatalogView cat_view = exec_ctx->CatalogView();
  if (act.new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "new table name cannot be empty");
  }
  if (act.new_name == cur.table_name) {
    return Status::Ok();
  }
  if (auto dep_views = cat_view.ListDependentViewsOfTable(cur.table_id);
      !dep_views.empty()) {
    return Status::Errorf(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot rename table \"{}\" because view \"{}\" depends on it",
        cur.table_name, dep_views.front()->view_name);
  }
  if (auto dep_mvs = cat_view.ListDependentMatviewsOfTable(cur.table_id);
      !dep_mvs.empty()) {
    return Status::Errorf(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot rename table \"{}\" because materialized view \"{}\" depends "
        "on it",
        cur.table_name, dep_mvs.front()->view_name);
  }
  if (RelationNameExists(cat_view, cur.schema_name, act.new_name)) {
    return Status::Errorf(SqlState::DUPLICATE_TABLE,
                          "relation \"{}\" already exists", act.new_name);
  }

  TableCatalogEntry updated = cur;
  // PostgreSQL preserves the existing PK constraint/index name across table
  // rename; freeze any implicit `old_name_pkey` before changing `table_name`.
  if (!updated.has_hidden_rowid && !updated.pk_col_indices.empty() &&
      updated.pk_constraint_name.empty()) {
    updated.pk_constraint_name = cur.EffectivePkName();
  }
  updated.table_name = act.new_name;

  // Rewrite any table-qualified column references (`old_tbl.col`) inside
  // persisted `CHECK` constraints so future DML, `RENAME COLUMN`, and
  // `DROP COLUMN` dependency audits continue matching `updated.table_name`.
  for (CheckConstraintDef& chk : updated.check_constraints) {
    auto expr_res = Parser::ParseExpr(chk.expr_sql);
    if (!expr_res.ok()) {
      return expr_res.status();
    }
    RenameTableInExpr(expr_res.value().get(), cur.schema_name, cur.table_name,
                      act.new_name);
    chk.expr_sql = ast::FormatExpr(*expr_res.value());
  }

  for (ColumnDef& col : updated.columns) {
    if (col.IsGenerated() && col.generated_expr_sql.has_value()) {
      auto expr_res = Parser::ParseExpr(*col.generated_expr_sql);
      if (!expr_res.ok()) {
        return expr_res.status();
      }
      RenameTableInExpr(expr_res.value().get(), cur.schema_name, cur.table_name,
                        act.new_name);
      col.generated_expr_sql = ast::FormatExpr(*expr_res.value());
    }
  }

  for (IndexCatalogEntry& idx : updated.indexes) {
    for (IndexColumnDef& kc : idx.key_columns) {
      if (kc.is_expression && !kc.expr_sql.empty()) {
        auto expr_res = Parser::ParseExpr(kc.expr_sql);
        if (!expr_res.ok()) {
          return expr_res.status();
        }
        RenameTableInExpr(expr_res.value().get(), cur.schema_name,
                          cur.table_name, act.new_name);
        kc.expr_sql = ast::FormatExpr(*expr_res.value());
      }
    }
    if (idx.HasPredicate()) {
      auto expr_res = Parser::ParseExpr(*idx.predicate_sql);
      if (!expr_res.ok()) {
        return expr_res.status();
      }
      RenameTableInExpr(expr_res.value().get(), cur.schema_name, cur.table_name,
                        act.new_name);
      idx.predicate_sql = ast::FormatExpr(*expr_res.value());
    }
  }

  if (Status st = catalog->StageTableMutationInTxn(
          txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
          {});
      !st.ok()) {
    return st;
  }

  *current_table_name = act.new_name;
  return Status::Ok();
}

// 2. `ALTER TABLE t RENAME COLUMN old_col TO new_col`
Status HandleRenameColumn(const TableCatalogEntry& cur,
                          const ast::AlterTableAction& act, Catalog* catalog,
                          Transaction* txn, const ExecContext* exec_ctx) {
  const CatalogView cat_view = exec_ctx->CatalogView();
  if (act.col_name == Catalog::kHiddenRowIdColumnName ||
      act.new_name == Catalog::kHiddenRowIdColumnName) {
    return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                         "cannot rename system column \"_rowid\"");
  }

  const size_t user_cnt = UserColCount(cur);
  const auto old_idx = cur.FindColumnIndex(act.col_name);
  if (!old_idx.has_value() || *old_idx >= user_cnt) {
    return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                          "column \"{}\" of relation \"{}\" does not exist",
                          act.col_name, cur.table_name);
  }
  if (act.new_name == act.col_name) {
    return Status::Ok();
  }
  if (auto dep_views = cat_view.ListDependentViewsOfTableColumn(
          cur.table_id, cur.columns[*old_idx].col_id);
      !dep_views.empty()) {
    return Status::Errorf(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot rename column \"{}\" of table \"{}\" because view \"{}\" "
        "depends on it",
        act.col_name, cur.table_name, dep_views.front()->view_name);
  }
  if (auto dep_mvs = cat_view.ListDependentMatviewsOfTableColumn(
          cur.table_id, cur.columns[*old_idx].col_id);
      !dep_mvs.empty()) {
    return Status::Errorf(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot rename column \"{}\" of table \"{}\" because materialized view "
        "\"{}\" depends on it",
        act.col_name, cur.table_name, dep_mvs.front()->view_name);
  }
  if (cur.FindColumnIndex(act.new_name).has_value()) {
    return Status::Errorf(SqlState::DUPLICATE_COLUMN,
                          "column \"{}\" of relation \"{}\" already exists",
                          act.new_name, cur.table_name);
  }

  TableCatalogEntry updated = cur;
  updated.columns[*old_idx].name = act.new_name;

  // Update any access-method specs recording payload column names (e.g.,
  // `GraphIndexSpec::weight_col_name` / `label_col_name`) in O(1) without
  // AM-specific downcasts.
  const uint32_t renamed_col_id = updated.columns[*old_idx].col_id;
  for (IndexCatalogEntry& idx : updated.indexes) {
    if (idx.am_spec != nullptr) {
      if (auto updated_spec =
              idx.am_spec->WithRenamedColumn(renamed_col_id, act.new_name);
          updated_spec != nullptr) {
        idx.am_spec = std::move(updated_spec);
      }
    }
  }

  // Rewrite column identifiers inside persisted `CHECK` expression SQL strings
  // via full AST round-trip so renaming a column never breaks future inserts.
  for (CheckConstraintDef& chk : updated.check_constraints) {
    auto expr_res = Parser::ParseExpr(chk.expr_sql);
    if (!expr_res.ok()) {
      return expr_res.status();
    }
    RenameColumnInExpr(expr_res.value().get(), cur.table_name, act.col_name,
                       act.new_name);
    chk.expr_sql = ast::FormatExpr(*expr_res.value());
  }

  for (ColumnDef& col : updated.columns) {
    if (col.IsGenerated() && col.generated_expr_sql.has_value()) {
      auto expr_res = Parser::ParseExpr(*col.generated_expr_sql);
      if (!expr_res.ok()) {
        return expr_res.status();
      }
      RenameColumnInExpr(expr_res.value().get(), cur.table_name, act.col_name,
                         act.new_name);
      col.generated_expr_sql = ast::FormatExpr(*expr_res.value());
    }
  }

  for (IndexCatalogEntry& idx : updated.indexes) {
    for (IndexColumnDef& kc : idx.key_columns) {
      if (kc.is_expression && !kc.expr_sql.empty()) {
        auto expr_res = Parser::ParseExpr(kc.expr_sql);
        if (!expr_res.ok()) {
          return expr_res.status();
        }
        RenameColumnInExpr(expr_res.value().get(), cur.table_name, act.col_name,
                           act.new_name);
        kc.expr_sql = ast::FormatExpr(*expr_res.value());
      }
    }
    if (idx.HasPredicate()) {
      auto expr_res = Parser::ParseExpr(*idx.predicate_sql);
      if (!expr_res.ok()) {
        return expr_res.status();
      }
      RenameColumnInExpr(expr_res.value().get(), cur.table_name, act.col_name,
                         act.new_name);
      idx.predicate_sql = ast::FormatExpr(*expr_res.value());
    }
  }

  return catalog->StageTableMutationInTxn(
      txn, std::make_shared<const TableCatalogEntry>(std::move(updated)), {});
}

// 3. `ALTER TABLE t ALTER COLUMN col SET DEFAULT <expr> | DROP DEFAULT`
// Note: NEVER mutates `ColumnDef::missing_default_value`, keeping historical
// O(1) `ADD COLUMN` rows permanently immune to later `SET/DROP DEFAULT`.
Status HandleSetOrDropDefault(const TableCatalogEntry& cur,
                              const ast::AlterTableAction& act,
                              Catalog* catalog, Transaction* txn,
                              const ExecContext* exec_ctx) {
  const CatalogView cat_view = exec_ctx->CatalogView();
  const size_t user_cnt = UserColCount(cur);
  const auto col_idx = cur.FindColumnIndex(act.col_name);
  if (!col_idx.has_value() || *col_idx >= user_cnt) {
    return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                          "column \"{}\" of relation \"{}\" does not exist",
                          act.col_name, cur.table_name);
  }

  TableCatalogEntry updated = cur;
  ColumnDef& col = updated.columns[*col_idx];
  if (col.identity != IdentityKind::NONE) {
    return Status::Errorf(
        SqlState::SYNTAX_ERROR,
        "column \"{}\" of relation \"{}\" is an identity column", col.name,
        cur.table_name);
  }
  if (col.IsGenerated()) {
    return Status::Errorf(
        SqlState::WRONG_OBJECT_TYPE,
        "column \"{}\" of relation \"{}\" is a generated column", col.name,
        cur.table_name);
  }

  if (act.kind == ast::AlterTableActionKind::SET_DEFAULT) {
    if (act.default_expr == nullptr) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "SET DEFAULT requires an expression");
    }
    auto bound_res =
        Binder::BindColumnDefaultExpr(*act.default_expr, col.type, cat_view);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    col.default_expr_sql = act.default_expr_sql;
    col.default_seq_refs =
        Binder::ExtractDefaultSequenceRefs(*act.default_expr, cat_view);
  } else {
    col.default_expr_sql.reset();
    col.default_seq_refs.clear();
  }

  return catalog->StageTableMutationInTxn(
      txn, std::make_shared<const TableCatalogEntry>(std::move(updated)), {});
}

// 3b. `ALTER TABLE t ALTER COLUMN col DROP EXPRESSION [IF EXISTS]`
Status HandleDropExpression(const TableCatalogEntry& cur,
                            const ast::AlterTableAction& act, Catalog* catalog,
                            Transaction* txn) {
  const size_t user_cnt = UserColCount(cur);
  const auto col_idx = cur.FindColumnIndex(act.col_name);
  if (!col_idx.has_value() || *col_idx >= user_cnt) {
    return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                          "column \"{}\" of relation \"{}\" does not exist",
                          act.col_name, cur.table_name);
  }

  TableCatalogEntry updated = cur;
  ColumnDef& col = updated.columns[*col_idx];
  if (!col.IsGenerated()) {
    if (act.if_exists) {
      return Status::Ok();
    }
    return Status::Errorf(
        SqlState::WRONG_OBJECT_TYPE,
        "column \"{}\" of relation \"{}\" is not a stored generated column",
        col.name, cur.table_name);
  }

  col.generated_kind = GeneratedKind::NONE;
  col.generated_expr_sql.reset();
  col.generated_ref_col_ids.clear();

  return catalog->StageTableMutationInTxn(
      txn, std::make_shared<const TableCatalogEntry>(std::move(updated)), {});
}

// 4. `ALTER TABLE t ALTER COLUMN col SET NOT NULL | DROP NOT NULL`
Status HandleSetOrDropNotNull(const TableCatalogEntry& cur,
                              const ast::AlterTableAction& act,
                              Catalog* catalog, Transaction* txn,
                              const ExecContext* exec_ctx) {
  const size_t user_cnt = UserColCount(cur);
  const auto col_idx = cur.FindColumnIndex(act.col_name);
  if (!col_idx.has_value() || *col_idx >= user_cnt) {
    return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                          "column \"{}\" of relation \"{}\" does not exist",
                          act.col_name, cur.table_name);
  }

  if (act.kind == ast::AlterTableActionKind::SET_NOT_NULL) {
    if (!cur.columns[*col_idx].nullable) {
      return Status::Ok();
    }
    if (Status st = GuardPostSnapshotWrites(*catalog, cur.table_id, *txn,
                                            "SET NOT NULL");
        !st.ok()) {
      return st;
    }

    if (Status st = StreamValidateTableRows(
            cur, *txn, exec_ctx,
            [&](std::span<const Value> row) -> Status {
              if (row[*col_idx].IsNull()) {
                return Status::Errorf(
                    SqlState::NOT_NULL_VIOLATION,
                    "column \"{}\" of relation \"{}\" contains null values",
                    act.col_name, cur.table_name);
              }
              return Status::Ok();
            });
        !st.ok()) {
      return st;
    }

    TableCatalogEntry updated = cur;
    updated.columns[*col_idx].nullable = false;
    updated.columns[*col_idx].not_null_commit_ts = 0;

    TableOverlayMutationFlags flags;
    flags.newly_set_not_null_col_ids.push_back(
        updated.columns[*col_idx].col_id);
    return catalog->StageTableMutationInTxn(
        txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
        flags);
  }

  // `DROP NOT NULL`: reject PRIMARY KEY and IDENTITY columns.
  if (!cur.has_hidden_rowid) {
    for (uint32_t pk_idx : cur.pk_col_indices) {
      if (pk_idx == *col_idx) {
        return Status::Errorf(SqlState::INVALID_TABLE_DEFINITION,
                              "column \"{}\" is in a primary key",
                              act.col_name);
      }
    }
  }
  if (cur.columns[*col_idx].identity != IdentityKind::NONE) {
    return Status::Errorf(
        SqlState::SYNTAX_ERROR,
        "column \"{}\" of relation \"{}\" is an identity column", act.col_name,
        cur.table_name);
  }

  // Reject `DROP NOT NULL` on any time column required by a Continuous
  // Aggregate (the bucket column is the backing table's RANGE partition key).
  if (exec_ctx != nullptr) {
    const CatalogView cat_view = exec_ctx->CatalogView();
    for (const auto& mv : cat_view.GetDependentCaggsForTable(
             cur.table_id, cur.parent_table_id)) {
      if (mv != nullptr &&
          mv->bucket_spec.ts_col_name == cur.columns[*col_idx].name) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop NOT NULL on column \"{}\" of table \"{}\" because "
            "materialized view \"{}\" depends on it",
            act.col_name, cur.table_name, mv->view_name);
      }
    }
  }

  if (cur.columns[*col_idx].nullable) {
    return Status::Ok();
  }

  TableCatalogEntry updated = cur;
  updated.columns[*col_idx].nullable = true;
  updated.columns[*col_idx].not_null_commit_ts = 0;

  TableOverlayMutationFlags flags;
  flags.dropped_not_null_col_ids.push_back(updated.columns[*col_idx].col_id);
  return catalog->StageTableMutationInTxn(
      txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
      flags);
}

// 5. `ALTER TABLE t ADD [CONSTRAINT name] CHECK (expr)`
Status HandleAddCheck(const TableCatalogEntry& cur,
                      const ast::AlterTableAction& act, Catalog* catalog,
                      Transaction* txn, const ExecContext* exec_ctx) {
  if (act.check_spec.expr == nullptr) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "CHECK constraint missing expression");
  }

  const CatalogView cat_view = exec_ctx->CatalogView();
  const auto used = CollectTableConstraintNames(cur);
  std::string cname = act.check_spec.name;
  if (!cname.empty()) {
    if (used.contains(cname)) {
      return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                            "constraint \"{}\" for relation \"{}\" already "
                            "exists",
                            cname, cur.table_name);
    }
  } else {
    cname =
        PickAutoName(used, cur.table_name + "_check",
                     /*check_relation_ns=*/false, cat_view, cur.schema_name);
  }

  auto bound_chk_res =
      Binder::BindTableCheckExpr(cur, *act.check_spec.expr, cat_view);
  if (!bound_chk_res.ok()) {
    return bound_chk_res.status();
  }
  auto phys_chk_res = LowerSimpleBoundExprToPhysical(*bound_chk_res.value());
  if (!phys_chk_res.ok()) {
    return phys_chk_res.status();
  }

  if (Status st =
          GuardPostSnapshotWrites(*catalog, cur.table_id, *txn, "ADD CHECK");
      !st.ok()) {
    return st;
  }

  std::vector<LogicalType> full_types;
  std::vector<uint32_t> full_indices;
  std::vector<LogicalType> user_types;
  BuildTableTypes(cur, &full_types, &full_indices, &user_types);

  if (Status st = StreamValidateTableRows(
          cur, *txn, exec_ctx,
          [&](std::span<const Value> row) -> Status {
            auto eval_res = EvalSingleRowExpr(
                *phys_chk_res.value(), user_types,
                std::span<const Value>(row.data(), user_types.size()),
                exec_ctx);
            if (!eval_res.ok()) {
              return eval_res.status();
            }
            if (!eval_res.value().IsNull() && !eval_res.value().GetBool()) {
              return Status::Errorf(
                  SqlState::CHECK_VIOLATION,
                  "check constraint \"{}\" of relation \"{}\" is violated by "
                  "some row",
                  cname, cur.table_name);
            }
            return Status::Ok();
          });
      !st.ok()) {
    return st;
  }

  TableCatalogEntry updated = cur;
  TableOverlayMutationFlags flags;
  flags.newly_added_check_names.push_back(cname);
  updated.check_constraints.push_back(
      CheckConstraintDef{std::move(cname), act.check_spec.expr_sql, 0u});

  return catalog->StageTableMutationInTxn(
      txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
      flags);
}

// 6. `ALTER TABLE t ADD [CONSTRAINT name] UNIQUE (cols...)`
Status HandleAddUnique(const TableCatalogEntry& cur,
                       const ast::AlterTableAction& act, Catalog* catalog,
                       Transaction* txn, const ExecContext* exec_ctx) {
  if (cur.EffectiveColumnarMode() == ColumnarStorageMode::TIERED) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "secondary indexes and non-PRIMARY KEY UNIQUE constraints are not "
        "supported on columnar_mode = 'tiered' tables");
  }
  if (act.unique_spec.columns.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "UNIQUE constraint must specify columns");
  }

  const size_t user_cnt = UserColCount(cur);
  std::vector<IndexColumnDef> key_cols;
  key_cols.reserve(act.unique_spec.columns.size());
  std::unordered_set<uint32_t> seen_cols;
  for (const std::string& col_name : act.unique_spec.columns) {
    const auto cidx = cur.FindColumnIndex(col_name);
    if (!cidx.has_value() || *cidx >= user_cnt) {
      return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                            "column \"{}\" named in key does not exist",
                            col_name);
    }
    if (!seen_cols.insert(*cidx).second) {
      return Status::Errorf(SqlState::SYNTAX_ERROR,
                            "column \"{}\" appears twice in unique constraint",
                            col_name);
    }
    if (!cur.columns[*cidx].type.IsOrderable()) {
      return Status::Errorf(
          SqlState::UNDEFINED_OBJECT,
          "data type {} has no default operator class for access method "
          "\"btree\"",
          cur.columns[*cidx].type.Name());
    }
    key_cols.push_back(IndexColumnDef{*cidx, /*is_desc=*/false});
  }

  const auto used = CollectTableConstraintNames(cur);
  const CatalogView cat_view = exec_ctx->CatalogView();
  std::string cname = act.unique_spec.name;
  if (!cname.empty()) {
    if (used.contains(cname)) {
      return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                            "constraint \"{}\" for relation \"{}\" already "
                            "exists",
                            cname, cur.table_name);
    }
    if (RelationNameExists(cat_view, cur.schema_name, cname)) {
      return Status::Errorf(SqlState::DUPLICATE_TABLE,
                            "relation \"{}\" already exists", cname);
    }
  } else {
    std::string base = cur.table_name;
    for (const std::string& cn : act.unique_spec.columns) {
      base += "_" + cn;
    }
    base += "_key";
    cname = PickAutoName(used, base, /*check_relation_ns=*/true, cat_view,
                         cur.schema_name);
  }

  if (Status st =
          GuardPostSnapshotWrites(*catalog, cur.table_id, *txn, "ADD UNIQUE");
      !st.ok()) {
    return st;
  }

  auto iid_res = catalog->AllocateIndexId();
  if (!iid_res.ok()) {
    return iid_res.status();
  }

  IndexCatalogEntry new_idx(iid_res.value(), cur.table_id, cur.schema_name,
                            cname, /*unique=*/true, std::move(key_cols),
                            /*created_ts=*/0, /*constraint=*/true);

  std::vector<LogicalType> full_types;
  std::vector<uint32_t> full_indices;
  std::vector<LogicalType> user_types;
  BuildTableTypes(cur, &full_types, &full_indices, &user_types);

  const uint32_t read_sid =
      cur.effective_storage_id_for_read_ts(txn->read_ts());
  const uint32_t write_sid = cur.effective_storage_id();
  txn->RecordStorageTableMapping(read_sid, cur.table_id);
  txn->RecordStorageTableMapping(write_sid, cur.table_id);

  // Stream base-table rows with bounded duplicate detection via spillable
  // statement write buffer (`HasPendingStatementWrite`), O(1) RAM.
  {
    auto iter = txn->ScanPrefix(KeyCodec::EncodeTablePrefix(read_sid),
                                kOlapScanReadOptions);
    if (!iter) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ALTER TABLE ADD UNIQUE failed to open table scan iterator");
    }

    std::vector<Value> pk_vals;
    uint64_t rows_scanned = 0;
    const TxnToastResolver toast_resolver(txn, /*include_statement=*/false,
                                          kOlapScanReadOptions);

    for (; iter->Valid(); iter->Next()) {
      if (exec_ctx != nullptr &&
          (rows_scanned++ % ddl::kDdlCancelCheckStride) == 0) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      auto dec = DecodeTableRow(cur, iter->Value(), full_types, full_indices,
                                &toast_resolver);
      if (!dec.ok()) {
        return dec.status();
      }
      const std::vector<Value>& row = dec.value();

      (void)detail::EncodePkFromRowValues(cur, row, &pk_vals);
      detail::EncodedIndexRecord rec =
          detail::EncodeIndexRecordFromRow(write_sid, new_idx, row, pk_vals);
      if (rec.is_unique_non_null) {
        auto dup_res = txn->HasPendingStatementWrite(rec.key);
        if (!dup_res.ok()) {
          return dup_res.status();
        }
        if (dup_res.value()) {
          return Status::Errorf(
              SqlState::UNIQUE_VIOLATION,
              "could not create unique index \"{}\": duplicate key value",
              cname);
        }
      }
      if (Status st =
              txn->BufferPut(rec.key, std::move(rec.val), WriteIntent::INSERT);
          !st.ok()) {
        return st;
      }
    }

    if (!iter->status().ok()) {
      return iter->status();
    }
  }  // Destroy `TxnIterator` strictly before `CommitStatement()`.

  TableCatalogEntry updated = cur;
  updated.indexes.push_back(new_idx);

  TableOverlayMutationFlags flags;
  flags.newly_created_index_ids.push_back(new_idx.index_id);
  if (Status st = catalog->StageTableMutationInTxn(
          txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
          flags);
      !st.ok()) {
    return st;
  }

  return txn->CommitStatement();
}

// 7. `ALTER TABLE t ADD [CONSTRAINT name] FOREIGN KEY (...) REFERENCES ...`
Status HandleAddForeignKey(const TableCatalogEntry& cur,
                           const ast::AlterTableAction& act, Catalog* catalog,
                           Transaction* txn, const ExecContext* exec_ctx) {
  const CatalogView cat_view = exec_ctx->CatalogView();
  auto fk_res =
      Binder::ValidateAndBuildAlterForeignKey(cur, act.fk_spec, cat_view);
  if (!fk_res.ok()) {
    return fk_res.status();
  }
  ForeignKeyConstraintDef fk = std::move(fk_res).value();

  if (Status st = GuardPostSnapshotWrites(*catalog, cur.table_id, *txn,
                                          "ADD FOREIGN KEY");
      !st.ok()) {
    return st;
  }
  if (fk.ref_table_id != cur.table_id) {
    if (Status st = GuardPostSnapshotWrites(*catalog, fk.ref_table_id, *txn,
                                            "ADD FOREIGN KEY");
        !st.ok()) {
      return st;
    }
  }

  const TableCatalogEntry* parent_ptr = &cur;
  std::shared_ptr<const TableCatalogEntry> parent_holder;
  if (fk.ref_table_id != cur.table_id) {
    auto p_res = cat_view.GetTableById(fk.ref_table_id);
    if (!p_res.ok()) {
      return p_res.status();
    }
    parent_holder = std::move(p_res).value();
    parent_ptr = parent_holder.get();
  }

  if (Status st = StreamValidateTableRows(
          cur, *txn, exec_ctx,
          [&](std::span<const Value> row) -> Status {
            return VerifyChildRowMatchesParentFk(cur, fk, *parent_ptr, row,
                                                 *txn, exec_ctx);
          });
      !st.ok()) {
    return st;
  }

  TableCatalogEntry updated = cur;
  fk.fk_id = updated.next_fk_id++;
  fk.created_commit_ts = 0;

  TableOverlayMutationFlags flags;
  flags.newly_added_fk_ids.push_back(fk.fk_id);
  updated.foreign_keys.push_back(std::move(fk));

  return catalog->StageTableMutationInTxn(
      txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
      flags);
}

// 8. `ALTER TABLE t ADD [CONSTRAINT name] PRIMARY KEY (cols...)`
Status HandleAddPrimaryKey(const TableCatalogEntry& cur,
                           const ast::AlterTableAction& act, Catalog* catalog,
                           Transaction* txn, const ExecContext* exec_ctx,
                           AlterTableExecStats* stats) {
  if (!cur.has_hidden_rowid && !cur.pk_col_indices.empty()) {
    return Status::Errorf(SqlState::INVALID_TABLE_DEFINITION,
                          "multiple primary keys for table \"{}\" are not "
                          "allowed",
                          cur.table_name);
  }
  if (act.pk_columns.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "PRIMARY KEY constraint must specify columns");
  }

  const size_t user_cnt = UserColCount(cur);
  std::vector<uint32_t> new_pk_indices;
  new_pk_indices.reserve(act.pk_columns.size());
  std::unordered_set<uint32_t> seen_pk;
  for (const std::string& col_name : act.pk_columns) {
    const auto cidx = cur.FindColumnIndex(col_name);
    if (!cidx.has_value() || *cidx >= user_cnt) {
      return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                            "column \"{}\" named in key does not exist",
                            col_name);
    }
    if (!seen_pk.insert(*cidx).second) {
      return Status::Errorf(SqlState::SYNTAX_ERROR,
                            "column \"{}\" appears twice in primary key "
                            "constraint",
                            col_name);
    }
    if (!cur.columns[*cidx].type.IsOrderable()) {
      return Status::Errorf(
          SqlState::UNDEFINED_OBJECT,
          "data type {} has no default operator class for access method "
          "\"btree\"",
          cur.columns[*cidx].type.Name());
    }
    new_pk_indices.push_back(*cidx);
  }

  const auto used = CollectTableConstraintNames(cur);
  std::string pk_name = act.constraint_name;
  const CatalogView cat_view = exec_ctx->CatalogView();
  if (!pk_name.empty()) {
    if (used.contains(pk_name)) {
      return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                            "constraint \"{}\" for relation \"{}\" already "
                            "exists",
                            pk_name, cur.table_name);
    }
    if (RelationNameExists(cat_view, cur.schema_name, pk_name)) {
      return Status::Errorf(SqlState::DUPLICATE_TABLE,
                            "relation \"{}\" already exists", pk_name);
    }
  } else {
    pk_name =
        PickAutoName(used, cur.table_name + "_pkey",
                     /*check_relation_ns=*/true, cat_view, cur.schema_name);
  }

  if (Status cold_st = CheckNoAuthoritativePaxForRowRewrite(
          cur, cat_view, "ADD PRIMARY KEY");
      !cold_st.ok()) {
    return cold_st;
  }

  if (Status st = GuardPostSnapshotWrites(*catalog, cur.table_id, *txn,
                                          "ADD PRIMARY KEY");
      !st.ok()) {
    return st;
  }

  TableCatalogEntry updated = cur;
  if (updated.has_hidden_rowid && !updated.columns.empty()) {
    updated.columns.pop_back();
    updated.has_hidden_rowid = false;
  }
  updated.pk_col_indices = new_pk_indices;
  updated.pk_constraint_name = std::move(pk_name);
  for (uint32_t pk_idx : updated.pk_col_indices) {
    updated.columns[pk_idx].nullable = false;
  }

  auto transform =
      [&](std::span<const Value> old_row) -> Result<std::vector<Value>> {
    for (uint32_t pk_idx : new_pk_indices) {
      if (old_row[pk_idx].IsNull()) {
        return Status::Errorf(
            SqlState::NOT_NULL_VIOLATION,
            "column \"{}\" of relation \"{}\" contains null values",
            cur.columns[pk_idx].name, cur.table_name);
      }
    }
    return std::vector<Value>(
        old_row.begin(),
        old_row.begin() + static_cast<std::ptrdiff_t>(user_cnt));
  };

  return StreamRewritePkChangingTable(cur, std::move(updated), transform,
                                      catalog, txn, exec_ctx, stats);
}

Status HandleDropConstraint(const TableCatalogEntry& cur,
                            const ast::AlterTableAction& act, Catalog* catalog,
                            Transaction* txn, const ExecContext* exec_ctx,
                            AlterTableExecStats* stats) {
  const std::string& target = act.constraint_name;

  // (a) CHECK constraint
  for (size_t i = 0; i < cur.check_constraints.size(); ++i) {
    if (cur.check_constraints[i].name == target) {
      TableCatalogEntry updated = cur;
      updated.check_constraints.erase(updated.check_constraints.begin() +
                                      static_cast<std::ptrdiff_t>(i));
      return catalog->StageTableMutationInTxn(
          txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
          {});
    }
  }

  // (b) FOREIGN KEY constraint
  for (size_t i = 0; i < cur.foreign_keys.size(); ++i) {
    if (cur.foreign_keys[i].name == target) {
      TableCatalogEntry updated = cur;
      updated.foreign_keys.erase(updated.foreign_keys.begin() +
                                 static_cast<std::ptrdiff_t>(i));
      return catalog->StageTableMutationInTxn(
          txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
          {});
    }
  }

  // (c) UNIQUE constraint (`IndexCatalogEntry` with `is_constraint == true`)
  for (size_t i = 0; i < cur.indexes.size(); ++i) {
    const IndexCatalogEntry& idx = cur.indexes[i];
    if (idx.is_constraint && idx.index_name == target) {
      TableCatalogEntry updated = cur;
      const uint32_t dropped_iid = idx.index_id;

      auto dep_pred = [&](const ForeignKeyConstraintDef& fk) {
        return !Catalog::HasCoveringUniqueKey(cur, fk.ref_col_ids,
                                              /*excluded_index_id=*/dropped_iid,
                                              /*exclude_pk=*/false);
      };
      if (Status st = AuditOrCascadeIncomingFks(cur, dep_pred, act.cascade,
                                                "constraint \"" + target +
                                                    "\" on table \"" +
                                                    cur.table_name + "\"",
                                                catalog, txn, &updated);
          !st.ok()) {
        return st;
      }

      updated.indexes.erase(updated.indexes.begin() +
                            static_cast<std::ptrdiff_t>(i));
      TableOverlayMutationFlags flags;
      flags.replaced_or_dropped_index_ids.push_back(dropped_iid);
      return catalog->StageTableMutationInTxn(
          txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
          flags);
    }
  }

  // (d) Explicit PRIMARY KEY constraint (rewrites rows to hidden `_rowid`
  //     layout via bounded two-stage streaming while preserving former PK
  //     columns as `NOT NULL`, matching PostgreSQL).
  const std::string pk_name = cur.EffectivePkName();
  if (!pk_name.empty() && pk_name == target) {
    if (Status cold_st = CheckNoAuthoritativePaxForRowRewrite(
            cur, exec_ctx->CatalogView(), "DROP PRIMARY KEY");
        !cold_st.ok()) {
      return cold_st;
    }
    if (Status st = GuardPostSnapshotWrites(*catalog, cur.table_id, *txn,
                                            "DROP PRIMARY KEY");
        !st.ok()) {
      return st;
    }

    TableCatalogEntry updated = cur;
    auto dep_pred = [&](const ForeignKeyConstraintDef& fk) {
      return !Catalog::HasCoveringUniqueKey(
          cur, fk.ref_col_ids, /*excluded_index_id=*/0, /*exclude_pk=*/true);
    };
    if (Status st = AuditOrCascadeIncomingFks(
            cur, dep_pred, act.cascade,
            "constraint \"" + target + "\" on table \"" + cur.table_name + "\"",
            catalog, txn, &updated);
        !st.ok()) {
      return st;
    }

    AppendHiddenRowIdMetadata(&updated);
    const uint32_t tid = updated.table_id;

    auto transform =
        [&](std::span<const Value> old_row) -> Result<std::vector<Value>> {
      auto rid_res = catalog->AllocateRowId(tid, txn);
      if (!rid_res.ok()) {
        return rid_res.status();
      }
      std::vector<Value> row(old_row.begin(), old_row.end());
      row.push_back(Value::MakeInt8(rid_res.value()));
      return row;
    };

    return StreamRewritePkChangingTable(cur, std::move(updated), transform,
                                        catalog, txn, exec_ctx, stats);
  }

  if (act.if_exists) {
    return Status::Ok();
  }

  return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                        "constraint \"{}\" of relation \"{}\" does not exist",
                        target, cur.table_name);
}

// 13. `ALTER TABLE t SET (...)` / `ALTER TABLE t RESET (...)`
//     Manages per-table native PAX columnar replica enablement, online
//     reconfiguration, and disabling:
//       - Strictly validates options via `Binder::BindTableStorageOptions`
//         (`22023 INVALID_PARAMETER_VALUE` on unknown/invalid/out-of-range).
//       - Rejects execution inside an explicit multi-statement transaction
//         block (`25001 ACTIVE_SQL_TRANSACTION`).
//       - Pure reloption enable/reconfigure runs non-blocking online backfill:
//           1. Allocate fresh `new_replica_id` (retaining `old_replica_id`).
//           2. Subscribe `pre_backfill_sub = change_stream->Subscribe({tid})`
//              strictly BEFORE opening a fresh `REPEATABLE_READ READ_ONLY`
//              snapshot txn (`backfill_txn`) so `OldestActiveReadTs` pins
//              `FullHistoryTsLow() <= backfill_read_ts + 1`.
//           3. Build immutable `.pax` segments + atomic `manifest.pb`
//              (`applied_ts = backfill_read_ts`) via
//              `ColumnarManager::PrebuildReplicaSnapshotToDir`, then close
//              `backfill_txn`.
//           4. Stage `columnar_replica` with `replica_only = true` (zero
//              `schema_epoch` bump -> zero `40001` aborts on concurrent
//              `REPEATABLE READ` OLTP writers!) and populate `*out_prebuilt`
//              so `Session::ExecuteDdl` activates it immediately after commit
//              (or deletes the staging dir on abort).
//       - Mixed schema-altering + reloption `ALTER TABLE` (already holding
//         `ACCESS_EXCLUSIVE` MDL) defers `.pax` construction to post-commit
//         `ColumnarManager::OnReplicaCommitted` so the new replica reflects the
//         post-DDL committed schema and rows.
//       - Disable (`columnar_replica = off` / `RESET (columnar_replica)`)
//         clears `columnar_replica` (`replica_only = true`), enqueues
//         `old_replica_id` in `DeferredDropQueue`, and detaches on commit
//         (clean no-op if already disabled).
Status HandleSetOrResetRelOptions(
    const TableCatalogEntry& cur, const ast::AlterTableAction& act,
    const ddl::DdlContext& ctx, bool pure_reloptions_stmt, Catalog* catalog,
    Transaction* txn, const ExecContext* exec_ctx,
    std::optional<ddl::PrebuiltSidecarBackfill>* out_prebuilt) {
  const bool is_reset =
      (act.kind == ast::AlterTableActionKind::RESET_RELOPTIONS);

  auto opts_res =
      Binder::BindTableStorageOptions(act.storage_options, is_reset);
  if (!opts_res.ok()) {
    return opts_res.status();
  }
  const BoundTableStorageOptions& opts = opts_res.value();

  if (opts.partition_interval.has_value() || opts.retention.has_value() ||
      opts.partition_precreate.has_value() ||
      opts.columnar_tier_after.has_value()) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "partition_interval, retention, partition_precreate, and "
        "columnar_tier_after are only valid on partitioned parent tables");
  }
  if (opts.columnar_tier.has_value()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "ALTER TABLE ... SET (columnar_tier = ...) must run as a standalone "
        "autocommit statement");
  }

  const ColumnarStorageMode current_mode = cur.EffectiveColumnarMode();
  if (current_mode == ColumnarStorageMode::APPEND_ONLY &&
      opts.columnar_replica.has_value()) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "columnar_replica cannot be used on an append_only (USING pax) table");
  }

  ColumnarStorageMode target_mode = current_mode;
  if (opts.columnar_mode.has_value()) {
    target_mode = *opts.columnar_mode;
  } else if (opts.columnar_replica.has_value()) {
    if (current_mode == ColumnarStorageMode::TIERED && !is_reset) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "columnar_replica cannot be used on a columnar_mode = 'tiered' "
          "table; use columnar_hot_replica or columnar_mode instead");
    }
    target_mode = *opts.columnar_replica ? ColumnarStorageMode::REPLICA
                                         : ColumnarStorageMode::NONE;
  }

  // Reject cross-family `columnar_mode` transitions to/from `APPEND_ONLY`.
  if ((current_mode == ColumnarStorageMode::APPEND_ONLY) !=
      (target_mode == ColumnarStorageMode::APPEND_ONLY)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot convert columnar_mode to or from 'append_only' (USING pax)");
  }

  if (!cur.IsPartitionChild() && target_mode == ColumnarStorageMode::TIERED) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "columnar_mode = 'tiered' is only supported on partitioned tables");
  }
  if (opts.columnar_hot_replica.has_value() &&
      target_mode != ColumnarStorageMode::TIERED && !is_reset) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "columnar_hot_replica is only valid when columnar_mode = 'tiered'");
  }
  if (cur.IsTieredCold() && target_mode != ColumnarStorageMode::TIERED) {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot change columnar_mode from 'tiered' while partition \"{}\" is "
        "in 'cold' tier; thaw cold partitions to 'hot' first",
        cur.table_name);
  }
  if (target_mode == ColumnarStorageMode::TIERED && !cur.indexes.empty()) {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot enable columnar_mode = 'tiered' on table \"{}\" while "
        "secondary indexes or non-PRIMARY KEY UNIQUE constraints exist",
        cur.table_name);
  }

  const bool touches_heavy_columnar =
      opts.columnar_replica.has_value() || opts.columnar_mode.has_value() ||
      opts.columnar_compression.has_value() ||
      opts.columnar_row_group_rows.has_value() ||
      opts.columnar_hot_replica.has_value();
  const bool touches_order_by = opts.columnar_order_by.has_value();

  ToastStorageOptions target_toast = cur.toast_options;
  if (opts.toast_threshold.has_value()) {
    target_toast.toast_threshold = *opts.toast_threshold;
  }
  if (opts.toast_compression.has_value()) {
    target_toast.compression = *opts.toast_compression;
  }
  const bool toast_changed = (target_toast != cur.toast_options);

  // Pure `toast_*` and/or `columnar_order_by` reloptions are O(1) metadata-only
  // updates valid both outside and inside explicit `BEGIN ... COMMIT`
  // transactions (`replica_epoch` only, preserving existing `replica_id`).
  if (!touches_heavy_columnar) {
    TableCatalogEntry updated = cur;
    updated.toast_options = target_toast;
    bool order_by_changed = false;

    if (touches_order_by) {
      if (!cur.columnar_replica.has_value()) {
        if (!is_reset) {
          return Status::Error(
              SqlState::INVALID_PARAMETER_VALUE,
              "columnar_order_by requires columnar_mode != 'none' (or "
              "columnar_replica = on)");
        }
      } else {
        std::vector<uint32_t> target_col_ids;
        std::vector<bool> target_desc;
        if (!is_reset) {
          auto ob_res = Binder::ResolveColumnarOrderBySpec(
              *opts.columnar_order_by, cur.columns);
          if (!ob_res.ok()) {
            return ob_res.status();
          }
          target_col_ids = std::move(ob_res.value().first);
          target_desc = std::move(ob_res.value().second);
        }
        if (updated.columnar_replica->order_by_col_ids != target_col_ids ||
            updated.columnar_replica->order_by_desc != target_desc) {
          updated.columnar_replica->order_by_col_ids =
              std::move(target_col_ids);
          updated.columnar_replica->order_by_desc = std::move(target_desc);
          order_by_changed = true;
        }
      }
    }

    if (!toast_changed && !order_by_changed) {
      return Status::Ok();
    }

    TableOverlayMutationFlags flags;
    flags.replica_only = pure_reloptions_stmt;

    if (Status st = catalog->StageTableMutationInTxn(
            txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
            flags);
        !st.ok()) {
      return st;
    }
    return txn->CommitStatement();
  }

  // Resolve target clustering / compression / row-group parameters shared by
  // both `REPLICA` and `TIERED` modes.
  const bool currently_has_spec = cur.columnar_replica.has_value();
  const bool currently_has_ready_replica = cur.HasReadyColumnarReplica();
  const bool target_has_columnar_spec =
      (target_mode != ColumnarStorageMode::NONE);

  // Reject conflicting `SET (columnar_replica = off, columnar_compression = ...)`
  // or configuring columnar parameters on a disabled table without enabling it.
  if (!is_reset && !target_has_columnar_spec &&
      (opts.columnar_compression.has_value() ||
       opts.columnar_row_group_rows.has_value() || touches_order_by)) {
    if (touches_order_by) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "columnar_order_by requires columnar_mode != 'none' (or "
          "columnar_replica = on)");
    }
    if (opts.columnar_replica.has_value() && !*opts.columnar_replica) {
      return Status::Error(
          SqlState::INVALID_PARAMETER_VALUE,
          "cannot set columnar_compression or columnar_row_group_rows while "
          "disabling columnar_replica");
    }
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "cannot configure columnar_compression or columnar_row_group_rows "
        "when columnar_replica is disabled; specify columnar_replica = on");
  }

  // Case 0a: Target is `APPEND_ONLY` (`USING pax`) — pure O(1) metadata-only
  // update (`compression`, `row_group_rows`, `order_by`, `toast_*`) preserving
  // `replica_id = 0` and never resetting `columnar_replica`. Valid both in
  // autocommit and inside explicit transactions.
  if (current_mode == ColumnarStorageMode::APPEND_ONLY) {
    TableCatalogEntry updated = cur;
    updated.toast_options = target_toast;
    ColumnarReplicaSpec spec =
        updated.columnar_replica.value_or(ColumnarReplicaSpec{});
    spec.replica_id = 0;
    spec.hot_replica = false;
    spec.auto_managed = false;
    spec.state = ColumnarReplicaState::READY;
    if (opts.columnar_compression.has_value()) {
      spec.compression = *opts.columnar_compression;
    }
    if (opts.columnar_row_group_rows.has_value()) {
      spec.row_group_target_rows = *opts.columnar_row_group_rows;
    }
    if (touches_order_by) {
      if (is_reset) {
        spec.order_by_col_ids.clear();
        spec.order_by_desc.clear();
      } else {
        auto ob_res = Binder::ResolveColumnarOrderBySpec(
            *opts.columnar_order_by, cur.columns);
        if (!ob_res.ok()) {
          return ob_res.status();
        }
        spec.order_by_col_ids = std::move(ob_res.value().first);
        spec.order_by_desc = std::move(ob_res.value().second);
      }
    }
    updated.columnar_replica = std::move(spec);

    TableOverlayMutationFlags flags;
    flags.replica_only = pure_reloptions_stmt;
    if (Status st = catalog->StageTableMutationInTxn(
            txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
            flags);
        !st.ok()) {
      return st;
    }
    return txn->CommitStatement();
  }

  // Case 0b: Target is `TIERED` and partition is currently `COLD` — pure
  // metadata-only update (`hot_replica`, `compression`, `row_group_rows`,
  // `order_by`, `toast_*`) valid both in autocommit and in transactions.
  if (target_mode == ColumnarStorageMode::TIERED && cur.IsTieredCold()) {
    TableCatalogEntry updated = cur;
    updated.toast_options = target_toast;
    ColumnarReplicaSpec spec =
        updated.columnar_replica.value_or(ColumnarReplicaSpec{});
    spec.replica_id = 0;
    spec.state = ColumnarReplicaState::BACKFILLING;
    if (opts.columnar_hot_replica.has_value()) {
      spec.hot_replica = *opts.columnar_hot_replica;
    }
    if (opts.columnar_compression.has_value()) {
      spec.compression = *opts.columnar_compression;
    }
    if (opts.columnar_row_group_rows.has_value()) {
      spec.row_group_target_rows = *opts.columnar_row_group_rows;
    }
    if (touches_order_by) {
      if (is_reset) {
        spec.order_by_col_ids.clear();
        spec.order_by_desc.clear();
      } else {
        auto ob_res = Binder::ResolveColumnarOrderBySpec(
            *opts.columnar_order_by, cur.columns);
        if (!ob_res.ok()) {
          return ob_res.status();
        }
        spec.order_by_col_ids = std::move(ob_res.value().first);
        spec.order_by_desc = std::move(ob_res.value().second);
      }
    }
    updated.columnar_replica = std::move(spec);

    TableOverlayMutationFlags flags;
    flags.replica_only = pure_reloptions_stmt;
    if (Status st = catalog->StageTableMutationInTxn(
            txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
            flags);
        !st.ok()) {
      return st;
    }
    return txn->CommitStatement();
  }

  // Compute whether the target state wants an active hot `ColumnarReplica`.
  bool target_hot_replica = false;
  if (target_mode == ColumnarStorageMode::TIERED) {
    if (opts.columnar_hot_replica.has_value()) {
      target_hot_replica = *opts.columnar_hot_replica;
    } else if (current_mode == ColumnarStorageMode::TIERED &&
               cur.columnar_replica.has_value()) {
      target_hot_replica = cur.columnar_replica->hot_replica;
    } else {
      // Transitioning `NONE`/`REPLICA` -> `TIERED` with `columnar_hot_replica`
      // omitted defaults to `off` (retiring any pre-existing child replica).
      target_hot_replica = false;
    }
  }
  const bool target_wants_active_replica =
      (target_mode == ColumnarStorageMode::REPLICA) ||
      (target_mode == ColumnarStorageMode::TIERED && target_hot_replica);

  const ColumnarCompression target_compression =
      opts.columnar_compression.value_or(currently_has_spec
                                             ? cur.columnar_replica->compression
                                             : ColumnarCompression::ZSTD);
  const uint32_t target_rg_rows = opts.columnar_row_group_rows.value_or(
      currently_has_spec ? cur.columnar_replica->row_group_target_rows
                         : 65536u);

  std::vector<uint32_t> target_order_by_col_ids;
  std::vector<bool> target_order_by_desc;
  if (touches_order_by) {
    if (!is_reset) {
      auto ob_res = Binder::ResolveColumnarOrderBySpec(*opts.columnar_order_by,
                                                       cur.columns);
      if (!ob_res.ok()) {
        return ob_res.status();
      }
      target_order_by_col_ids = std::move(ob_res.value().first);
      target_order_by_desc = std::move(ob_res.value().second);
    }
  } else if (currently_has_spec) {
    target_order_by_col_ids = cur.columnar_replica->order_by_col_ids;
    target_order_by_desc = cur.columnar_replica->order_by_desc;
  }

  // Allocate or retire `pax_ledger_artifact_id` across `TIERED` boundaries.
  uint64_t target_ledger_aid = cur.pax_ledger_artifact_id;
  uint64_t retired_ledger_aid = 0;
  if (target_mode == ColumnarStorageMode::TIERED) {
    if (target_ledger_aid == 0) {
      auto aid_res = catalog->AllocateColumnarReplicaId();
      if (!aid_res.ok()) {
        return aid_res.status();
      }
      target_ledger_aid = aid_res.value();
    }
  } else if (current_mode == ColumnarStorageMode::TIERED) {
    retired_ledger_aid = cur.pax_ledger_artifact_id;
    target_ledger_aid = 0;
  }

  // Case 1: Target wants NO active hot replica (`NONE` or `TIERED` with
  // `hot_replica = off`).
  if (!target_wants_active_replica) {
    if (ctx.in_explicit_txn && currently_has_ready_replica) {
      return Status::Error(
          SqlState::ACTIVE_SQL_TRANSACTION,
          "ALTER TABLE SET/RESET (columnar_replica ...) cannot run inside a "
          "transaction block");
    }

    if (out_prebuilt != nullptr && out_prebuilt->has_value()) {
      (*out_prebuilt)->CleanupStagingDirNow();
      out_prebuilt->reset();
    }

    const uint64_t old_rid =
        currently_has_ready_replica ? cur.columnar_replica->replica_id : 0u;
    TableCatalogEntry updated = cur;
    updated.columnar_mode = target_mode;
    updated.pax_ledger_artifact_id = target_ledger_aid;
    updated.toast_options = target_toast;

    if (target_mode == ColumnarStorageMode::TIERED) {
      ColumnarReplicaSpec spec;
      spec.replica_id = 0;
      spec.state = ColumnarReplicaState::BACKFILLING;
      spec.row_group_target_rows = target_rg_rows;
      spec.compression = target_compression;
      spec.order_by_col_ids = std::move(target_order_by_col_ids);
      spec.order_by_desc = std::move(target_order_by_desc);
      spec.hot_replica = false;
      spec.auto_managed = false;
      updated.storage_tier = PartitionStorageTier::HOT;
      updated.columnar_replica = std::move(spec);
    } else {
      updated.storage_tier = PartitionStorageTier::HOT;
      updated.columnar_replica.reset();
    }

    TableOverlayMutationFlags flags;
    flags.replica_only = pure_reloptions_stmt;
    if (old_rid != 0) {
      flags.retired_sidecars.push_back(
          RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA, old_rid});
    }
    if (retired_ledger_aid != 0) {
      flags.retired_sidecars.push_back(RetiredSidecarArtifact{
          SidecarKind::COLUMNAR_REPLICA, retired_ledger_aid});
    }

    if (Status st = catalog->StageTableMutationInTxn(
            txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
            flags);
        !st.ok()) {
      return st;
    }
    if (Status st = txn->CommitStatement(); !st.ok()) {
      return st;
    }

    RSQL_LOG(AUDIT, INFO, "ddl_alter_columnar_replica",
             KV("table_id", cur.table_id), KV("table", cur.table_name),
             KV("enabled", false), KV("replica_id", old_rid),
             KV("online_backfill", false));
    return Status::Ok();
  }

  // Case 2: Target wants an active hot replica (`REPLICA` or `TIERED` with
  // `hot_replica = on`).
  if (currently_has_ready_replica &&
      cur.columnar_replica->compression == target_compression &&
      cur.columnar_replica->row_group_target_rows == target_rg_rows) {
    const bool order_by_changed =
        (cur.columnar_replica->order_by_col_ids != target_order_by_col_ids ||
         cur.columnar_replica->order_by_desc != target_order_by_desc);
    const bool mode_or_hot_changed =
        (current_mode != target_mode) ||
        (cur.columnar_replica->hot_replica != target_hot_replica) ||
        (cur.pax_ledger_artifact_id != target_ledger_aid);
    if (!toast_changed && !order_by_changed && !mode_or_hot_changed) {
      return Status::Ok();
    }
    TableCatalogEntry updated = cur;
    updated.columnar_mode = target_mode;
    updated.pax_ledger_artifact_id = target_ledger_aid;
    updated.toast_options = target_toast;
    updated.columnar_replica->hot_replica = target_hot_replica;
    updated.columnar_replica->order_by_col_ids =
        std::move(target_order_by_col_ids);
    updated.columnar_replica->order_by_desc = std::move(target_order_by_desc);

    TableOverlayMutationFlags flags;
    flags.replica_only = pure_reloptions_stmt;
    if (retired_ledger_aid != 0) {
      flags.retired_sidecars.push_back(RetiredSidecarArtifact{
          SidecarKind::COLUMNAR_REPLICA, retired_ledger_aid});
    }
    if (Status st = catalog->StageTableMutationInTxn(
            txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
            flags);
        !st.ok()) {
      return st;
    }
    return txn->CommitStatement();
  }

  if (ctx.in_explicit_txn) {
    return Status::Error(
        SqlState::ACTIVE_SQL_TRANSACTION,
        "ALTER TABLE SET/RESET (columnar_replica ...) cannot run inside a "
        "transaction block");
  }

  const uint64_t old_rid =
      currently_has_ready_replica ? cur.columnar_replica->replica_id : 0u;
  auto new_rid_res = catalog->AllocateColumnarReplicaId();
  if (!new_rid_res.ok()) {
    return new_rid_res.status();
  }
  const uint64_t new_rid = new_rid_res.value();

  ColumnarReplicaSpec new_spec;
  new_spec.replica_id = new_rid;
  new_spec.state = ColumnarReplicaState::READY;
  new_spec.row_group_target_rows = target_rg_rows;
  new_spec.compression = target_compression;
  new_spec.order_by_col_ids = std::move(target_order_by_col_ids);
  new_spec.order_by_desc = std::move(target_order_by_desc);
  new_spec.hot_replica = target_hot_replica;
  new_spec.auto_managed = false;

  TableCatalogEntry updated = cur;
  updated.columnar_mode = target_mode;
  updated.pax_ledger_artifact_id = target_ledger_aid;
  updated.columnar_replica = new_spec;
  updated.toast_options = target_toast;

  // Determine whether we can perform non-blocking online backfill directly
  // against a fresh `REPEATABLE_READ READ_ONLY` snapshot (pure reloptions
  // statement with zero prior uncommitted schema/data mutations in `txn`).
  const bool can_online_backfill =
      pure_reloptions_stmt && !txn->HasMetaWrites() &&
      !txn->HasCommittedDataWrites() &&
      ctx.services.columnar_manager != nullptr && ctx.txn_mgr != nullptr &&
      out_prebuilt != nullptr;

  if (can_online_backfill) {
    // 1. Subscribe `ChangeStream` strictly BEFORE opening `backfill_txn` so
    //    `backfill_read_ts >= pre_backfill_sub.attached_visible_ts()`.
    ChangeStream::Subscription pre_backfill_sub;
    if (ChangeStream* cs = ctx.txn_mgr->change_stream(); cs != nullptr) {
      pre_backfill_sub = cs->Subscribe({cur.table_id});
    }

    // 2. Open a fresh `REPEATABLE_READ READ_ONLY` snapshot transaction pinning
    //    `OldestActiveReadTs <= backfill_read_ts` so RocksDB GC cannot advance
    //    `FullHistoryTsLow()` past `backfill_read_ts + 1` during backfill.
    std::unique_ptr<Transaction> backfill_txn = ctx.txn_mgr->Begin(
        IsolationLevel::REPEATABLE_READ, AccessMode::READ_ONLY,
        /*deferrable=*/false, ctx.conn_id);
    if (backfill_txn == nullptr) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ALTER TABLE columnar backfill failed to open snapshot transaction");
    }
    const uint64_t backfill_read_ts = backfill_txn->read_ts();

    struct BackfillTxnCloser {
      TxnManager* mgr = nullptr;
      std::unique_ptr<Transaction> txn;
      void CloseNow() noexcept {
        if (mgr != nullptr && txn != nullptr) {
          mgr->Abort(txn.get());
          txn.reset();
        }
      }
      ~BackfillTxnCloser() noexcept { CloseNow(); }
    } backfill_guard{ctx.txn_mgr, std::move(backfill_txn)};

    // 3. Stream committed rows at `backfill_read_ts` into immutable `.pax`
    //    segments + atomic `manifest.pb` under `<data_dir>/columnar/r_<new_rid>/`.
    auto table_for_backfill =
        std::make_shared<const TableCatalogEntry>(updated);
    std::function<Status()> cancel_check;
    if (exec_ctx != nullptr) {
      cancel_check = [exec_ctx]() {
        return exec_ctx->CheckCancelled();
      };
    }

    if (Status build_st =
            ctx.services.columnar_manager->PrebuildReplicaSnapshotToDir(
                table_for_backfill, new_rid, backfill_read_ts, cancel_check);
        !build_st.ok()) {
      return build_st;
    }

    // 4. Close `backfill_txn` cleanly now that `manifest.pb` is durably written.
    backfill_guard.CloseNow();

    ddl::PrebuiltSidecarBackfill prebuilt;
    prebuilt.kind = SidecarKind::COLUMNAR_REPLICA;
    prebuilt.table_id = cur.table_id;
    prebuilt.new_replica_id = new_rid;
    prebuilt.old_replica_id = old_rid;
    prebuilt.backfill_read_ts = backfill_read_ts;
    prebuilt.staging_dir =
        ctx.services.columnar_manager->ReplicaDirPath(new_rid);
    prebuilt.pre_backfill_sub = std::move(pre_backfill_sub);
    prebuilt.cleanup_on_destroy = true;

    TableOverlayMutationFlags flags;
    flags.replica_only = true;
    flags.prebuilt_columnar_replica_activated = true;
    if (old_rid != 0) {
      flags.retired_sidecars.push_back(
          RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA, old_rid});
    }
    if (retired_ledger_aid != 0) {
      flags.retired_sidecars.push_back(RetiredSidecarArtifact{
          SidecarKind::COLUMNAR_REPLICA, retired_ledger_aid});
    }

    if (Status st =
            catalog->StageTableMutationInTxn(txn, table_for_backfill, flags);
        !st.ok()) {
      return st;
    }
    if (Status st = txn->CommitStatement(); !st.ok()) {
      return st;
    }

    *out_prebuilt = std::move(prebuilt);
    RSQL_LOG(AUDIT, INFO, "ddl_alter_columnar_replica",
             KV("table_id", cur.table_id), KV("table", cur.table_name),
             KV("enabled", true), KV("replica_id", new_rid),
             KV("online_backfill", true));
    return Status::Ok();
  }

  // Fallback path (mixed schema+reloption `ALTER TABLE` under
  // `ACCESS_EXCLUSIVE` or repeated reloptions actions in one statement): clean
  // up any superseded prebuilt staging dir and let post-commit
  // `ColumnarManager::OnReplicaCommitted` build the replica once from the
  // final committed schema and rows.
  if (out_prebuilt != nullptr && out_prebuilt->has_value()) {
    (*out_prebuilt)->CleanupStagingDirNow();
    out_prebuilt->reset();
  }

  TableOverlayMutationFlags flags;
  flags.replica_only = pure_reloptions_stmt;
  flags.prebuilt_columnar_replica_activated = false;
  if (old_rid != 0) {
    flags.retired_sidecars.push_back(
        RetiredSidecarArtifact{SidecarKind::COLUMNAR_REPLICA, old_rid});
  }
  if (retired_ledger_aid != 0) {
    flags.retired_sidecars.push_back(RetiredSidecarArtifact{
        SidecarKind::COLUMNAR_REPLICA, retired_ledger_aid});
  }

  if (Status st = catalog->StageTableMutationInTxn(
          txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
          flags);
      !st.ok()) {
    return st;
  }
  if (Status st = txn->CommitStatement(); !st.ok()) {
    return st;
  }

  RSQL_LOG(AUDIT, INFO, "ddl_alter_columnar_replica",
           KV("table_id", cur.table_id), KV("table", cur.table_name),
           KV("enabled", true), KV("replica_id", new_rid),
           KV("online_backfill", false));
  return Status::Ok();
}

}  // namespace

// =============================================================================
// ddl::ExecuteAlterTableStatement
// =============================================================================

namespace ddl {

Result<DdlResult> ExecuteAlterTableStatement(const ast::AlterTableStmt& stmt,
                                             const DdlContext& ctx) {
  if (ctx.services.catalog == nullptr || ctx.txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ddl::ExecuteAlterTableStatement called without catalog or txn");
  }

  Catalog* catalog = ctx.services.catalog;
  Transaction* txn = ctx.txn;
  const CatalogView cat_view = ctx.catalog_view();

  if (stmt.schema_name == "pg_catalog") {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot alter system catalog relation in schema \"pg_catalog\"");
  }

  auto rel_res = cat_view.ResolveRelation(stmt.schema_name, stmt.table_name);
  if (!rel_res.ok()) {
    if (stmt.if_exists &&
        rel_res.status().sql_state() == SqlState::INVALID_SCHEMA_NAME) {
      return DdlResult{.command_tag = "ALTER TABLE"};
    }
    return rel_res.status();
  }

  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::VIEW ||
      rel.kind == ResolvedRelationKind::MATVIEW ||
      rel.kind == ResolvedRelationKind::SEQUENCE ||
      rel.kind == ResolvedRelationKind::VIRTUAL_PG_CATALOG) {
    return Status::Errorf(SqlState::WRONG_OBJECT_TYPE, "\"{}\" is not a table",
                          stmt.table_name);
  }
  if (rel.kind == ResolvedRelationKind::NONE || rel.table == nullptr) {
    if (stmt.if_exists) {
      return DdlResult{.command_tag = "ALTER TABLE"};
    }
    return Status::Errorf(
        SqlState::UNDEFINED_TABLE, "relation \"{}\" does not exist",
        stmt.schema_name.empty() ? stmt.table_name
                                 : (stmt.schema_name + "." + stmt.table_name));
  }

  const std::shared_ptr<const TableCatalogEntry>& initial_tbl = rel.table;
  if (initial_tbl->is_internal_backing ||
      initial_tbl->schema_name == Catalog::kInternalSchemaName) {
    return Status::Errorf(
        SqlState::INSUFFICIENT_PRIVILEGE,
        "permission denied to alter internal relation \"{}.{}\"",
        initial_tbl->schema_name, initial_tbl->table_name);
  }

  if (Status st = Catalog::CheckTableSnapshotCompatible(*initial_tbl, *txn);
      !st.ok()) {
    return st;
  }
  if (Status st =
          catalog->CheckTableWriteCompatible(initial_tbl->table_id, *txn);
      !st.ok()) {
    return st;
  }

  ExecContext effective_ctx =
      BuildDdlExecContext(ctx, /*allow_parallel=*/false, txn->start_pg_usecs());
  effective_ctx.config.txn = txn;
  effective_ctx.services.catalog = catalog;

  const auto start_tp = std::chrono::steady_clock::now();
  const uint32_t target_tid = initial_tbl->table_id;
  std::string current_table_name = initial_tbl->table_name;
  AlterTableExecStats stats;

  bool pure_reloptions_stmt = !stmt.actions.empty();
  for (const ast::AlterTableAction& act : stmt.actions) {
    if (act.kind != ast::AlterTableActionKind::SET_RELOPTIONS &&
        act.kind != ast::AlterTableActionKind::RESET_RELOPTIONS) {
      pure_reloptions_stmt = false;
      continue;
    }
    if (stmt.actions.size() > 1u) {
      for (const ast::TableStorageOption& opt : act.storage_options) {
        std::string key;
        key.reserve(opt.key.size());
        for (char ch : opt.key) {
          key.push_back(text_utils::ToLowerAscii(ch));
        }
        if (key == "columnar_tier") {
          return Status::Error(
              SqlState::FEATURE_NOT_SUPPORTED,
              "cannot combine columnar_tier transition with other ALTER TABLE "
              "actions or storage options");
        }
      }
    }
  }
  std::optional<PrebuiltSidecarBackfill> prebuilt_backfill;
  std::vector<PrebuiltSidecarBackfill> extra_prebuilt_backfills;

  auto dispatch_single_action =
      [&](const TableCatalogEntry& target_cur, const ast::AlterTableAction& act,
          std::string* out_name,
          const ChildAddColumnOverrides* child_add_overrides =
              nullptr) -> Status {
    switch (act.kind) {
      case ast::AlterTableActionKind::RENAME_TABLE:
        return HandleRenameTable(target_cur, act, catalog, txn, &effective_ctx,
                                 out_name);

      case ast::AlterTableActionKind::RENAME_COLUMN:
        return HandleRenameColumn(target_cur, act, catalog, txn,
                                  &effective_ctx);

      case ast::AlterTableActionKind::SET_DEFAULT:
      case ast::AlterTableActionKind::DROP_DEFAULT:
        return HandleSetOrDropDefault(target_cur, act, catalog, txn,
                                      &effective_ctx);

      case ast::AlterTableActionKind::DROP_EXPRESSION:
        return HandleDropExpression(target_cur, act, catalog, txn);

      case ast::AlterTableActionKind::SET_NOT_NULL:
      case ast::AlterTableActionKind::DROP_NOT_NULL:
        return HandleSetOrDropNotNull(target_cur, act, catalog, txn,
                                      &effective_ctx);

      case ast::AlterTableActionKind::ADD_CHECK:
        return HandleAddCheck(target_cur, act, catalog, txn, &effective_ctx);

      case ast::AlterTableActionKind::ADD_UNIQUE:
        return HandleAddUnique(target_cur, act, catalog, txn, &effective_ctx);

      case ast::AlterTableActionKind::ADD_FOREIGN_KEY:
        return HandleAddForeignKey(target_cur, act, catalog, txn,
                                   &effective_ctx);

      case ast::AlterTableActionKind::ADD_PRIMARY_KEY:
        return HandleAddPrimaryKey(target_cur, act, catalog, txn,
                                   &effective_ctx, &stats);

      case ast::AlterTableActionKind::DROP_CONSTRAINT:
        return HandleDropConstraint(target_cur, act, catalog, txn,
                                    &effective_ctx, &stats);

      case ast::AlterTableActionKind::ADD_COLUMN:
        return HandleAddColumn(target_cur, act, catalog, txn, &effective_ctx,
                               &stats, child_add_overrides);

      case ast::AlterTableActionKind::DROP_COLUMN:
        return HandleDropColumn(target_cur, act, catalog, txn, &effective_ctx,
                                &stats);

      case ast::AlterTableActionKind::ALTER_COLUMN_TYPE:
        return HandleAlterColumnType(target_cur, act, catalog, txn,
                                     &effective_ctx, &stats);

      case ast::AlterTableActionKind::SET_RELOPTIONS:
      case ast::AlterTableActionKind::RESET_RELOPTIONS:
        if (target_cur.IsPartitionedParent()) {
          return ExecuteAlterParentRelOptionsInTxn(
              target_cur, act, ctx, pure_reloptions_stmt,
              [&](const TableCatalogEntry& child,
                  const ast::AlterTableAction& child_act) -> Status {
                std::optional<PrebuiltSidecarBackfill> child_pb;
                Status st = HandleSetOrResetRelOptions(
                    child, child_act, ctx, pure_reloptions_stmt, catalog, txn,
                    &effective_ctx, &child_pb);
                if (!st.ok()) {
                  return st;
                }
                if (child_pb.has_value()) {
                  extra_prebuilt_backfills.push_back(std::move(*child_pb));
                }
                return Status::Ok();
              });
        }
        return HandleSetOrResetRelOptions(target_cur, act, ctx,
                                          pure_reloptions_stmt, catalog, txn,
                                          &effective_ctx, &prebuilt_backfill);

      case ast::AlterTableActionKind::ATTACH_PARTITION:
        return ExecuteAttachPartitionInTxn(target_cur, act, ctx,
                                           &extra_prebuilt_backfills);

      case ast::AlterTableActionKind::DETACH_PARTITION:
        return ExecuteDetachPartitionInTxn(target_cur, act, ctx);
    }
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "unknown AlterTableActionKind");
  };

  for (const ast::AlterTableAction& act : stmt.actions) {
    if (Status st = effective_ctx.CheckCancelled(); !st.ok()) {
      return st;
    }

    // Re-fetch the latest staged `TableCatalogEntry` from the txn's RYOW
    // catalog view before each action so multi-action `ALTER TABLE` chains
    // observe earlier steps.
    auto cur_res = cat_view.GetTableById(target_tid);
    if (!cur_res.ok()) {
      return cur_res.status();
    }
    const TableCatalogEntry& cur = *cur_res.value();

    if (Status guard_st =
            Binder::ValidateAlterPartitionedTableAction(cur, act, cat_view);
        !guard_st.ok()) {
      return guard_st;
    }

    // Snapshot pre-action parent indexes/checks/FKs when cascading schema DDL
    // to child partitions so newly added constraints can be marked
    // `is_inherited = true` and linked unique indexes (`parent_index_id`) can
    // be matched cleanly on both `ADD UNIQUE` and `DROP CONSTRAINT`.
    const bool cascade_to_children =
        cur.IsPartitionedParent() &&
        act.kind != ast::AlterTableActionKind::RENAME_TABLE &&
        act.kind != ast::AlterTableActionKind::SET_RELOPTIONS &&
        act.kind != ast::AlterTableActionKind::RESET_RELOPTIONS &&
        act.kind != ast::AlterTableActionKind::ATTACH_PARTITION &&
        act.kind != ast::AlterTableActionKind::DETACH_PARTITION;

    struct DroppedParentFkSig {
      uint32_t ref_table_id = 0;
      std::vector<std::string> col_names;
      std::vector<uint32_t> ref_col_ids;
      ForeignKeyAction on_delete = ForeignKeyAction::NO_ACTION;
      ForeignKeyAction on_update = ForeignKeyAction::NO_ACTION;
    };

    uint32_t dropped_parent_unique_idx_id = 0;
    std::optional<std::string> dropped_parent_check_expr_sql;
    std::optional<DroppedParentFkSig> dropped_parent_fk_sig;
    size_t pre_parent_cols = UserColCount(cur);
    size_t pre_parent_indexes = cur.indexes.size();
    size_t pre_parent_checks = cur.check_constraints.size();
    size_t pre_parent_fks = cur.foreign_keys.size();
    if (cascade_to_children &&
        act.kind == ast::AlterTableActionKind::DROP_CONSTRAINT) {
      for (const IndexCatalogEntry& pidx : cur.indexes) {
        if (pidx.is_constraint && pidx.index_name == act.constraint_name) {
          dropped_parent_unique_idx_id = pidx.index_id;
          break;
        }
      }
      if (dropped_parent_unique_idx_id == 0) {
        for (const CheckConstraintDef& pchk : cur.check_constraints) {
          if (pchk.name == act.constraint_name) {
            dropped_parent_check_expr_sql = pchk.expr_sql;
            break;
          }
        }
      }
      if (dropped_parent_unique_idx_id == 0 &&
          !dropped_parent_check_expr_sql.has_value()) {
        for (const ForeignKeyConstraintDef& pfk : cur.foreign_keys) {
          if (pfk.name == act.constraint_name) {
            DroppedParentFkSig sig;
            sig.ref_table_id = pfk.ref_table_id;
            sig.ref_col_ids = pfk.ref_col_ids;
            sig.on_delete = pfk.on_delete;
            sig.on_update = pfk.on_update;
            for (uint32_t cid : pfk.col_ids) {
              if (auto idx = cur.FindColumnIndexById(cid); idx.has_value()) {
                sig.col_names.push_back(cur.columns[*idx].name);
              }
            }
            dropped_parent_fk_sig = std::move(sig);
            break;
          }
        }
      }
    }

    Status act_st = dispatch_single_action(cur, act, &current_table_name);
    if (!act_st.ok()) {
      return act_st;
    }

    if (cascade_to_children) {
      auto after_parent_res = cat_view.GetTableById(target_tid);
      if (!after_parent_res.ok()) {
        return after_parent_res.status();
      }
      const TableCatalogEntry& after_parent = *after_parent_res.value();

      uint32_t new_parent_unique_idx_id = 0;
      if (act.kind == ast::AlterTableActionKind::ADD_UNIQUE &&
          after_parent.indexes.size() > pre_parent_indexes) {
        new_parent_unique_idx_id = after_parent.indexes.back().index_id;
      }

      // Prepare child `ADD_COLUMN` overrides when parent added a new column
      // (preserving PG-exact parent-only `IDENTITY` ownership, sharing
      // parent-owned `SERIAL` sequences, and propagating inline `CHECK`/`FK`
      // constraint names + `is_inherited = true`).
      ChildAddColumnOverrides child_add_overrides;
      const ChildAddColumnOverrides* child_add_overrides_ptr = nullptr;
      if (act.kind == ast::AlterTableActionKind::ADD_COLUMN &&
          UserColCount(after_parent) > pre_parent_cols) {
        child_add_overrides.is_inherited_child = true;
        const ColumnDef& added_parent_col =
            after_parent.columns[pre_parent_cols];
        if (added_parent_col.identity != IdentityKind::NONE &&
            added_parent_col.identity_seq_id != 0) {
          child_add_overrides.inherited_identity_seq_id =
              added_parent_col.identity_seq_id;
        } else if (act.column_spec.is_serial &&
                   added_parent_col.default_expr_sql.has_value()) {
          child_add_overrides.inherited_serial_default_sql =
              *added_parent_col.default_expr_sql;
        }
        for (size_t i = pre_parent_checks;
             i < after_parent.check_constraints.size(); ++i) {
          child_add_overrides.inherited_check_names.push_back(
              after_parent.check_constraints[i].name);
        }
        for (size_t i = pre_parent_fks; i < after_parent.foreign_keys.size();
             ++i) {
          child_add_overrides.inherited_fk_names.push_back(
              after_parent.foreign_keys[i].name);
        }
        child_add_overrides_ptr = &child_add_overrides;
      }

      for (uint32_t cid : cat_view.GetChildPartitionIds(target_tid)) {
        auto child_res = cat_view.GetTableById(cid);
        if (!child_res.ok()) {
          return child_res.status();
        }
        const TableCatalogEntry& child_cur = *child_res.value();
        const size_t pre_c_checks = child_cur.check_constraints.size();
        const size_t pre_c_fks = child_cur.foreign_keys.size();
        const size_t pre_c_idxs = child_cur.indexes.size();

        // Build child-adapted action when `DROP CONSTRAINT` targets a linked
        // unique index or an inherited CHECK/FK whose child name differs from
        // parent's, or when `ADD UNIQUE`/`ADD CHECK`/`ADD FOREIGN KEY` needs
        // name adaptation/propagation.
        ast::AlterTableAction child_act_copy;
        const ast::AlterTableAction* child_act_ptr = &act;
        if (act.kind == ast::AlterTableActionKind::DROP_CONSTRAINT) {
          child_act_copy.kind = act.kind;
          child_act_copy.if_exists = act.if_exists;
          child_act_copy.cascade = act.cascade;
          child_act_copy.constraint_name = act.constraint_name;
          if (dropped_parent_unique_idx_id != 0) {
            for (const IndexCatalogEntry& cidx : child_cur.indexes) {
              if (cidx.parent_index_id == dropped_parent_unique_idx_id) {
                child_act_copy.constraint_name = cidx.index_name;
                break;
              }
            }
          } else if (dropped_parent_check_expr_sql.has_value()) {
            bool exact_found = false;
            for (const CheckConstraintDef& cchk : child_cur.check_constraints) {
              if (cchk.name == act.constraint_name) {
                exact_found = true;
                break;
              }
            }
            if (!exact_found) {
              for (const CheckConstraintDef& cchk :
                   child_cur.check_constraints) {
                if (cchk.is_inherited &&
                    cchk.expr_sql == *dropped_parent_check_expr_sql) {
                  child_act_copy.constraint_name = cchk.name;
                  break;
                }
              }
            }
          } else if (dropped_parent_fk_sig.has_value()) {
            bool exact_found = false;
            for (const ForeignKeyConstraintDef& cfk : child_cur.foreign_keys) {
              if (cfk.name == act.constraint_name) {
                exact_found = true;
                break;
              }
            }
            if (!exact_found) {
              std::vector<uint32_t> child_col_ids;
              child_col_ids.reserve(dropped_parent_fk_sig->col_names.size());
              for (const std::string& cname :
                   dropped_parent_fk_sig->col_names) {
                if (auto cidx = child_cur.FindColumnIndex(cname);
                    cidx.has_value()) {
                  child_col_ids.push_back(child_cur.columns[*cidx].col_id);
                }
              }
              for (const ForeignKeyConstraintDef& cfk :
                   child_cur.foreign_keys) {
                if (cfk.is_inherited &&
                    cfk.ref_table_id == dropped_parent_fk_sig->ref_table_id &&
                    cfk.col_ids == child_col_ids &&
                    cfk.ref_col_ids == dropped_parent_fk_sig->ref_col_ids &&
                    cfk.on_delete == dropped_parent_fk_sig->on_delete &&
                    cfk.on_update == dropped_parent_fk_sig->on_update) {
                  child_act_copy.constraint_name = cfk.name;
                  break;
                }
              }
            }
          }
          child_act_ptr = &child_act_copy;
        } else if (act.kind == ast::AlterTableActionKind::ADD_UNIQUE) {
          child_act_copy.kind = act.kind;
          child_act_copy.unique_spec = act.unique_spec;
          if (!child_act_copy.unique_spec.name.empty()) {
            child_act_copy.unique_spec.name =
                child_cur.table_name + "_" + child_act_copy.unique_spec.name;
          }
          child_act_ptr = &child_act_copy;
        } else if (act.kind == ast::AlterTableActionKind::ADD_FOREIGN_KEY &&
                   act.fk_spec.name.empty() &&
                   after_parent.foreign_keys.size() > pre_parent_fks) {
          child_act_copy.kind = act.kind;
          child_act_copy.fk_spec = act.fk_spec;
          const std::string& p_fk_name = after_parent.foreign_keys.back().name;
          const auto child_used = CollectTableConstraintNames(child_cur);
          if (!child_used.contains(p_fk_name)) {
            child_act_copy.fk_spec.name = p_fk_name;
          }
          child_act_ptr = &child_act_copy;
        }

        std::string unused_child_name = child_cur.table_name;
        Status child_st = dispatch_single_action(
            child_cur, *child_act_ptr, &unused_child_name,
            child_add_overrides_ptr);
        if (!child_st.ok()) {
          return child_st;
        }

        // Mark cascaded `CHECK`/`FK` as `is_inherited = true` (and propagate
        // unnamed parent `CHECK`'s auto-generated name if non-colliding), and
        // link newly created child `UNIQUE` constraint index to
        // `new_parent_unique_idx_id`.
        const bool mark_check =
            (act.kind == ast::AlterTableActionKind::ADD_CHECK &&
             after_parent.check_constraints.size() > pre_parent_checks);
        const bool mark_fk =
            (act.kind == ast::AlterTableActionKind::ADD_FOREIGN_KEY &&
             after_parent.foreign_keys.size() > pre_parent_fks);
        const bool link_uq = (new_parent_unique_idx_id != 0);
        if (mark_check || mark_fk || link_uq) {
          auto post_c = cat_view.GetTableById(cid);
          if (!post_c.ok()) {
            return post_c.status();
          }
          TableCatalogEntry patched = *post_c.value();
          bool dirty = false;
          if (mark_check && patched.check_constraints.size() > pre_c_checks) {
            CheckConstraintDef& cchk = patched.check_constraints.back();
            cchk.is_inherited = true;
            if (act.check_spec.name.empty()) {
              const std::string& p_chk_name =
                  after_parent.check_constraints.back().name;
              const auto prev_used = CollectTableConstraintNames(child_cur);
              if (!prev_used.contains(p_chk_name)) {
                cchk.name = p_chk_name;
              }
            }
            dirty = true;
          }
          if (mark_fk && patched.foreign_keys.size() > pre_c_fks) {
            patched.foreign_keys.back().is_inherited = true;
            dirty = true;
          }
          if (link_uq && patched.indexes.size() > pre_c_idxs) {
            patched.indexes.back().parent_index_id = new_parent_unique_idx_id;
            dirty = true;
          }
          if (dirty) {
            if (Status st = catalog->StageTableMutationInTxn(
                    txn,
                    std::make_shared<const TableCatalogEntry>(
                        std::move(patched)),
                    TableOverlayMutationFlags{});
                !st.ok()) {
              return st;
            }
          }
        }
      }
    }
  }

  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start_tp)
                                .count();
  RSQL_LOG(AUDIT, INFO, "ddl_alter_table", KV("conn_id", ctx.conn_id),
           KV("txn_id", txn->txn_id()), KV("in_txn", ctx.in_explicit_txn),
           KV("table_id", initial_tbl->table_id),
           KV("schema", initial_tbl->schema_name),
           KV("table", current_table_name), KV("actions", stmt.actions.size()),
           KV("mode", stats.full_rewrite ? "full_rewrite" : "instant"),
           KV("rows_rewritten", stats.rows_rewritten),
           KV("spilled", stats.spilled),
           KV("elapsed_ms", LogFixed2{elapsed_ms}));

  DdlResult res;
  res.command_tag = "ALTER TABLE";
  res.prebuilt_sidecar_backfill = std::move(prebuilt_backfill);
  res.extra_prebuilt_sidecar_backfills = std::move(extra_prebuilt_backfills);
  return res;
}

}  // namespace ddl
}  // namespace rocksql
