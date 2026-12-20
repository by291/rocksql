// =============================================================================
// server/mdl_extractor.cpp — Pre-Bind AST Metadata Lock (MDL) Target Extractor
// =============================================================================

#include "server/mdl_extractor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/index_am.hpp"
#include "catalog/partition_directory.hpp"
#include "catalog/pg_catalog_virtual.hpp"
#include "common/base/sql_ident.hpp"
#include "function/graph_query_provider.hpp"
#include "parser/ast.hpp"
#include "parser/ast_visitor.hpp"

namespace rocksql {
namespace {

using CteNameSet = std::unordered_set<std::string_view>;

// Extracts a static SQL qualified identifier from a string literal `'name'` or
// `'schema.name'`, optionally wrapped in `'...'::regclass` when
// `allow_regclass_cast` is true (shared by sequence functions `nextval` /
// `currval` / `setval` and all 10 `graph_*` index-backed SQL built-ins).
bool TryExtractStaticQualifiedName(const ast::Expr* arg,
                                   bool allow_regclass_cast,
                                   std::string* schema_out,
                                   std::string* name_out) {
  if (arg == nullptr) {
    return false;
  }

  const ast::Expr* inner = arg;
  if (allow_regclass_cast && inner->kind == ast::ExprKind::TYPE_CAST) {
    const auto& tc = static_cast<const ast::TypeCastExpr&>(*inner);
    if (!tc.is_regclass) {
      return false;
    }
    inner = tc.arg.get();
    if (inner == nullptr) {
      return false;
    }
  }

  if (inner->kind != ast::ExprKind::LITERAL) {
    return false;
  }
  const auto& lit = static_cast<const ast::LiteralExpr&>(*inner);
  if (lit.value.Type().id != TypeId::TEXT || lit.value.IsNull()) {
    return false;
  }
  return ParseQualifiedIdentifier(lit.value.GetText(), schema_out, name_out);
}

// Collects raw MDL targets from unbound AST nodes while faithfully mirroring
// `Binder`'s lexical CTE shadowing and virtual `pg_catalog` resolution rules.
class MdlCollector {
 public:
  explicit MdlCollector(const CatalogView& catalog) noexcept
      : catalog_(catalog) {}

  void WalkStatement(const ast::Statement& stmt) {
    switch (stmt.kind) {
      case ast::StmtKind::CREATE_SCHEMA: {
        const auto& s = static_cast<const ast::CreateSchemaStmt&>(stmt);
        AddSchemaTarget(s.schema_name, RowLockMode::EXCLUSIVE);
        return;
      }

      case ast::StmtKind::DROP_SCHEMA: {
        const auto& s = static_cast<const ast::DropSchemaStmt&>(stmt);
        for (const std::string& sch : s.schema_names) {
          AddSchemaTarget(sch, RowLockMode::EXCLUSIVE);
        }
        return;
      }

      case ast::StmtKind::ALTER_SCHEMA: {
        const auto& s = static_cast<const ast::AlterSchemaStmt&>(stmt);
        AddSchemaTarget(s.old_name, RowLockMode::EXCLUSIVE);
        AddSchemaTarget(s.new_name, RowLockMode::EXCLUSIVE);
        return;
      }

      case ast::StmtKind::CREATE_TYPE: {
        const auto& s = static_cast<const ast::CreateTypeStmt&>(stmt);
        const std::string target_schema = ResolveCreationSchema(s.schema_name);
        AddSchemaTarget(target_schema, RowLockMode::SHARE);
        AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::TYPE,
                  target_schema, s.type_name, RowLockMode::EXCLUSIVE,
                  /*check_virtual_unqualified=*/false);
        for (const ast::TypeFieldSpec& f : s.fields) {
          AddTypeRefTarget(f.type_ref, RowLockMode::SHARE);
        }
        return;
      }

      case ast::StmtKind::DROP_TYPE: {
        const auto& s = static_cast<const ast::DropTypeStmt&>(stmt);
        for (const ast::TableRef& ref : s.targets) {
          const std::string target_schema =
              ResolveTypeLookupSchema(ref.schema_name, ref.table_name);
          AddSchemaTarget(target_schema, RowLockMode::SHARE);
          AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::TYPE,
                    target_schema, ref.table_name, RowLockMode::EXCLUSIVE,
                    /*check_virtual_unqualified=*/false);
        }
        return;
      }

      case ast::StmtKind::CREATE_VIEW: {
        const auto& s = static_cast<const ast::CreateViewStmt&>(stmt);
        const std::string target_schema = ResolveCreationSchema(s.schema_name);
        AddSchemaTarget(target_schema, RowLockMode::SHARE);
        AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                  target_schema, s.view_name, RowLockMode::EXCLUSIVE,
                  /*check_virtual_unqualified=*/false);
        if (s.query != nullptr) {
          CteNameSet empty_ctes;
          WalkSelect(*s.query, empty_ctes);
        }
        return;
      }

      case ast::StmtKind::CREATE_STATISTICS: {
        const auto& s = static_cast<const ast::CreateStatisticsStmt&>(stmt);
        const std::string tbl_schema =
            ResolveLookupSchema(s.table_schema, s.table_name);
        AddSchemaTarget(tbl_schema, RowLockMode::ACCESS_SHARE);
        // `ShareUpdateExclusiveLock` allows concurrent `SELECT` and DML while
        // serializing peer `ANALYZE` / stats DDL / `CREATE INDEX` / schema DDL.
        AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                  tbl_schema, s.table_name, RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                  /*check_virtual_unqualified=*/false);

        if (!s.stat_name.empty()) {
          const std::string stat_schema = ResolveCreationSchema(s.schema_name);
          AddSchemaTarget(stat_schema, RowLockMode::ACCESS_SHARE);
          AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::STATISTIC,
                    stat_schema, s.stat_name, RowLockMode::ACCESS_EXCLUSIVE,
                    /*check_virtual_unqualified=*/false);
        }
        return;
      }

      case ast::StmtKind::DROP_STATISTICS: {
        const auto& s = static_cast<const ast::DropStatisticsStmt&>(stmt);
        for (const ast::TableRef& ref : s.targets) {
          if (ref.schema_name == Catalog::kPgCatalogSchema ||
              ref.table_name.empty()) {
            continue;
          }
          std::string stat_schema = ref.schema_name;
          if (static_cast<bool>(catalog_)) {
            if (auto resolved =
                    catalog_.ResolveExtendedStat(stat_schema, ref.table_name);
                resolved.ok()) {
              stat_schema = resolved.value().def.schema_name;
              if (auto tbl_res =
                      catalog_.GetTableById(resolved.value().table_id);
                  tbl_res.ok() && tbl_res.value() != nullptr) {
                AddSchemaTarget(tbl_res.value()->schema_name,
                                RowLockMode::ACCESS_SHARE);
                AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                          tbl_res.value()->schema_name,
                          tbl_res.value()->table_name,
                          RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                          /*check_virtual_unqualified=*/false);
              }
            }
          }
          if (stat_schema.empty()) {
            stat_schema = ResolveCreationSchema("");
          }
          AddSchemaTarget(stat_schema, RowLockMode::ACCESS_SHARE);
          AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::STATISTIC,
                    stat_schema, ref.table_name, RowLockMode::ACCESS_EXCLUSIVE,
                    /*check_virtual_unqualified=*/false);
        }
        return;
      }

      case ast::StmtKind::DROP_VIEW: {
        const auto& s = static_cast<const ast::DropViewStmt&>(stmt);
        for (const ast::TableRef& ref : s.targets) {
          const std::string target_schema =
              ResolveLookupSchema(ref.schema_name, ref.table_name);
          AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                    target_schema, ref.table_name, RowLockMode::EXCLUSIVE,
                    /*check_virtual_unqualified=*/false);
        }
        return;
      }

      case ast::StmtKind::ALTER_VIEW: {
        const auto& s = static_cast<const ast::AlterViewStmt&>(stmt);
        const std::string target_schema =
            ResolveLookupSchema(s.schema_name, s.view_name);
        AddSchemaTarget(target_schema, RowLockMode::SHARE);
        AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                  target_schema, s.view_name, RowLockMode::EXCLUSIVE,
                  /*check_virtual_unqualified=*/false);
        if (!s.new_name.empty()) {
          AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                    target_schema, s.new_name, RowLockMode::EXCLUSIVE,
                    /*check_virtual_unqualified=*/false);
        }
        return;
      }

      case ast::StmtKind::CREATE_MATERIALIZED_VIEW: {
        const auto& s = static_cast<const ast::CreateMaterializedViewStmt&>(stmt);
        const std::string target_schema = ResolveCreationSchema(s.schema_name);
        AddSchemaTarget(target_schema, RowLockMode::SHARE);
        AddSchemaTarget(Catalog::kInternalSchemaName, RowLockMode::SHARE);
        AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                  target_schema, s.mv_name, RowLockMode::EXCLUSIVE,
                  /*check_virtual_unqualified=*/false);
        if (s.query != nullptr) {
          CteNameSet empty_ctes;
          WalkSelect(*s.query, empty_ctes);
        }
        return;
      }

      case ast::StmtKind::REFRESH_MATERIALIZED_VIEW: {
        const auto& s =
            static_cast<const ast::RefreshMaterializedViewStmt&>(stmt);
        const std::string target_schema =
            ResolveLookupSchema(s.schema_name, s.mv_name);
        AddSchemaTarget(target_schema, RowLockMode::SHARE);
        AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                  target_schema, s.mv_name, RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                  /*check_virtual_unqualified=*/false);
        return;
      }

      case ast::StmtKind::ALTER_MATERIALIZED_VIEW: {
        const auto& s = static_cast<const ast::AlterMaterializedViewStmt&>(stmt);
        const std::string target_schema =
            ResolveLookupSchema(s.schema_name, s.mv_name);
        AddSchemaTarget(target_schema, RowLockMode::SHARE);
        AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                  target_schema, s.mv_name, RowLockMode::EXCLUSIVE,
                  /*check_virtual_unqualified=*/false);
        return;
      }

      case ast::StmtKind::RENAME_MATERIALIZED_VIEW: {
        const auto& s =
            static_cast<const ast::RenameMaterializedViewStmt&>(stmt);
        const std::string target_schema =
            ResolveLookupSchema(s.schema_name, s.mv_name);
        AddSchemaTarget(target_schema, RowLockMode::SHARE);
        AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                  target_schema, s.mv_name, RowLockMode::EXCLUSIVE,
                  /*check_virtual_unqualified=*/false);
        if (!s.new_name.empty()) {
          AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                    target_schema, s.new_name, RowLockMode::EXCLUSIVE,
                    /*check_virtual_unqualified=*/false);
        }
        return;
      }

      case ast::StmtKind::DROP_MATERIALIZED_VIEW: {
        const auto& s = static_cast<const ast::DropMaterializedViewStmt&>(stmt);
        for (const ast::TableRef& ref : s.targets) {
          const std::string target_schema =
              ResolveLookupSchema(ref.schema_name, ref.table_name);
          AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                    target_schema, ref.table_name, RowLockMode::EXCLUSIVE,
                    /*check_virtual_unqualified=*/false);
        }
        return;
      }

      case ast::StmtKind::CREATE_TABLE: {
        const auto& s = static_cast<const ast::CreateTableStmt&>(stmt);
        const std::string target_schema = ResolveCreationSchema(s.schema_name);
        // `Binder::BindCreateTable` only rejects explicit `pg_catalog.*`;
        // unqualified `CREATE TABLE pg_class` targets the active creation
        // schema, so we must NOT treat unqualified virtual names as bypassed.
        AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                  target_schema, s.table_name, RowLockMode::EXCLUSIVE,
                  /*check_virtual_unqualified=*/false);

        // Explicitly named `PRIMARY KEY` and `UNIQUE` constraints reserve an
        // index name in the same schema; lock them in `INDEX` domain
        // (`TABLE < INDEX`).
        if (!s.pk_constraint_name.empty()) {
          AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                    target_schema, s.pk_constraint_name, RowLockMode::EXCLUSIVE,
                    /*check_virtual_unqualified=*/false);
        }
        for (const ast::ColumnSpec& col : s.columns) {
          AddTypeRefTarget(col.type_ref, RowLockMode::SHARE);
          if (col.is_primary_key && !col.pk_constraint_name.empty()) {
            AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                      target_schema, col.pk_constraint_name,
                      RowLockMode::EXCLUSIVE,
                      /*check_virtual_unqualified=*/false);
          }
          if (col.is_unique && !col.unique_constraint_name.empty()) {
            AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                      target_schema, col.unique_constraint_name,
                      RowLockMode::EXCLUSIVE,
                      /*check_virtual_unqualified=*/false);
          }
          // Inline `REFERENCES parent`: acquire `ShareRowExclusiveLock` on the
          // parent table so concurrent parent `SELECT`s proceed unblocked while
          // parent DML (`RowExclusiveLock`) and peer FK creations serialize.
          for (const ast::ForeignKeySpec& fk : col.foreign_keys) {
            AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                      ResolveLookupSchema(fk.ref_schema, fk.ref_table),
                      fk.ref_table, RowLockMode::SHARE_ROW_EXCLUSIVE,
                      /*check_virtual_unqualified=*/false);
          }
        }
        for (const ast::UniqueConstraintSpec& uq : s.unique_constraints) {
          if (!uq.name.empty()) {
            AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                      target_schema, uq.name, RowLockMode::ACCESS_EXCLUSIVE,
                      /*check_virtual_unqualified=*/false);
          }
        }
        for (const ast::ForeignKeySpec& fk : s.foreign_keys) {
          AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                    ResolveLookupSchema(fk.ref_schema, fk.ref_table),
                    fk.ref_table, RowLockMode::SHARE_ROW_EXCLUSIVE,
                    /*check_virtual_unqualified=*/false);
        }

        // Declarative partition child creation (`CREATE TABLE child PARTITION
        // OF parent`): lock `parent` in `SHARE_UPDATE_EXCLUSIVE` (serializing
        // peer topology DDL while allowing concurrent `ROW_EXCLUSIVE` DML on
        // untouched sibling partitions), `DEFAULT` sibling (if any and child is
        // non-default) in `ACCESS_SHARE` for conflict scanning, parent outgoing
        // FK targets in `SHARE_ROW_EXCLUSIVE`, and parent + cloned child index
        // names in `ACCESS_EXCLUSIVE`.
        if (s.partition_of_parent.has_value()) {
          const std::string parent_schema = ResolveLookupSchema(
              s.partition_of_parent->schema_name,
              s.partition_of_parent->table_name);
          AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                    parent_schema, s.partition_of_parent->table_name,
                    RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                    /*check_virtual_unqualified=*/false);

          if (static_cast<bool>(catalog_)) {
            if (auto p_res = catalog_.GetTable(
                    parent_schema, s.partition_of_parent->table_name);
                p_res.ok() && p_res.value() != nullptr) {
              const TableCatalogEntry& parent = *p_res.value();
              const bool creating_default =
                  s.partition_bound.has_value() && s.partition_bound->is_default;
              if (!creating_default) {
                if (auto dir = catalog_.GetPartitionDirectory(parent.table_id);
                    dir != nullptr && dir->default_partition_id() != 0) {
                  if (auto def_res =
                          catalog_.GetTableById(dir->default_partition_id());
                      def_res.ok() && def_res.value() != nullptr) {
                    // Lock the existing `DEFAULT` partition in `SHARE_LOCK`
                    // (blocks concurrent `ROW_EXCLUSIVE` writers while allowing
                    // `SELECT`s) so no uncommitted writer can slip a row
                    // matching the new sibling's bound past the `DEFAULT`
                    // conflict scan.
                    AddTarget(LockResourceKind::RELATION,
                              MdlObjectDomain::TABLE,
                              def_res.value()->schema_name,
                              def_res.value()->table_name,
                              RowLockMode::SHARE_LOCK,
                              /*check_virtual_unqualified=*/false);
                  }
                }
              }

              for (const ForeignKeyConstraintDef& fk : parent.foreign_keys) {
                if (auto ref_res = catalog_.GetTableById(fk.ref_table_id);
                    ref_res.ok() && ref_res.value() != nullptr) {
                  AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                            ref_res.value()->schema_name,
                            ref_res.value()->table_name,
                            RowLockMode::SHARE_ROW_EXCLUSIVE,
                            /*check_virtual_unqualified=*/false);
                }
              }

              for (const IndexCatalogEntry& pidx : parent.indexes) {
                AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                          pidx.schema_name, pidx.index_name,
                          RowLockMode::ACCESS_EXCLUSIVE,
                          /*check_virtual_unqualified=*/false);
                AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                          target_schema,
                          s.table_name + "_" + pidx.index_name,
                          RowLockMode::ACCESS_EXCLUSIVE,
                          /*check_virtual_unqualified=*/false);
              }
            }
          }
        }
        return;
      }

      case ast::StmtKind::CREATE_TABLE_AS: {
        const auto& s = static_cast<const ast::CreateTableAsStmt&>(stmt);
        const std::string target_schema = ResolveCreationSchema(s.schema_name);
        AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                  target_schema, s.table_name, RowLockMode::EXCLUSIVE,
                  /*check_virtual_unqualified=*/false);
        if (s.query != nullptr) {
          CteNameSet empty_ctes;
          WalkSelect(*s.query, empty_ctes);
        }
        return;
      }

      case ast::StmtKind::ALTER_TABLE: {
        const auto& s = static_cast<const ast::AlterTableStmt&>(stmt);
        // Resolve the target table's schema ONCE so `RENAME TO` and added
        // PK/UNIQUE constraint index names lock the exact same schema as the
        // target table (never drifting to `ResolveCreationSchema("")` when the
        // target table lives in a downstream `search_path` schema).
        const std::string target_schema =
            ResolveLookupSchema(s.schema_name, s.table_name);

        // Pure reloption `ALTER TABLE ... SET/RESET (...)` and declarative
        // partition topology mutations (`ATTACH PARTITION` / `DETACH
        // PARTITION`) acquire `SHARE_UPDATE_EXCLUSIVE` on the parent so
        // concurrent OLTP reads (`ACCESS_SHARE`) and writes (`ROW_EXCLUSIVE`)
        // on untouched sibling partitions continue unobstructed. Any mixed
        // schema-altering action escalates to `EXCLUSIVE` (`ACCESS_EXCLUSIVE`).
        bool share_update_only = !s.actions.empty();
        for (const ast::AlterTableAction& act : s.actions) {
          if (act.kind != ast::AlterTableActionKind::SET_RELOPTIONS &&
              act.kind != ast::AlterTableActionKind::RESET_RELOPTIONS &&
              act.kind != ast::AlterTableActionKind::ATTACH_PARTITION &&
              act.kind != ast::AlterTableActionKind::DETACH_PARTITION) {
            share_update_only = false;
            break;
          }
        }
        const RowLockMode table_lock_mode =
            share_update_only ? RowLockMode::SHARE_UPDATE_EXCLUSIVE
                              : RowLockMode::EXCLUSIVE;
        AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                  target_schema, s.table_name, table_lock_mode,
                  /*check_virtual_unqualified=*/false);

        for (const ast::AlterTableAction& act : s.actions) {
          switch (act.kind) {
            case ast::AlterTableActionKind::RENAME_TABLE:
              if (!act.new_name.empty()) {
                AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                          target_schema, act.new_name, RowLockMode::EXCLUSIVE,
                          /*check_virtual_unqualified=*/false);
              }
              break;
            case ast::AlterTableActionKind::ADD_COLUMN:
              AddTypeRefTarget(act.column_spec.type_ref, RowLockMode::SHARE);
              if (act.column_spec.is_primary_key &&
                  !act.column_spec.pk_constraint_name.empty()) {
                AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                          target_schema, act.column_spec.pk_constraint_name,
                          RowLockMode::EXCLUSIVE,
                          /*check_virtual_unqualified=*/false);
              }
              if (act.column_spec.is_unique &&
                  !act.column_spec.unique_constraint_name.empty()) {
                AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                          target_schema, act.column_spec.unique_constraint_name,
                          RowLockMode::EXCLUSIVE,
                          /*check_virtual_unqualified=*/false);
              }
              for (const ast::ForeignKeySpec& fk :
                   act.column_spec.foreign_keys) {
                AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                          ResolveLookupSchema(fk.ref_schema, fk.ref_table),
                          fk.ref_table, RowLockMode::SHARE_ROW_EXCLUSIVE,
                          /*check_virtual_unqualified=*/false);
              }
              if (act.column_spec.default_expr != nullptr) {
                CteNameSet empty_ctes;
                WalkExpr(act.column_spec.default_expr.get(), empty_ctes);
              }
              break;
            case ast::AlterTableActionKind::SET_DEFAULT:
              if (act.default_expr != nullptr) {
                CteNameSet empty_ctes;
                WalkExpr(act.default_expr.get(), empty_ctes);
              }
              break;
            case ast::AlterTableActionKind::ALTER_COLUMN_TYPE:
              AddTypeRefTarget(act.new_type_ref, RowLockMode::SHARE);
              if (act.using_expr != nullptr) {
                CteNameSet empty_ctes;
                WalkExpr(act.using_expr.get(), empty_ctes);
              }
              break;
            case ast::AlterTableActionKind::ADD_PRIMARY_KEY:
              if (!act.constraint_name.empty()) {
                AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                          target_schema, act.constraint_name,
                          RowLockMode::EXCLUSIVE,
                          /*check_virtual_unqualified=*/false);
              }
              break;
            case ast::AlterTableActionKind::ADD_UNIQUE:
              if (!act.unique_spec.name.empty()) {
                AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                          target_schema, act.unique_spec.name,
                          RowLockMode::EXCLUSIVE,
                          /*check_virtual_unqualified=*/false);
              }
              break;
            case ast::AlterTableActionKind::ADD_FOREIGN_KEY:
              AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                        ResolveLookupSchema(act.fk_spec.ref_schema,
                                            act.fk_spec.ref_table),
                        act.fk_spec.ref_table, RowLockMode::SHARE_ROW_EXCLUSIVE,
                        /*check_virtual_unqualified=*/false);
              break;
            case ast::AlterTableActionKind::ATTACH_PARTITION: {
              const std::string child_schema = ResolveLookupSchema(
                  act.partition_target.schema_name,
                  act.partition_target.table_name);
              AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                        child_schema, act.partition_target.table_name,
                        RowLockMode::ACCESS_EXCLUSIVE,
                        /*check_virtual_unqualified=*/false);

              if (static_cast<bool>(catalog_)) {
                if (auto p_res = catalog_.GetTable(target_schema, s.table_name);
                    p_res.ok() && p_res.value() != nullptr) {
                  const TableCatalogEntry& parent = *p_res.value();
                  const bool attaching_default =
                      act.partition_bound.has_value() &&
                      act.partition_bound->is_default;
                  if (!attaching_default) {
                    if (auto dir =
                            catalog_.GetPartitionDirectory(parent.table_id);
                        dir != nullptr && dir->default_partition_id() != 0) {
                      if (auto def_res = catalog_.GetTableById(
                              dir->default_partition_id());
                          def_res.ok() && def_res.value() != nullptr) {
                        // Lock the existing `DEFAULT` partition in `SHARE_LOCK`
                        // to block concurrent `ROW_EXCLUSIVE` writers while
                        // scanning `DEFAULT` for bound conflicts.
                        AddTarget(LockResourceKind::RELATION,
                                  MdlObjectDomain::TABLE,
                                  def_res.value()->schema_name,
                                  def_res.value()->table_name,
                                  RowLockMode::SHARE_LOCK,
                                  /*check_virtual_unqualified=*/false);
                      }
                    }
                  }

                  for (const ForeignKeyConstraintDef& fk : parent.foreign_keys) {
                    if (auto ref_res = catalog_.GetTableById(fk.ref_table_id);
                        ref_res.ok() && ref_res.value() != nullptr) {
                      AddTarget(LockResourceKind::RELATION,
                                MdlObjectDomain::TABLE,
                                ref_res.value()->schema_name,
                                ref_res.value()->table_name,
                                RowLockMode::SHARE_ROW_EXCLUSIVE,
                                /*check_virtual_unqualified=*/false);
                    }
                  }

                  for (const IndexCatalogEntry& pidx : parent.indexes) {
                    AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                              pidx.schema_name, pidx.index_name,
                              RowLockMode::ACCESS_EXCLUSIVE,
                              /*check_virtual_unqualified=*/false);
                    AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                              child_schema,
                              act.partition_target.table_name + "_" +
                                  pidx.index_name,
                              RowLockMode::ACCESS_EXCLUSIVE,
                              /*check_virtual_unqualified=*/false);
                  }
                }

                // Lock any existing indexes on `child` that may be matched and
                // linked (`parent_index_id`) during `ATTACH`.
                if (auto c_res = catalog_.GetTable(
                        child_schema, act.partition_target.table_name);
                    c_res.ok() && c_res.value() != nullptr) {
                  for (const IndexCatalogEntry& cidx : c_res.value()->indexes) {
                    AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                              cidx.schema_name, cidx.index_name,
                              RowLockMode::ACCESS_EXCLUSIVE,
                              /*check_virtual_unqualified=*/false);
                  }
                }
              }
              break;
            }
            case ast::AlterTableActionKind::DETACH_PARTITION: {
              const std::string child_schema = ResolveLookupSchema(
                  act.partition_target.schema_name,
                  act.partition_target.table_name);
              AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                        child_schema, act.partition_target.table_name,
                        RowLockMode::ACCESS_EXCLUSIVE,
                        /*check_virtual_unqualified=*/false);
              break;
            }
            default:
              break;
          }
        }
        return;
      }

      case ast::StmtKind::TRUNCATE: {
        const auto& s = static_cast<const ast::TruncateStmt&>(stmt);
        for (const ast::TableRef& ref : s.targets) {
          AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                    ref.schema_name, ref.table_name, RowLockMode::EXCLUSIVE,
                    /*check_virtual_unqualified=*/false);
        }
        return;
      }

      case ast::StmtKind::DROP_TABLE: {
        const auto& s = static_cast<const ast::DropTableStmt&>(stmt);
        // Same as `CREATE TABLE`: `Binder::BindDropTable` allows dropping a
        // `"public"` table even if its name matches a virtual `pg_catalog`
        // table, so only explicit `pg_catalog` schema is bypassed.
        auto add_drop_target = [&](const std::string& sch,
                                   const std::string& tbl) {
          AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE, sch,
                    tbl, RowLockMode::EXCLUSIVE,
                    /*check_virtual_unqualified=*/false);

          if (static_cast<bool>(catalog_) && sch != "pg_catalog" &&
              !tbl.empty()) {
            const std::string_view norm_schema =
                sch.empty() ? std::string_view{Catalog::kDefaultSchema}
                            : std::string_view{sch};
            if (auto tbl_res = catalog_.GetTable(norm_schema, tbl);
                tbl_res.ok()) {
              for (const SequenceCatalogEntry& seq :
                   catalog_.ListOwnedSequences(tbl_res.value()->table_id)) {
                AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::SEQUENCE,
                          seq.schema_name, seq.seq_name, RowLockMode::EXCLUSIVE,
                          /*check_virtual_unqualified=*/false);
              }
            }
          }
        };

        if (!s.targets.empty()) {
          for (const ast::TableRef& ref : s.targets) {
            add_drop_target(ref.schema_name, ref.table_name);
          }
        } else {
          add_drop_target(s.schema_name, s.table_name);
        }
        return;
      }

      case ast::StmtKind::CREATE_INDEX: {
        const auto& s = static_cast<const ast::CreateIndexStmt&>(stmt);
        // Resolve the owning table's schema ONCE via `search_path` so both
        // `TABLE` and `INDEX` targets lock the exact schema where `bind_ddl`
        // creates the index.
        //   - B-Tree `CREATE INDEX` acquires `ShareRowExclusiveLock` (allows
        //     concurrent reads, blocks concurrent DML during synchronous KV
        //     backfill).
        //   - Online sidecar `CREATE INDEX ... USING hnsw | bm25 | trigram |
        //     graph` acquires `ShareUpdateExclusiveLock` (allows concurrent
        //     OLTP reads AND DML writes while pre-building the artifact from a
        //     snapshot + `ChangeStream` catch-up, serializing peer DDL).
        const std::optional<IndexAccessMethod> parsed_am =
            ParseIndexAccessMethod(s.access_method);
        const bool is_online_sidecar_index =
            parsed_am.has_value() &&
            GetIndexAmDescriptor(*parsed_am).sidecar_kind.has_value();
        const RowLockMode tbl_mode = is_online_sidecar_index
                                         ? RowLockMode::SHARE_UPDATE_EXCLUSIVE
                                         : RowLockMode::SHARE_ROW_EXCLUSIVE;
        const std::string tbl_schema =
            ResolveLookupSchema(s.schema_name, s.table_name);
        AddSchemaTarget(tbl_schema, RowLockMode::ACCESS_SHARE);
        AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                  tbl_schema, s.table_name, tbl_mode,
                  /*check_virtual_unqualified=*/true);
        AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX, tbl_schema,
                  s.index_name, RowLockMode::ACCESS_EXCLUSIVE,
                  /*check_virtual_unqualified=*/false);

        // Cascading `CREATE INDEX ON parent`: expand `tbl_mode` to every
        // existing child partition and `ACCESS_EXCLUSIVE` to every child
        // index name that will be created atomically.
        if (static_cast<bool>(catalog_)) {
          if (auto p_res = catalog_.GetTable(tbl_schema, s.table_name);
              p_res.ok() && p_res.value() != nullptr &&
              p_res.value()->IsPartitionedParent()) {
            for (uint32_t cid :
                 catalog_.GetChildPartitionIds(p_res.value()->table_id)) {
              if (auto c_res = catalog_.GetTableById(cid);
                  c_res.ok() && c_res.value() != nullptr) {
                AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                          c_res.value()->schema_name, c_res.value()->table_name,
                          tbl_mode, /*check_virtual_unqualified=*/false);
                AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                          c_res.value()->schema_name,
                          c_res.value()->table_name + "_" + s.index_name,
                          RowLockMode::ACCESS_EXCLUSIVE,
                          /*check_virtual_unqualified=*/false);
              }
            }
          }
        }
        return;
      }

      case ast::StmtKind::DROP_INDEX: {
        const auto& s = static_cast<const ast::DropIndexStmt&>(stmt);
        AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                  s.schema_name, s.index_name, RowLockMode::EXCLUSIVE,
                  /*check_virtual_unqualified=*/false);

        // When `catalog_` is provided and the index currently exists, emit the
        // owning table's `RELATION` MDL target as well so
        // `CanonicalizeMdlTargets` orders `(TABLE, schema, table)` strictly
        // before `(INDEX, schema, index)`, matching `CREATE INDEX` order.
        if (static_cast<bool>(catalog_) && s.schema_name != "pg_catalog" &&
            !s.index_name.empty()) {
          if (auto idx_res = catalog_.GetIndex(s.schema_name, s.index_name);
              idx_res.ok()) {
            if (auto tbl_res = catalog_.GetTableById(idx_res.value().table_id);
                tbl_res.ok()) {
              AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                        tbl_res.value()->schema_name,
                        tbl_res.value()->table_name, RowLockMode::EXCLUSIVE,
                        /*check_virtual_unqualified=*/false);
            }
          }
        }
        return;
      }

      case ast::StmtKind::CREATE_SEQUENCE: {
        const auto& s = static_cast<const ast::CreateSequenceStmt&>(stmt);
        AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::SEQUENCE,
                  s.schema_name, s.seq_name, RowLockMode::EXCLUSIVE,
                  /*check_virtual_unqualified=*/false);

        if (s.options.has_owned_by && !s.options.owned_by_none &&
            !s.options.owned_by_table.empty()) {
          const std::string& tbl_schema = s.options.owned_by_schema.empty()
                                              ? s.schema_name
                                              : s.options.owned_by_schema;
          AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                    tbl_schema, s.options.owned_by_table, RowLockMode::SHARE,
                    /*check_virtual_unqualified=*/false);
        }
        return;
      }

      case ast::StmtKind::ALTER_SEQUENCE: {
        const auto& s = static_cast<const ast::AlterSequenceStmt&>(stmt);
        AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::SEQUENCE,
                  s.schema_name, s.seq_name, RowLockMode::EXCLUSIVE,
                  /*check_virtual_unqualified=*/false);

        if (s.options.has_owned_by && !s.options.owned_by_none &&
            !s.options.owned_by_table.empty()) {
          const std::string& tbl_schema = s.options.owned_by_schema.empty()
                                              ? s.schema_name
                                              : s.options.owned_by_schema;
          AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                    tbl_schema, s.options.owned_by_table, RowLockMode::SHARE,
                    /*check_virtual_unqualified=*/false);
        }

        if (static_cast<bool>(catalog_) && s.schema_name != "pg_catalog" &&
            !s.seq_name.empty()) {
          const std::string_view norm_schema =
              s.schema_name.empty() ? std::string_view{Catalog::kDefaultSchema}
                                    : std::string_view{s.schema_name};
          if (auto seq_res = catalog_.GetSequence(norm_schema, s.seq_name);
              seq_res.ok() && seq_res.value().owned_by_table_id != 0) {
            if (auto tbl_res =
                    catalog_.GetTableById(seq_res.value().owned_by_table_id);
                tbl_res.ok()) {
              AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                        tbl_res.value()->schema_name,
                        tbl_res.value()->table_name, RowLockMode::SHARE,
                        /*check_virtual_unqualified=*/false);
            }
          }
        }
        return;
      }

      case ast::StmtKind::DROP_SEQUENCE: {
        const auto& s = static_cast<const ast::DropSequenceStmt&>(stmt);
        AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::SEQUENCE,
                  s.schema_name, s.seq_name, RowLockMode::EXCLUSIVE,
                  /*check_virtual_unqualified=*/false);

        if (static_cast<bool>(catalog_) && s.schema_name != "pg_catalog" &&
            !s.seq_name.empty()) {
          const std::string_view norm_schema =
              s.schema_name.empty() ? std::string_view{Catalog::kDefaultSchema}
                                    : std::string_view{s.schema_name};
          if (auto seq_res = catalog_.GetSequence(norm_schema, s.seq_name);
              seq_res.ok() && seq_res.value().owned_by_table_id != 0) {
            if (auto tbl_res =
                    catalog_.GetTableById(seq_res.value().owned_by_table_id);
                tbl_res.ok()) {
              AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                        tbl_res.value()->schema_name,
                        tbl_res.value()->table_name, RowLockMode::SHARE,
                        /*check_virtual_unqualified=*/false);
            }
          }
        }
        return;
      }

      case ast::StmtKind::INSERT: {
        const auto& s = static_cast<const ast::InsertStmt&>(stmt);
        // DML target tables take `RowExclusiveLock` (compatible with `SELECT`,
        // peer DML, `ANALYZE`, and `CREATE/DROP STATISTICS`, while blocking
        // `CREATE INDEX` and `ACCESS_EXCLUSIVE` DDL). Read-only `SELECT`
        // sources stay at `AccessShareLock`.
        AddTarget(LockResourceKind::RELATION, s.schema_name, s.table_name,
                  RowLockMode::ROW_EXCLUSIVE,
                  /*check_virtual_unqualified=*/true);

        // Walk top-level `WITH` CTEs in sequential lexical order before walking
        // `query` / `values_rows` so CTE-shadowed names do not acquire bogus
        // relation locks while underlying base tables do.
        CteNameSet insert_ctes;
        if (s.with_recursive) {
          for (const ast::CteDef& cte : s.ctes) {
            if (!cte.name.empty())
              insert_ctes.insert(cte.name);
          }
        }
        for (const ast::CteDef& cte : s.ctes) {
          if (cte.query != nullptr) {
            WalkSelect(*cte.query, insert_ctes);
          }
          if (!cte.name.empty()) {
            insert_ctes.insert(cte.name);
          }
        }

        if (s.query != nullptr) {
          WalkSelect(*s.query, insert_ctes);
        }

        for (const auto& row : s.values_rows) {
          for (const auto& cell : row) {
            WalkExpr(cell.get(), insert_ctes);
          }
        }

        if (s.on_conflict.has_value()) {
          for (const ast::UpdateAssignment& assign :
               s.on_conflict->assignments) {
            WalkExpr(assign.value.get(), insert_ctes);
          }
          WalkExpr(s.on_conflict->where_clause.get(), insert_ctes);
        }

        for (const ast::TargetEntry& ret : s.returning) {
          WalkExpr(ret.expr.get(), insert_ctes);
        }
        return;
      }

      case ast::StmtKind::SELECT:
        WalkSelect(static_cast<const ast::SelectStmt&>(stmt), CteNameSet{});
        return;

      case ast::StmtKind::UPDATE: {
        const auto& s = static_cast<const ast::UpdateStmt&>(stmt);
        AddTarget(LockResourceKind::RELATION, s.target.schema_name,
                  s.target.table_name, RowLockMode::ROW_EXCLUSIVE,
                  /*check_virtual_unqualified=*/true);

        // Mirror `Binder::BuildLocalCteScope`'s sequential lexical CTE scope.
        CteNameSet update_ctes;
        if (s.with_recursive) {
          for (const ast::CteDef& cte : s.ctes) {
            if (!cte.name.empty())
              update_ctes.insert(cte.name);
          }
        }
        for (const ast::CteDef& cte : s.ctes) {
          if (cte.query != nullptr) {
            WalkSelect(*cte.query, update_ctes);
          }
          if (!cte.name.empty()) {
            update_ctes.insert(cte.name);
          }
        }

        if (s.from_expr != nullptr) {
          WalkTableExpr(*s.from_expr, update_ctes);
        }
        for (const ast::UpdateAssignment& assign : s.assignments) {
          WalkExpr(assign.value.get(), update_ctes);
        }
        WalkExpr(s.where_clause.get(), update_ctes);
        for (const ast::TargetEntry& ret : s.returning) {
          WalkExpr(ret.expr.get(), update_ctes);
        }
        return;
      }

      case ast::StmtKind::DELETE: {
        const auto& s = static_cast<const ast::DeleteStmt&>(stmt);
        AddTarget(LockResourceKind::RELATION, s.target.schema_name,
                  s.target.table_name, RowLockMode::ROW_EXCLUSIVE,
                  /*check_virtual_unqualified=*/true);

        CteNameSet delete_ctes;
        if (s.with_recursive) {
          for (const ast::CteDef& cte : s.ctes) {
            if (!cte.name.empty())
              delete_ctes.insert(cte.name);
          }
        }
        for (const ast::CteDef& cte : s.ctes) {
          if (cte.query != nullptr) {
            WalkSelect(*cte.query, delete_ctes);
          }
          if (!cte.name.empty()) {
            delete_ctes.insert(cte.name);
          }
        }

        if (s.using_expr != nullptr) {
          WalkTableExpr(*s.using_expr, delete_ctes);
        }
        WalkExpr(s.where_clause.get(), delete_ctes);
        for (const ast::TargetEntry& ret : s.returning) {
          WalkExpr(ret.expr.get(), delete_ctes);
        }
        return;
      }

      case ast::StmtKind::EXPLAIN: {
        const auto& s = static_cast<const ast::ExplainStmt&>(stmt);
        if (s.inner != nullptr) {
          WalkStatement(*s.inner);
        }
        return;
      }

      case ast::StmtKind::ANALYZE: {
        const auto& s = static_cast<const ast::AnalyzeStmt&>(stmt);
        if (s.table.has_value()) {
          AddTarget(LockResourceKind::RELATION, s.table->schema_name,
                    s.table->table_name, RowLockMode::SHARE_UPDATE_EXCLUSIVE,
                    /*check_virtual_unqualified=*/true);
        }

        // Bare `ANALYZE;` intentionally emits zero upfront MDL targets:
        // `Session::ExecuteAnalyze` acquires
        // `SCHEMA(ACCESS_SHARE)` + `TABLE(SHARE_UPDATE_EXCLUSIVE)` dynamically
        // one table at a time and releases each table's MDL and MVCC snapshot
        // before advancing, preventing whole-database lock holds.
        return;
      }

      case ast::StmtKind::COPY: {
        const auto& s = static_cast<const ast::CopyStmt&>(stmt);
        if (s.query != nullptr) {
          WalkStatement(*s.query);
          return;
        }
        if (!s.table_name.empty()) {
          // `COPY FROM` mutates rows/indexes (`RowExclusiveLock`, matching
          // `INSERT` so it blocks concurrent `CREATE INDEX` and DDL);
          // `COPY TO` is a read-only scan (`AccessShareLock`).
          AddTarget(LockResourceKind::RELATION, s.table_schema, s.table_name,
                    s.is_from ? RowLockMode::ROW_EXCLUSIVE
                              : RowLockMode::ACCESS_SHARE,
                    /*check_virtual_unqualified=*/true);
        }
        if (s.where_clause != nullptr) {
          const CteNameSet empty_ctes;
          WalkExpr(s.where_clause.get(), empty_ctes);
        }
        return;
      }

      case ast::StmtKind::BEGIN:
      case ast::StmtKind::COMMIT:
      case ast::StmtKind::ROLLBACK:
      case ast::StmtKind::SAVEPOINT:
      case ast::StmtKind::ROLLBACK_TO_SAVEPOINT:
      case ast::StmtKind::RELEASE_SAVEPOINT:
      case ast::StmtKind::SET_TRANSACTION:
      case ast::StmtKind::SET_SESSION_CHARACTERISTICS:
      case ast::StmtKind::SET_GUC:
      case ast::StmtKind::SHOW_GUC:
      case ast::StmtKind::VACUUM:
      case ast::StmtKind::LISTEN:
      case ast::StmtKind::UNLISTEN:
      case ast::StmtKind::NOTIFY:
        // Transaction control, GUC commands, bare `VACUUM`, and
        // `LISTEN`/`UNLISTEN`/`NOTIFY` touch no individual table schemas via
        // MDL.
        return;
    }
  }

  std::vector<MdlLockTarget> Finish() {
    CanonicalizeMdlTargets(&targets_);
    return std::move(targets_);
  }

 private:
  void AddSchemaTarget(std::string_view schema_name, RowLockMode mode) {
    if (schema_name.empty() || schema_name == "pg_catalog") {
      return;
    }
    targets_.emplace_back(LockResourceKind::OBJECT, std::string(schema_name),
                          "", mode, MdlObjectDomain::SCHEMA);
  }

  std::string ResolveCreationSchema(std::string_view raw_schema) const {
    if (!raw_schema.empty()) {
      return std::string(raw_schema);
    }
    if (static_cast<bool>(catalog_)) {
      if (auto res = catalog_.ResolveCreationSchema(""); res.ok()) {
        return res.value();
      }
    }
    return std::string(Catalog::kDefaultSchema);
  }

  std::string ResolveLookupSchema(std::string_view raw_schema,
                                  std::string_view name) const {
    if (!raw_schema.empty()) {
      return std::string(raw_schema);
    }
    if (static_cast<bool>(catalog_) && !name.empty()) {
      if (auto rel_res = catalog_.ResolveRelation("", name);
          rel_res.ok() && rel_res.value().kind != ResolvedRelationKind::NONE) {
        return rel_res.value().schema_name;
      }
      if (auto create_res = catalog_.ResolveCreationSchema("");
          create_res.ok()) {
        return create_res.value();
      }
    }
    return std::string(Catalog::kDefaultSchema);
  }

  std::string ResolveTypeLookupSchema(std::string_view raw_schema,
                                      std::string_view name) const {
    if (!raw_schema.empty()) {
      return std::string(raw_schema);
    }
    if (static_cast<bool>(catalog_) && !name.empty()) {
      if (auto t_res = catalog_.ResolveCompositeType("", name);
          t_res.ok() && t_res.value() != nullptr) {
        return t_res.value()->schema_name;
      }
      if (auto create_res = catalog_.ResolveCreationSchema("");
          create_res.ok()) {
        return create_res.value();
      }
    }
    return std::string(Catalog::kDefaultSchema);
  }

  void AddNestedTypeTargets(const LogicalType& t, RowLockMode mode) {
    if (t.id == TypeId::ARRAY) {
      AddNestedTypeTargets(t.ArrayElemType(), mode);
      return;
    }
    if (t.id == TypeId::STRUCT) {
      const auto* si = t.GetStructInfo();
      if (si == nullptr)
        return;
      if (si->type_oid != 0 && static_cast<bool>(catalog_)) {
        auto res = catalog_.GetCompositeTypeByOid(si->type_oid);
        if (res.ok() && res.value() != nullptr) {
          AddSchemaTarget(res.value()->schema_name, RowLockMode::SHARE);
          AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::TYPE,
                    res.value()->schema_name, res.value()->type_name, mode,
                    /*check_virtual_unqualified=*/false);
        }
      }
      for (const StructField& f : si->fields) {
        AddNestedTypeTargets(f.type, mode);
      }
    }
  }

  void AddTypeRefTarget(const ast::TypeRef& tref, RowLockMode mode) {
    if (tref.IsResolved() || tref.type_name.empty()) {
      return;
    }
    const std::string sch =
        ResolveTypeLookupSchema(tref.schema_name, tref.type_name);
    AddSchemaTarget(sch, RowLockMode::SHARE);
    AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::TYPE, sch,
              tref.type_name, mode, /*check_virtual_unqualified=*/false);
    if (static_cast<bool>(catalog_)) {
      auto t_res =
          catalog_.ResolveCompositeType(tref.schema_name, tref.type_name);
      if (t_res.ok() && t_res.value() != nullptr) {
        for (const StructField& f : t_res.value()->fields) {
          AddNestedTypeTargets(f.type, RowLockMode::SHARE);
        }
      }
    }
  }

  void AddTarget(LockResourceKind kind, std::string_view raw_schema,
                 std::string_view name, RowLockMode mode,
                 bool check_virtual_unqualified) {
    const MdlObjectDomain domain = (kind == LockResourceKind::RELATION)
                                       ? MdlObjectDomain::TABLE
                                       : MdlObjectDomain::INDEX;
    AddTarget(kind, domain, raw_schema, name, mode, check_virtual_unqualified);
  }

  void AddTarget(LockResourceKind kind, MdlObjectDomain domain,
                 std::string_view raw_schema, std::string_view name,
                 RowLockMode mode, bool check_virtual_unqualified) {
    if (name.empty()) {
      return;
    }

    // Explicit `pg_catalog.*` always resolves to virtual metadata or is
    // rejected for writes/DDL by `Binder`, so it never acquires user MDL.
    if (raw_schema == "pg_catalog") {
      return;
    }

    // Resolve unqualified names through `catalog_`'s explicit `search_path`
    // when a
    // `Catalog` is available, respecting both explicit `pg_catalog` ordering
    // and implicit `pg_catalog` virtual-table bypass.
    std::string norm_schema;
    if (!raw_schema.empty()) {
      norm_schema = std::string(raw_schema);
    } else if (static_cast<bool>(catalog_)) {
      if (domain == MdlObjectDomain::INDEX) {
        if (auto idx_res = catalog_.ResolveIndex("", name); idx_res.ok()) {
          norm_schema = idx_res.value().schema_name;
        } else {
          norm_schema = ResolveCreationSchema("");
        }
      } else {
        auto rel_res = catalog_.ResolveRelation("", name);
        if (rel_res.ok()) {
          const ResolvedRelation& rel = rel_res.value();
          if (check_virtual_unqualified && domain == MdlObjectDomain::TABLE &&
              rel.kind == ResolvedRelationKind::VIRTUAL_PG_CATALOG) {
            return;
          }
          if (rel.kind == ResolvedRelationKind::TABLE ||
              rel.kind == ResolvedRelationKind::VIEW ||
              rel.kind == ResolvedRelationKind::SEQUENCE) {
            norm_schema = rel.schema_name;
          } else {
            norm_schema = ResolveCreationSchema("");
          }
        } else {
          norm_schema = ResolveCreationSchema("");
        }
      }
    } else {
      if (check_virtual_unqualified && domain == MdlObjectDomain::TABLE &&
          LookupVirtualCatalogTable(name) != nullptr) {
        return;
      }
      norm_schema = std::string(Catalog::kDefaultSchema);
    }

    if (norm_schema == "pg_catalog") {
      return;
    }

    targets_.emplace_back(kind, std::move(norm_schema), std::string(name), mode,
                          domain);
  }

  void WalkTableRef(const ast::TableRef& tr, const CteNameSet& active_ctes) {
    // Unqualified references matching an in-scope CTE resolve to that CTE
    // (shadowing both base and virtual tables), while explicit `schema.tbl`
    // bypasses CTE scope just like `Binder::BindTableExpr`.
    if (tr.schema_name.empty() && active_ctes.contains(tr.table_name)) {
      return;
    }
    AddTarget(LockResourceKind::RELATION, tr.schema_name, tr.table_name,
              RowLockMode::SHARE, /*check_virtual_unqualified=*/true);
  }

  void AddGraphIndexReadTarget(const ast::Expr* index_arg) {
    std::string idx_schema;
    std::string idx_name;
    if (!TryExtractStaticQualifiedName(index_arg, /*allow_regclass_cast=*/false,
                                       &idx_schema, &idx_name)) {
      return;
    }
    if (idx_schema == "pg_catalog" || idx_name.empty()) {
      return;
    }

    if (static_cast<bool>(catalog_)) {
      if (auto resolved = catalog_.ResolveIndex(idx_schema, idx_name);
          resolved.ok()) {
        const std::string& resolved_schema = resolved.value().schema_name;
        if (auto tbl_res = catalog_.GetTableById(resolved.value().table_id);
            tbl_res.ok() && tbl_res.value() != nullptr) {
          AddSchemaTarget(tbl_res.value()->schema_name,
                          RowLockMode::ACCESS_SHARE);
          AddTarget(LockResourceKind::RELATION, MdlObjectDomain::TABLE,
                    tbl_res.value()->schema_name, tbl_res.value()->table_name,
                    RowLockMode::ACCESS_SHARE,
                    /*check_virtual_unqualified=*/false);
        } else {
          AddSchemaTarget(resolved_schema, RowLockMode::ACCESS_SHARE);
        }
        AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX,
                  resolved_schema, idx_name, RowLockMode::ACCESS_SHARE,
                  /*check_virtual_unqualified=*/false);
        return;
      }
    }

    AddSchemaTarget(idx_schema.empty() ? ResolveCreationSchema("") : idx_schema,
                    RowLockMode::ACCESS_SHARE);
    AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::INDEX, idx_schema,
              idx_name, RowLockMode::ACCESS_SHARE,
              /*check_virtual_unqualified=*/false);
  }

  void WalkTableExpr(const ast::TableExpr& node,
                     const CteNameSet& active_ctes) {
    switch (node.kind) {
      case ast::TableExprKind::TABLE_REF:
        WalkTableRef(static_cast<const ast::TableRefExpr&>(node).ref,
                     active_ctes);
        return;

      case ast::TableExprKind::SUBQUERY: {
        const auto& sub = static_cast<const ast::SubqueryTableExpr&>(node);
        if (sub.query != nullptr) {
          WalkSelect(*sub.query, active_ctes);
        }
        return;
      }

      case ast::TableExprKind::JOIN: {
        const auto& join = static_cast<const ast::JoinTableExpr&>(node);
        if (join.left != nullptr) {
          WalkTableExpr(*join.left, active_ctes);
        }
        if (join.right != nullptr) {
          WalkTableExpr(*join.right, active_ctes);
        }
        WalkExpr(join.condition.get(), active_ctes);
        return;
      }

      case ast::TableExprKind::TABLE_FUNC: {
        const auto& tf = static_cast<const ast::TableFuncExpr&>(node);
        if (!tf.args.empty() && IsGraphQueryBuiltinName(tf.func_name)) {
          AddGraphIndexReadTarget(tf.args[0].get());
        }
        for (const auto& arg : tf.args) {
          WalkExpr(arg.get(), active_ctes);
        }
        return;
      }

      case ast::TableExprKind::JSON_TABLE: {
        const auto& jt = static_cast<const ast::JsonTableExpr&>(node);
        WalkExpr(jt.context_expr.get(), active_ctes);
        for (const ast::JsonPassingArg& p : jt.passing) {
          WalkExpr(p.expr.get(), active_ctes);
        }
        auto walk_cols = [&](auto& self,
                             const std::vector<ast::JsonTableColumnDef>& cols)
            -> void {
          for (const ast::JsonTableColumnDef& col : cols) {
            WalkExpr(col.on_empty.default_expr.get(), active_ctes);
            WalkExpr(col.on_error.default_expr.get(), active_ctes);
            self(self, col.nested_columns);
          }
        };
        walk_cols(walk_cols, jt.columns);
        return;
      }
    }
  }

  void WalkOrderAndLimit(const ast::SelectStmt& sel,
                         const CteNameSet& active_ctes) {
    for (const ast::OrderByItem& ob : sel.order_by) {
      WalkExpr(ob.expr.get(), active_ctes);
    }
    WalkExpr(sel.limit.get(), active_ctes);
    WalkExpr(sel.offset.get(), active_ctes);
  }

  void WalkSelect(const ast::SelectStmt& sel, const CteNameSet& outer_ctes) {
    // Mirror `Binder::BuildLocalCteScope`'s non-recursive sequential lexical
    // visibility: each CTE query sees outer CTEs plus strictly preceding CTEs
    // in the same `WITH` list, NOT itself, before its name enters `local_ctes`.
    CteNameSet local_ctes = outer_ctes;
    if (sel.with_recursive) {
      for (const ast::CteDef& cte : sel.ctes) {
        if (!cte.name.empty()) {
          local_ctes.insert(cte.name);
        }
      }
    }
    for (const ast::CteDef& cte : sel.ctes) {
      if (cte.query != nullptr) {
        WalkSelect(*cte.query, local_ctes);
      }
      if (!cte.name.empty()) {
        local_ctes.insert(cte.name);
      }
    }

    if (sel.set_op != ast::SetOpKind::NONE) {
      if (sel.set_left != nullptr) {
        WalkSelect(*sel.set_left, local_ctes);
      }
      if (sel.set_right != nullptr) {
        WalkSelect(*sel.set_right, local_ctes);
      }
      WalkOrderAndLimit(sel, local_ctes);
      return;
    }

    if (!sel.values_rows.empty()) {
      for (const auto& row : sel.values_rows) {
        for (const auto& cell : row) {
          WalkExpr(cell.get(), local_ctes);
        }
      }
      WalkOrderAndLimit(sel, local_ctes);
      return;
    }

    if (sel.from_expr != nullptr) {
      WalkTableExpr(*sel.from_expr, local_ctes);
    } else if (sel.from_table.has_value()) {
      WalkTableRef(*sel.from_table, local_ctes);
    }

    WalkExpr(sel.where_clause.get(), local_ctes);
    for (const ast::TargetEntry& target : sel.targets) {
      WalkExpr(target.expr.get(), local_ctes);
    }
    for (const auto& gb : sel.group_by) {
      WalkExpr(gb.get(), local_ctes);
    }
    for (const ast::GroupingSetItem& gs : sel.grouping_sets) {
      WalkGroupingSetItem(gs, local_ctes);
    }
    WalkExpr(sel.having.get(), local_ctes);
    for (const ast::WindowDef& wd : sel.window_clause) {
      WalkWindowDef(wd, local_ctes);
    }
    WalkOrderAndLimit(sel, local_ctes);
  }

  void WalkWindowDef(const ast::WindowDef& wd, const CteNameSet& active_ctes) {
    for (const auto& p : wd.partition_by) {
      WalkExpr(p.get(), active_ctes);
    }
    for (const ast::OrderByItem& ob : wd.order_by) {
      WalkExpr(ob.expr.get(), active_ctes);
    }
    if (wd.frame.has_value()) {
      WalkExpr(wd.frame->start.offset.get(), active_ctes);
      WalkExpr(wd.frame->end.offset.get(), active_ctes);
    }
  }

  void WalkGroupingSetItem(const ast::GroupingSetItem& item,
                           const CteNameSet& active_ctes) {
    for (const auto& e : item.exprs) {
      WalkExpr(e.get(), active_ctes);
    }
    for (const ast::GroupingSetItem& child : item.children) {
      WalkGroupingSetItem(child, active_ctes);
    }
  }

  void WalkExpr(const ast::Expr* expr, const CteNameSet& active_ctes) {
    ast::WalkExprPreOrder(expr, [&](const ast::Expr& node) {
      if (node.kind == ast::ExprKind::TYPE_CAST) {
        const auto& tc = static_cast<const ast::TypeCastExpr&>(node);
        AddTypeRefTarget(tc.type_ref, RowLockMode::SHARE);
      } else if (node.kind == ast::ExprKind::FUNC_CALL) {
        const auto& f = static_cast<const ast::FuncCallExpr&>(node);

        // Extract static sequence names from `nextval('s')`, `currval('s')`,
        // `setval('s', ...)` (including `'s'::regclass`) so queries and DML
        // serialize cleanly against concurrent `ALTER/DROP SEQUENCE` in the
        // canonical `TABLE < INDEX < SEQUENCE` order.
        if (!f.args.empty() &&
            (f.func_name == "nextval" || f.func_name == "currval" ||
             f.func_name == "setval")) {
          std::string seq_schema;
          std::string seq_name;
          if (TryExtractStaticQualifiedName(f.args[0].get(),
                                            /*allow_regclass_cast=*/true,
                                            &seq_schema, &seq_name)) {
            AddTarget(LockResourceKind::OBJECT, MdlObjectDomain::SEQUENCE,
                      seq_schema, seq_name, RowLockMode::SHARE,
                      /*check_virtual_unqualified=*/false);
          }
        } else if (!f.args.empty() && IsGraphQueryBuiltinName(f.func_name)) {
          // Extract static graph index names from scalar graph built-ins
          // (`graph_degree`, `graph_reachable`, `graph_jaccard`, etc.) to
          // acquire `ACCESS_SHARE` on `(SCHEMA, TABLE, INDEX)` before bind.
          AddGraphIndexReadTarget(f.args[0].get());
        }
      } else if (node.kind == ast::ExprKind::SUBQUERY) {
        const auto& s = static_cast<const ast::SubqueryExpr&>(node);
        if (s.subquery != nullptr) {
          WalkSelect(*s.subquery, active_ctes);
        }
      }
    });
  }

  CatalogView catalog_;
  std::vector<MdlLockTarget> targets_;
};

}  // namespace

void CanonicalizeMdlTargets(std::vector<MdlLockTarget>* targets) {
  if (targets == nullptr || targets->empty()) {
    return;
  }

  for (MdlLockTarget& t : *targets) {
    if (t.schema.empty()) {
      t.schema = Catalog::kDefaultSchema;
    }
  }

  // Sort canonically by `(domain, schema, name)` (`TABLE < INDEX < SEQUENCE`)
  // so every session acquires MDL in identical global order (preventing AB-BA
  // lock inversions across multi-table queries, `CREATE/DROP INDEX`,
  // `CREATE/DROP TABLE` owned sequences, `CREATE/ALTER/DROP SEQUENCE`, and
  // DML default sequences). Breaking ties by descending `mode` places
  // `EXCLUSIVE` ahead of `SHARE` at the start of each duplicate run.
  std::sort(targets->begin(), targets->end(),
            [](const MdlLockTarget& a, const MdlLockTarget& b) {
              if (a.domain != b.domain) {
                return static_cast<uint8_t>(a.domain) <
                       static_cast<uint8_t>(b.domain);
              }
              if (a.schema != b.schema) {
                return a.schema < b.schema;
              }
              if (a.name != b.name) {
                return a.name < b.name;
              }
              return static_cast<uint8_t>(a.mode) >
                     static_cast<uint8_t>(b.mode);
            });

  // Deduplicate adjacent `(domain, schema, name)` entries using the exact
  // PostgreSQL lock-lattice join `MergeLockMode` (promoting incomparable
  // `(ROW_EXCLUSIVE/SHARE_UPDATE_EXCLUSIVE, SHARE_LOCK)` to
  // `SHARE_ROW_EXCLUSIVE`).
  size_t write_idx = 0;
  for (size_t i = 0; i < targets->size(); ++i) {
    MdlLockTarget& cur = (*targets)[i];
    if (write_idx > 0) {
      MdlLockTarget& prev = (*targets)[write_idx - 1];
      if (prev.domain == cur.domain && prev.schema == cur.schema &&
          prev.name == cur.name) {
        prev.mode = MergeLockMode(prev.mode, cur.mode);
        continue;
      }
    }
    if (write_idx != i) {
      (*targets)[write_idx] = std::move(cur);
    }
    ++write_idx;
  }
  targets->resize(write_idx);
}

std::vector<MdlLockTarget> ExtractMdlTargets(const ast::Statement& stmt,
                                             const CatalogView& catalog) {
  MdlCollector collector(catalog);
  collector.WalkStatement(stmt);
  return collector.Finish();
}

}  // namespace rocksql
