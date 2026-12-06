// =============================================================================
// server/session_alter_table.cpp — Transactional `ALTER TABLE` Execution Engine
// =============================================================================
//
// Implements `Session::ExecuteAlterTableTxn`, supporting PostgreSQL-compatible
// single- and multi-action `ALTER TABLE` statements inside the unified
// transactional DDL pipeline (`TxnCatalogOverlay` + `TxnWriteBuffer`):
//
//   Metadata-only actions (zero row rewrite, zero `min_compatible_read_ts` bump):
//     - `RENAME TO <new_name>` (freezes explicit PK name `t_pkey` into
//       `pk_constraint_name`, matching PostgreSQL)
//     - `RENAME COLUMN <old> TO <new>` (rewrites `CHECK` AST SQL strings;
//       indexes, PKs, FKs, and sequences track stable `col_id` / positional idx)
//     - `SET DEFAULT <expr>` / `DROP DEFAULT` (rejects `IDENTITY` columns `42601`)
//     - `SET NOT NULL` (scans live rows for `NULL` -> `23502`) / `DROP NOT NULL`
//     - `ADD CONSTRAINT ... CHECK (...)` (scans live rows -> `23514`)
//     - `ADD CONSTRAINT ... UNIQUE (...)` (backfills new `index_id` -> `23505`)
//     - `ADD CONSTRAINT ... FOREIGN KEY (...)` (scans live rows -> `23503`)
//     - `DROP CONSTRAINT [IF EXISTS] <name> [RESTRICT|CASCADE]` (for CHECK/FK/
//       UNIQUE; dropping an explicit PRIMARY KEY migrates rows to hidden `_rowid`)
//
//   Row-layout rewrite actions (sets `row_layout_rewritten = true`, stamping
//   `min_compatible_read_ts = commit_ts` on commit so older snapshots get `40001`):
//     - `ADD COLUMN [IF NOT EXISTS] <col_spec>` (inserts before hidden `_rowid`,
//       evaluates per-row `DEFAULT` / `SERIAL` / `IDENTITY`, checks inline
//       `NOT NULL`, `CHECK`, `UNIQUE`, `REFERENCES`, and `PRIMARY KEY`)
//     - `DROP COLUMN [IF EXISTS] <col> [RESTRICT|CASCADE]` (dependency audit
//       across PK/indexes/CHECK/own FKs/referencing FKs, drops owned sequences,
//       shifts surviving `col_idx`s, rebuilds surviving indexes with fresh IDs)
//     - `ALTER COLUMN <col> [SET DATA] TYPE <new_type> [USING <expr>]` (validates
//       `IDENTITY` type + FK compatibility, rewrites rows, revalidates DEFAULT
//       & CHECKs, rebuilds PK & indexes with fresh IDs, verifies child orphans)
//     - `ADD [CONSTRAINT <name>] PRIMARY KEY (...)` (removes hidden `_rowid`,
//       tombstones old `_rowid` keys, writes new PK keys, rebuilds indexes)
//     - `DROP CONSTRAINT <pk_name>` (restores hidden `_rowid`, preserves former
//       PK columns as `NOT NULL`, rewrites rows, rebuilds indexes)
//
// Snapshot & Concurrency Guarantees:
//   - Caller holds `EXCLUSIVE` MDL on the target table plus any FK closure
//     tables (`AcquireStatementMdl`).
//   - Under `REPEATABLE READ` / `SERIALIZABLE`, any action that scans or
//     rewrites live rows rejects pre-existing tables with committed writes
//     newer than `txn->read_ts()` (`40001`).
//   - Each row/index-mutating action calls `txn->CommitStatement()` upon
//     completion so subsequent chained actions in a multi-action `ALTER TABLE`
//     observe the updated rows and indexes via `txn->ScanPrefix` / `txn->Get`.
// =============================================================================

#include "server/session.hpp"
#include "server/session_internal.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "common/status.hpp"
#include "common/type.hpp"
#include "common/value.hpp"
#include "execution/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "execution/vector.hpp"
#include "parser/ast.hpp"
#include "parser/parser.hpp"
#include "server/database.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql {
namespace {

// =============================================================================
// Schema, Naming, and Snapshot Guard Helpers
// =============================================================================

// Returns the number of user-visible columns (excluding trailing hidden
// `_rowid` on keyless tables).
size_t UserColCount(const TableCatalogEntry& tbl) noexcept {
  return (tbl.has_hidden_rowid && !tbl.columns.empty())
             ? (tbl.columns.size() - 1)
             : tbl.columns.size();
}

// Builds full-table (including `_rowid`) and user-only `LogicalType` schemas
// plus `[0 .. N-1]` projection arrays for `RowCodec::DecodeRow`.
void BuildTableTypes(const TableCatalogEntry& tbl,
                     std::vector<LogicalType>* full_types,
                     std::vector<uint32_t>* full_indices,
                     std::vector<LogicalType>* user_types) {
  full_types->clear();
  full_indices->clear();
  user_types->clear();

  const size_t total = tbl.columns.size();
  const size_t user_cnt = UserColCount(tbl);

  full_types->reserve(total);
  full_indices->reserve(total);
  user_types->reserve(user_cnt);

  for (size_t i = 0; i < total; ++i) {
    full_types->push_back(tbl.columns[i].type);
    full_indices->push_back(static_cast<uint32_t>(i));
    if (i < user_cnt) {
      user_types->push_back(tbl.columns[i].type);
    }
  }
}

// Enforces `REPEATABLE READ` / `SERIALIZABLE` post-snapshot write protection
// (`40001`) before scanning or rewriting live rows of `table_id`.
Status GuardPostSnapshotWrites(const Catalog& catalog, uint32_t table_id,
                               const Transaction& txn,
                               std::string_view op_desc) {
  auto post_res = catalog.HasPostSnapshotCommittedWrites(table_id, txn);
  if (!post_res.ok()) {
    return post_res.status();
  }
  if (post_res.value()) {
    return Status::Errorf(
        SqlState::SERIALIZATION_FAILURE,
        "could not serialize access due to concurrent update on table during "
        "ALTER TABLE {}",
        op_desc);
  }
  return Status::Ok();
}

// Returns true iff `(schema, name)` is already taken by any visible table,
// index, sequence, or explicit PK (`EffectivePkName()`) in `catalog`.
bool RelationNameExists(const Catalog& catalog, std::string_view schema,
                        std::string_view name) {
  return catalog.RelationNameExists(schema, name);
}

// Collects every constraint name currently in use on `tbl` across the unified
// PostgreSQL per-table constraint namespace (PK, UNIQUE, CHECK, FK).
std::unordered_set<std::string> CollectTableConstraintNames(
    const TableCatalogEntry& tbl) {
  std::unordered_set<std::string> used;

  const std::string pk_name = tbl.EffectivePkName();
  if (!pk_name.empty()) {
    used.insert(pk_name);
  }
  for (const IndexCatalogEntry& idx : tbl.indexes) {
    if (idx.is_constraint) {
      used.insert(idx.index_name);
    }
  }
  for (const CheckConstraintDef& chk : tbl.check_constraints) {
    used.insert(chk.name);
  }
  for (const ForeignKeyConstraintDef& fk : tbl.foreign_keys) {
    used.insert(fk.name);
  }

  return used;
}

// Allocates a collision-free constraint (and optionally relation-namespace)
// name starting at `base` and trying `base + "1"`, `base + "2"`, ...
std::string PickAutoName(const std::unordered_set<std::string>& used_names,
                         const std::string& base, bool check_relation_ns,
                         const Catalog& catalog, std::string_view schema) {
  auto taken = [&](const std::string& cand) {
    if (used_names.contains(cand)) {
      return true;
    }
    return check_relation_ns && RelationNameExists(catalog, schema, cand);
  };

  if (!taken(base)) {
    return base;
  }

  for (uint32_t suffix = 1;; ++suffix) {
    std::string cand = base + std::to_string(suffix);
    if (!taken(cand)) {
      return cand;
    }
  }
}

// Formats a PostgreSQL-quoted `nextval('<schema>.<seq>')` SQL default string
// identical to `Catalog::CreateTable` for `SERIAL` columns.
std::string FormatSerialNextvalSql(std::string_view schema,
                                   std::string_view seq_name) {
  auto quote_ident = [](std::string_view ident) {
    std::string out;
    out.reserve(ident.size() + 2);
    out.push_back('"');
    for (char ch : ident) {
      if (ch == '"') {
        out.push_back('"');
      }
      out.push_back(ch);
    }
    out.push_back('"');
    return out;
  };

  const std::string regclass_text =
      quote_ident(schema) + "." + quote_ident(seq_name);
  std::string escaped;
  escaped.reserve(regclass_text.size() + 4);
  for (char ch : regclass_text) {
    if (ch == '\'') {
      escaped.push_back('\'');
    }
    escaped.push_back(ch);
  }
  return "nextval('" + escaped + "'::regclass)";
}

// =============================================================================
// AST Column Reference Inspection & Rename Rewriting (for CHECK Constraints)
// =============================================================================

// Re-syncs legacy `(schema_name, table_name, column_name)` fields after
// mutating `ref->parts`.
void SyncColumnRefFieldsFromParts(ast::ColumnRefExpr* ref) {
  ref->schema_name.clear();
  ref->table_name.clear();
  ref->column_name.clear();
  if (ref->parts.size() == 1) {
    ref->column_name = ref->parts[0];
  } else if (ref->parts.size() == 2) {
    ref->table_name = ref->parts[0];
    ref->column_name = ref->parts[1];
  } else if (ref->parts.size() >= 3) {
    ref->schema_name = ref->parts[0];
    ref->table_name = ref->parts[1];
    ref->column_name = ref->parts[2];
  }
}

// Returns true iff `expr` references column `col_name` (unqualified, qualified
// with `table_name`, or accessed via composite field notation `col.field` /
// `tbl.col.field` / `sch.tbl.col.field`).
bool ExprReferencesColumn(const ast::Expr& expr, std::string_view table_name,
                          std::string_view col_name) {
  switch (expr.kind) {
    case ast::ExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const ast::ColumnRefExpr&>(expr);
      if (ref.parts.size() == 1) {
        return ref.parts[0] == col_name;
      }
      if (ref.parts.size() == 2) {
        // Either `table.col` or composite `col.field`.
        return (ref.parts[0] == table_name && ref.parts[1] == col_name) ||
               (ref.parts[0] == col_name);
      }
      if (ref.parts.size() == 3) {
        // `schema.table.col`, `table.col.field`, or `col.f1.f2`.
        return (ref.parts[1] == table_name && ref.parts[2] == col_name) ||
               (ref.parts[0] == table_name && ref.parts[1] == col_name) ||
               (ref.parts[0] == col_name);
      }
      if (ref.parts.size() == 4) {
        // `schema.table.col.field`, `table.col.f1.f2`, or `col.f1.f2.f3`.
        return (ref.parts[1] == table_name && ref.parts[2] == col_name) ||
               (ref.parts[0] == table_name && ref.parts[1] == col_name) ||
               (ref.parts[0] == col_name);
      }
      if (ref.column_name != col_name) {
        return false;
      }
      return ref.table_name.empty() || ref.table_name == table_name;
    }

    case ast::ExprKind::UNARY_OP: {
      const auto& u = static_cast<const ast::UnaryOpExpr&>(expr);
      return u.arg && ExprReferencesColumn(*u.arg, table_name, col_name);
    }

    case ast::ExprKind::BINARY_OP: {
      const auto& b = static_cast<const ast::BinaryOpExpr&>(expr);
      return (b.left && ExprReferencesColumn(*b.left, table_name, col_name)) ||
             (b.right && ExprReferencesColumn(*b.right, table_name, col_name));
    }

    case ast::ExprKind::BOOL_OP: {
      const auto& b = static_cast<const ast::BoolOpExpr&>(expr);
      for (const auto& a : b.args) {
        if (a && ExprReferencesColumn(*a, table_name, col_name)) {
          return true;
        }
      }
      return false;
    }

    case ast::ExprKind::NULL_TEST: {
      const auto& n = static_cast<const ast::NullTestExpr&>(expr);
      return n.arg && ExprReferencesColumn(*n.arg, table_name, col_name);
    }

    case ast::ExprKind::TYPE_CAST: {
      const auto& c = static_cast<const ast::TypeCastExpr&>(expr);
      return c.arg && ExprReferencesColumn(*c.arg, table_name, col_name);
    }

    case ast::ExprKind::CASE: {
      const auto& c = static_cast<const ast::CaseExpr&>(expr);
      if (c.arg && ExprReferencesColumn(*c.arg, table_name, col_name)) {
        return true;
      }
      for (const ast::CaseWhen& w : c.whens) {
        if ((w.cond && ExprReferencesColumn(*w.cond, table_name, col_name)) ||
            (w.result &&
             ExprReferencesColumn(*w.result, table_name, col_name))) {
          return true;
        }
      }
      return c.else_expr &&
             ExprReferencesColumn(*c.else_expr, table_name, col_name);
    }

    case ast::ExprKind::COALESCE: {
      const auto& c = static_cast<const ast::CoalesceExpr&>(expr);
      for (const auto& a : c.args) {
        if (a && ExprReferencesColumn(*a, table_name, col_name)) {
          return true;
        }
      }
      return false;
    }

    case ast::ExprKind::FUNC_CALL: {
      const auto& f = static_cast<const ast::FuncCallExpr&>(expr);
      for (const auto& a : f.args) {
        if (a && ExprReferencesColumn(*a, table_name, col_name)) {
          return true;
        }
      }
      if (f.agg_filter &&
          ExprReferencesColumn(*f.agg_filter, table_name, col_name)) {
        return true;
      }
      if (f.over != nullptr) {
        for (const auto& p : f.over->partition_by) {
          if (p && ExprReferencesColumn(*p, table_name, col_name)) return true;
        }
        for (const auto& ob : f.over->order_by) {
          if (ob.expr && ExprReferencesColumn(*ob.expr, table_name, col_name)) {
            return true;
          }
        }
        if (f.over->frame.has_value()) {
          if (f.over->frame->start.offset &&
              ExprReferencesColumn(*f.over->frame->start.offset, table_name,
                                   col_name)) {
            return true;
          }
          if (f.over->frame->end.offset &&
              ExprReferencesColumn(*f.over->frame->end.offset, table_name,
                                   col_name)) {
            return true;
          }
        }
      }
      return false;
    }

    case ast::ExprKind::GROUPING_FUNC: {
      const auto& g = static_cast<const ast::GroupingFuncExpr&>(expr);
      for (const auto& a : g.args) {
        if (a && ExprReferencesColumn(*a, table_name, col_name)) {
          return true;
        }
      }
      return false;
    }

    case ast::ExprKind::LITERAL:
    case ast::ExprKind::PARAM:
    case ast::ExprKind::STAR:
    case ast::ExprKind::SUBQUERY:
    case ast::ExprKind::DEFAULT_VALUE:
      return false;
  }
  return false;
}

// Rewrites every reference to `old_col` inside `expr` in place to `new_col`
// (used by `ALTER TABLE RENAME COLUMN` to keep persisted `CHECK` expressions
// valid and parseable).
void RenameColumnInExpr(ast::Expr* expr, std::string_view table_name,
                        std::string_view old_col, std::string_view new_col) {
  if (expr == nullptr) {
    return;
  }

  switch (expr->kind) {
    case ast::ExprKind::COLUMN_REF: {
      auto& ref = static_cast<ast::ColumnRefExpr&>(*expr);
      if (!ref.parts.empty()) {
        bool changed = false;
        if (ref.parts.size() == 1 && ref.parts[0] == old_col) {
          ref.parts[0] = std::string(new_col);
          changed = true;
        } else if (ref.parts.size() == 2) {
          if (ref.parts[0] == table_name && ref.parts[1] == old_col) {
            ref.parts[1] = std::string(new_col);
            changed = true;
          } else if (ref.parts[0] == old_col) {
            ref.parts[0] = std::string(new_col);
            changed = true;
          }
        } else if (ref.parts.size() == 3) {
          if (ref.parts[1] == table_name && ref.parts[2] == old_col) {
            ref.parts[2] = std::string(new_col);
            changed = true;
          } else if (ref.parts[0] == table_name && ref.parts[1] == old_col) {
            ref.parts[1] = std::string(new_col);
            changed = true;
          } else if (ref.parts[0] == old_col) {
            ref.parts[0] = std::string(new_col);
            changed = true;
          }
        } else if (ref.parts.size() == 4) {
          if (ref.parts[1] == table_name && ref.parts[2] == old_col) {
            ref.parts[2] = std::string(new_col);
            changed = true;
          } else if (ref.parts[0] == table_name && ref.parts[1] == old_col) {
            ref.parts[1] = std::string(new_col);
            changed = true;
          } else if (ref.parts[0] == old_col) {
            ref.parts[0] = std::string(new_col);
            changed = true;
          }
        }
        if (changed) {
          SyncColumnRefFieldsFromParts(&ref);
        }
        return;
      }
      if (ref.column_name == old_col &&
          (ref.table_name.empty() || ref.table_name == table_name)) {
        ref.column_name = std::string(new_col);
      }
      return;
    }

    case ast::ExprKind::UNARY_OP:
      RenameColumnInExpr(static_cast<ast::UnaryOpExpr&>(*expr).arg.get(),
                         table_name, old_col, new_col);
      return;

    case ast::ExprKind::BINARY_OP: {
      auto& b = static_cast<ast::BinaryOpExpr&>(*expr);
      RenameColumnInExpr(b.left.get(), table_name, old_col, new_col);
      RenameColumnInExpr(b.right.get(), table_name, old_col, new_col);
      return;
    }

    case ast::ExprKind::BOOL_OP: {
      auto& b = static_cast<ast::BoolOpExpr&>(*expr);
      for (auto& a : b.args) {
        RenameColumnInExpr(a.get(), table_name, old_col, new_col);
      }
      return;
    }

    case ast::ExprKind::NULL_TEST:
      RenameColumnInExpr(static_cast<ast::NullTestExpr&>(*expr).arg.get(),
                         table_name, old_col, new_col);
      return;

    case ast::ExprKind::TYPE_CAST:
      RenameColumnInExpr(static_cast<ast::TypeCastExpr&>(*expr).arg.get(),
                         table_name, old_col, new_col);
      return;

    case ast::ExprKind::CASE: {
      auto& c = static_cast<ast::CaseExpr&>(*expr);
      RenameColumnInExpr(c.arg.get(), table_name, old_col, new_col);
      for (ast::CaseWhen& w : c.whens) {
        RenameColumnInExpr(w.cond.get(), table_name, old_col, new_col);
        RenameColumnInExpr(w.result.get(), table_name, old_col, new_col);
      }
      RenameColumnInExpr(c.else_expr.get(), table_name, old_col, new_col);
      return;
    }

    case ast::ExprKind::COALESCE: {
      auto& c = static_cast<ast::CoalesceExpr&>(*expr);
      for (auto& a : c.args) {
        RenameColumnInExpr(a.get(), table_name, old_col, new_col);
      }
      return;
    }

    case ast::ExprKind::FUNC_CALL: {
      auto& f = static_cast<ast::FuncCallExpr&>(*expr);
      for (auto& a : f.args) {
        RenameColumnInExpr(a.get(), table_name, old_col, new_col);
      }
      RenameColumnInExpr(f.agg_filter.get(), table_name, old_col, new_col);
      if (f.over != nullptr) {
        for (auto& p : f.over->partition_by) {
          RenameColumnInExpr(p.get(), table_name, old_col, new_col);
        }
        for (auto& ob : f.over->order_by) {
          RenameColumnInExpr(ob.expr.get(), table_name, old_col, new_col);
        }
        if (f.over->frame.has_value()) {
          RenameColumnInExpr(f.over->frame->start.offset.get(), table_name,
                             old_col, new_col);
          RenameColumnInExpr(f.over->frame->end.offset.get(), table_name,
                             old_col, new_col);
        }
      }
      return;
    }

    case ast::ExprKind::GROUPING_FUNC: {
      auto& g = static_cast<ast::GroupingFuncExpr&>(*expr);
      for (auto& a : g.args) {
        RenameColumnInExpr(a.get(), table_name, old_col, new_col);
      }
      return;
    }

    case ast::ExprKind::LITERAL:
    case ast::ExprKind::PARAM:
    case ast::ExprKind::STAR:
    case ast::ExprKind::SUBQUERY:
    case ast::ExprKind::DEFAULT_VALUE:
      return;
  }
}

// Rewrites table-qualified column references (`old_tbl.col` or
// `schema.old_tbl.col`) inside `expr` to `new_tbl.col` when a table is renamed
// via `ALTER TABLE old_tbl RENAME TO new_tbl`.
void RenameTableInExpr(ast::Expr* expr, std::string_view schema_name,
                       std::string_view old_tbl, std::string_view new_tbl) {
  if (expr == nullptr) {
    return;
  }

  switch (expr->kind) {
    case ast::ExprKind::COLUMN_REF: {
      auto& ref = static_cast<ast::ColumnRefExpr&>(*expr);
      if (!ref.parts.empty()) {
        bool changed = false;
        if (ref.parts.size() == 2 && ref.parts[0] == old_tbl) {
          ref.parts[0] = std::string(new_tbl);
          changed = true;
        } else if (ref.parts.size() == 3) {
          if (ref.parts[0] == schema_name && ref.parts[1] == old_tbl) {
            ref.parts[1] = std::string(new_tbl);
            changed = true;
          } else if (ref.parts[0] == old_tbl) {
            ref.parts[0] = std::string(new_tbl);
            changed = true;
          }
        } else if (ref.parts.size() == 4) {
          if (ref.parts[0] == schema_name && ref.parts[1] == old_tbl) {
            ref.parts[1] = std::string(new_tbl);
            changed = true;
          } else if (ref.parts[0] == old_tbl) {
            ref.parts[0] = std::string(new_tbl);
            changed = true;
          }
        }
        if (changed) {
          SyncColumnRefFieldsFromParts(&ref);
        }
        return;
      }
      if (ref.table_name == old_tbl &&
          (ref.schema_name.empty() || ref.schema_name == schema_name)) {
        ref.table_name = std::string(new_tbl);
      }
      return;
    }

    case ast::ExprKind::UNARY_OP:
      RenameTableInExpr(static_cast<ast::UnaryOpExpr&>(*expr).arg.get(),
                        schema_name, old_tbl, new_tbl);
      return;

    case ast::ExprKind::BINARY_OP: {
      auto& b = static_cast<ast::BinaryOpExpr&>(*expr);
      RenameTableInExpr(b.left.get(), schema_name, old_tbl, new_tbl);
      RenameTableInExpr(b.right.get(), schema_name, old_tbl, new_tbl);
      return;
    }

    case ast::ExprKind::BOOL_OP: {
      auto& b = static_cast<ast::BoolOpExpr&>(*expr);
      for (auto& a : b.args) {
        RenameTableInExpr(a.get(), schema_name, old_tbl, new_tbl);
      }
      return;
    }

    case ast::ExprKind::NULL_TEST:
      RenameTableInExpr(static_cast<ast::NullTestExpr&>(*expr).arg.get(),
                        schema_name, old_tbl, new_tbl);
      return;

    case ast::ExprKind::TYPE_CAST:
      RenameTableInExpr(static_cast<ast::TypeCastExpr&>(*expr).arg.get(),
                        schema_name, old_tbl, new_tbl);
      return;

    case ast::ExprKind::CASE: {
      auto& c = static_cast<ast::CaseExpr&>(*expr);
      RenameTableInExpr(c.arg.get(), schema_name, old_tbl, new_tbl);
      for (ast::CaseWhen& w : c.whens) {
        RenameTableInExpr(w.cond.get(), schema_name, old_tbl, new_tbl);
        RenameTableInExpr(w.result.get(), schema_name, old_tbl, new_tbl);
      }
      RenameTableInExpr(c.else_expr.get(), schema_name, old_tbl, new_tbl);
      return;
    }

    case ast::ExprKind::COALESCE: {
      auto& c = static_cast<ast::CoalesceExpr&>(*expr);
      for (auto& a : c.args) {
        RenameTableInExpr(a.get(), schema_name, old_tbl, new_tbl);
      }
      return;
    }

    case ast::ExprKind::FUNC_CALL: {
      auto& f = static_cast<ast::FuncCallExpr&>(*expr);
      for (auto& a : f.args) {
        RenameTableInExpr(a.get(), schema_name, old_tbl, new_tbl);
      }
      RenameTableInExpr(f.agg_filter.get(), schema_name, old_tbl, new_tbl);
      if (f.over != nullptr) {
        for (auto& p : f.over->partition_by) {
          RenameTableInExpr(p.get(), schema_name, old_tbl, new_tbl);
        }
        for (auto& ob : f.over->order_by) {
          RenameTableInExpr(ob.expr.get(), schema_name, old_tbl, new_tbl);
        }
        if (f.over->frame.has_value()) {
          RenameTableInExpr(f.over->frame->start.offset.get(), schema_name,
                            old_tbl, new_tbl);
          RenameTableInExpr(f.over->frame->end.offset.get(), schema_name,
                            old_tbl, new_tbl);
        }
      }
      return;
    }

    case ast::ExprKind::GROUPING_FUNC: {
      auto& g = static_cast<ast::GroupingFuncExpr&>(*expr);
      for (auto& a : g.args) {
        RenameTableInExpr(a.get(), schema_name, old_tbl, new_tbl);
      }
      return;
    }

    case ast::ExprKind::LITERAL:
    case ast::ExprKind::PARAM:
    case ast::ExprKind::STAR:
    case ast::ExprKind::SUBQUERY:
    case ast::ExprKind::DEFAULT_VALUE:
      return;
  }
}

// =============================================================================
// 1-Row Expression Evaluation, CHECK Validation & Lossless FK Probing
// =============================================================================

// Evaluates a bound expression against a single row (or empty schema for
// column-free `DEFAULT` expressions).
Result<Value> EvalSingleRowExpr(const BoundExpr& expr,
                                std::span<const LogicalType> schema_types,
                                std::span<const Value> row_vals,
                                const ExecContext* exec_ctx) {
  DataChunk chunk;
  chunk.Initialize(schema_types, /*capacity=*/1);
  for (size_t c = 0; c < schema_types.size(); ++c) {
    chunk.data(c).SetValue(0, row_vals[c]);
  }
  chunk.SetCardinality(1);

  Vector out(expr.return_type, /*capacity=*/1);
  if (Status st = ExpressionExecutor::Evaluate(expr, chunk, &out, exec_ctx);
      !st.ok()) {
    return st;
  }
  Value val = out.GetValue(0);
  if (val.IsNull() && val.Type().id == TypeId::SQL_NULL) {
    val = Value::Null(expr.return_type);
  }
  return val;
}

// Parses and binds all persisted `CHECK` constraints on `tbl` against its
// current user columns.
Result<std::vector<std::unique_ptr<BoundExpr>>> BindAllTableChecks(
    const TableCatalogEntry& tbl, const Catalog& catalog) {
  std::vector<std::unique_ptr<BoundExpr>> bound;
  bound.reserve(tbl.check_constraints.size());

  for (const CheckConstraintDef& chk : tbl.check_constraints) {
    auto ast_res = Parser::ParseExpr(chk.expr_sql);
    if (!ast_res.ok()) {
      return ast_res.status();
    }
    auto expr_res = Binder::BindTableCheckExpr(tbl, *ast_res.value(), catalog);
    if (!expr_res.ok()) {
      return expr_res.status();
    }
    bound.push_back(std::move(expr_res).value());
  }

  return bound;
}

// Enforces all bound `CHECK` constraints on a single user row (`NULL` passes
// per SQL three-valued logic; `false` raises `23514 CHECK_VIOLATION`).
Status ValidateRowChecks(const TableCatalogEntry& tbl,
                         const std::vector<std::unique_ptr<BoundExpr>>& checks,
                         std::span<const LogicalType> user_types,
                         std::span<const Value> row_vals,
                         const ExecContext* exec_ctx) {
  for (size_t i = 0; i < checks.size(); ++i) {
    auto eval_res = EvalSingleRowExpr(*checks[i], user_types, row_vals, exec_ctx);
    if (!eval_res.ok()) {
      return eval_res.status();
    }
    if (!eval_res.value().IsNull() && !eval_res.value().GetBool()) {
      return Status::Errorf(
          SqlState::CHECK_VIOLATION,
          "check constraint \"{}\" of relation \"{}\" is violated by some row",
          tbl.check_constraints[i].name, tbl.table_name);
    }
  }
  return Status::Ok();
}

// Lossless round-trip conversion for cross-type FK probes (e.g. `INT8 -> INT4`
// or `NUMERIC(10,2) -> INT4`): casts `src_val` to `target_type`, then verifies
// equality in `CommonSuperType(src_val.Type(), target_type)`. Returns
// `std::nullopt` if the cast fails (overflow/parse) or changes value
// (e.g., `1.5::INT4 == 1 != 1.5`).
Result<std::optional<Value>> TryConvertForFkProbe(const Value& src_val,
                                                  LogicalType target_type,
                                                  const ExecContext* exec_ctx) {
  if (src_val.IsNull()) {
    return Value::Null(target_type);
  }
  if (src_val.Type() == target_type) {
    return src_val;
  }

  const LogicalType sup = CommonSuperType(src_val.Type(), target_type);
  if (sup.id == TypeId::INVALID) {
    return std::optional<Value>(std::nullopt);
  }

  // Step 1: Cast `src_val -> target_type`.
  BoundCastExpr to_target(std::make_unique<BoundConstantExpr>(src_val),
                          target_type);
  auto cast_res = EvalSingleRowExpr(to_target, {}, {}, exec_ctx);
  if (!cast_res.ok()) {
    // Out-of-range (e.g., INT8 > INT4_MAX) or invalid cast means no parent key
    // of `target_type` can equal `src_val`.
    return std::optional<Value>(std::nullopt);
  }
  const Value converted = std::move(cast_res).value();

  // Step 2: Verify `src_val = converted` in `sup` so truncations like
  // `1.5 -> 1` or precision loss are never treated as equal.
  std::unique_ptr<BoundExpr> lhs =
      std::make_unique<BoundConstantExpr>(src_val);
  if (src_val.Type() != sup) {
    lhs = std::make_unique<BoundCastExpr>(std::move(lhs), sup);
  }
  std::unique_ptr<BoundExpr> rhs =
      std::make_unique<BoundConstantExpr>(converted);
  if (converted.Type() != sup) {
    rhs = std::make_unique<BoundCastExpr>(std::move(rhs), sup);
  }

  BoundBinaryExpr eq_expr(BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
                          std::move(lhs), std::move(rhs));
  auto eq_res = EvalSingleRowExpr(eq_expr, {}, {}, exec_ctx);
  if (!eq_res.ok()) {
    return std::optional<Value>(std::nullopt);
  }
  if (eq_res.value().IsNull() || !eq_res.value().GetBool()) {
    return std::optional<Value>(std::nullopt);
  }

  return std::optional<Value>(converted);
}

// Verifies that one child row satisfies `fk` against live rows of `parent`
// inside `txn` (PostgreSQL `MATCH SIMPLE`: any NULL child FK column passes).
Status VerifyChildRowMatchesParentFk(const TableCatalogEntry& child,
                                     const ForeignKeyConstraintDef& fk,
                                     const TableCatalogEntry& parent,
                                     std::span<const Value> child_row,
                                     const Transaction& txn,
                                     const ExecContext* exec_ctx) {
  const size_t n = fk.col_ids.size();
  std::vector<Value> target_vals;
  target_vals.reserve(n);
  std::unordered_map<uint32_t, Value> val_by_parent_col_id;
  val_by_parent_col_id.reserve(n);

  for (size_t i = 0; i < n; ++i) {
    const auto child_idx = child.FindColumnIndexById(fk.col_ids[i]);
    const auto parent_idx = parent.FindColumnIndexById(fk.ref_col_ids[i]);
    if (!child_idx.has_value() || !parent_idx.has_value()) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "FK column ID missing during validation");
    }

    const Value& cval = child_row[*child_idx];
    if (cval.IsNull()) {
      // `MATCH SIMPLE`: any NULL referencing column satisfies the FK.
      return Status::Ok();
    }

    const LogicalType ptype = parent.columns[*parent_idx].type;
    auto conv_res = TryConvertForFkProbe(cval, ptype, exec_ctx);
    if (!conv_res.ok()) {
      return conv_res.status();
    }
    if (!conv_res.value().has_value()) {
      return Status::Errorf(
          SqlState::FOREIGN_KEY_VIOLATION,
          "insert or update on table \"{}\" violates foreign key constraint "
          "\"{}\"",
          child.table_name, fk.name);
    }

    val_by_parent_col_id.emplace(fk.ref_col_ids[i], *conv_res.value());
    target_vals.push_back(*conv_res.value());
  }

  // Fast path 1: parent explicit PRIMARY KEY matches `ref_col_ids` set.
  if (!parent.has_hidden_rowid && parent.pk_col_indices.size() == n) {
    bool pk_matches = true;
    std::vector<Value> pk_probe;
    pk_probe.reserve(n);
    for (uint32_t pk_idx : parent.pk_col_indices) {
      auto it = val_by_parent_col_id.find(parent.columns[pk_idx].col_id);
      if (it == val_by_parent_col_id.end()) {
        pk_matches = false;
        break;
      }
      pk_probe.push_back(it->second);
    }
    if (pk_matches) {
      const std::string pk_key =
          KeyCodec::EncodeTableLogicalKey(parent.table_id, pk_probe);
      auto get_res = txn.Get(pk_key);
      if (!get_res.ok()) {
        return get_res.status();
      }
      if (get_res.value().has_value()) {
        return Status::Ok();
      }
      return Status::Errorf(
          SqlState::FOREIGN_KEY_VIOLATION,
          "insert or update on table \"{}\" violates foreign key constraint "
          "\"{}\"",
          child.table_name, fk.name);
    }
  }

  // Fast path 2: parent UNIQUE index matches `ref_col_ids` set (all probe
  // values are non-NULL here, so exact unique index key lookup suffices).
  // Skip any index created after `txn.read_ts()` so older snapshots fall back
  // to the base table scan instead of missing un-backfilled index keys.
  for (const IndexCatalogEntry& idx : parent.indexes) {
    if (!idx.is_unique || idx.key_columns.size() != n) {
      continue;
    }
    if (idx.created_commit_ts > 0 && idx.created_commit_ts > txn.read_ts()) {
      continue;
    }
    bool idx_matches = true;
    std::vector<Value> idx_vals;
    std::vector<bool> is_desc;
    idx_vals.reserve(n);
    is_desc.reserve(n);
    for (const IndexColumnDef& kc : idx.key_columns) {
      auto it = val_by_parent_col_id.find(parent.columns[kc.col_idx].col_id);
      if (it == val_by_parent_col_id.end()) {
        idx_matches = false;
        break;
      }
      idx_vals.push_back(it->second);
      is_desc.push_back(kc.is_desc);
    }
    if (!idx_matches) {
      continue;
    }

    bool has_null = false;
    const std::string idx_key = KeyCodec::EncodeUniqueIndexKey(
        parent.table_id, idx.index_id, idx_vals, is_desc, /*pk_vals=*/{},
        &has_null);
    auto get_res = txn.Get(idx_key);
    if (!get_res.ok()) {
      return get_res.status();
    }
    if (get_res.value().has_value()) {
      return Status::Ok();
    }
    return Status::Errorf(
        SqlState::FOREIGN_KEY_VIOLATION,
        "insert or update on table \"{}\" violates foreign key constraint "
        "\"{}\"",
        child.table_name, fk.name);
  }

  // Defensive fallback scan if no exact PK/UNIQUE lookup matched.
  std::vector<LogicalType> p_full_types;
  std::vector<uint32_t> p_full_indices;
  std::vector<LogicalType> p_user_types;
  BuildTableTypes(parent, &p_full_types, &p_full_indices, &p_user_types);

  auto p_iter = txn.ScanPrefix(KeyCodec::EncodeTablePrefix(parent.table_id));
  if (!p_iter) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ALTER TABLE FK check failed to open parent iterator");
  }
  for (; p_iter->Valid(); p_iter->Next()) {
    auto dec = RowCodec::DecodeRow(p_iter->Value(), p_full_types, p_full_indices);
    if (!dec.ok()) {
      return dec.status();
    }
    bool all_eq = true;
    for (size_t i = 0; i < n; ++i) {
      const auto pidx = parent.FindColumnIndexById(fk.ref_col_ids[i]);
      const Value& pval = dec.value()[*pidx];
      if (pval.IsNull()) {
        all_eq = false;
        break;
      }
      std::string enc_a;
      std::string enc_b;
      KeyCodec::EncodeValueAsc(pval, &enc_a);
      KeyCodec::EncodeValueAsc(target_vals[i], &enc_b);
      if (enc_a != enc_b) {
        all_eq = false;
        break;
      }
    }
    if (all_eq) {
      return Status::Ok();
    }
  }
  if (!p_iter->status().ok()) {
    return p_iter->status();
  }

  return Status::Errorf(
      SqlState::FOREIGN_KEY_VIOLATION,
      "insert or update on table \"{}\" violates foreign key constraint \"{}\"",
      child.table_name, fk.name);
}

// =============================================================================
// Full-Table Transactional Row Rewrite & Index Rebuild Engine
// =============================================================================

struct LiveRowSnapshot {
  std::string old_pk_key;
  std::vector<Value> values;
};

// Reads all live rows visible in `txn` for `tbl` (decoded into full column
// order including trailing `_rowid` when keyless).
Result<std::vector<LiveRowSnapshot>> ReadAllLiveRows(
    const TableCatalogEntry& tbl, const Transaction& txn) {
  std::vector<LogicalType> full_types;
  std::vector<uint32_t> full_indices;
  std::vector<LogicalType> user_types;
  BuildTableTypes(tbl, &full_types, &full_indices, &user_types);

  auto iter = txn.ScanPrefix(KeyCodec::EncodeTablePrefix(tbl.table_id));
  if (!iter) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ALTER TABLE failed to open table scan iterator");
  }

  std::vector<LiveRowSnapshot> rows;
  for (; iter->Valid(); iter->Next()) {
    auto dec = RowCodec::DecodeRow(iter->Value(), full_types, full_indices);
    if (!dec.ok()) {
      return dec.status();
    }
    rows.push_back(LiveRowSnapshot{std::string(iter->LogicalKey()),
                                   std::move(dec).value()});
  }
  if (!iter->status().ok()) {
    return iter->status();
  }

  return rows;
}

// Rewrites `old_tbl` into `new_tbl` using the transformed `new_rows`:
//   1. Bumps `new_tbl.schema_version` (`+1`).
//   2. Marks all previous `old_tbl.indexes` IDs in `replaced_or_dropped_index_ids`
//      and assigns fresh monotonic `index_id`s to every surviving/new index in
//      `new_tbl.indexes` (resetting `created_commit_ts = 0` for RYOW).
//   3. Buffers tombstones for every `old_pk_key` from `old_rows`.
//   4. Validates PK & UNIQUE index uniqueness across `new_rows` (`23505`),
//      encodes new live rows & index entries into `txn`'s write buffer.
//   5. Stages `new_tbl` via `Catalog::StageTableMutationInTxn` with
//      `row_layout_rewritten = true` and `clear_stats = true`, then calls
//      `txn->CommitStatement()` so chained actions observe the new layout.
Status CommitRewrittenTableAndIndexes(
    const TableCatalogEntry& old_tbl, TableCatalogEntry new_tbl,
    const std::vector<LiveRowSnapshot>& old_rows,
    const std::vector<std::vector<Value>>& new_rows, Catalog* catalog,
    Transaction* txn, size_t savepoint_depth) {
  TableOverlayMutationFlags flags;
  flags.row_layout_rewritten = true;
  flags.clear_stats = true;

  new_tbl.schema_version =
      static_cast<uint16_t>(old_tbl.schema_version + 1u);

  // Every pre-existing or earlier-staged index on `old_tbl` is detached and
  // replaced by a fresh `index_id` so old index ranges are safely reclaimed by
  // deferred `gc_drop` without ever colliding with newly written index keys.
  for (const IndexCatalogEntry& old_idx : old_tbl.indexes) {
    flags.replaced_or_dropped_index_ids.push_back(old_idx.index_id);
  }

  for (IndexCatalogEntry& idx : new_tbl.indexes) {
    auto new_iid_res =
        catalog->AllocateIndexIdInTxn(txn->txn_id(), savepoint_depth);
    if (!new_iid_res.ok()) {
      return new_iid_res.status();
    }
    idx.index_id = new_iid_res.value();
    idx.table_id = new_tbl.table_id;
    idx.schema_name = new_tbl.schema_name;
    idx.created_commit_ts = 0;
    flags.newly_created_index_ids.push_back(idx.index_id);
  }

  // Record any newly added CHECK constraints, FKs, or non-NULL columns
  // introduced alongside this row-rewriting ALTER TABLE (e.g. `ADD COLUMN ...
  // CHECK (...) REFERENCES ... NOT NULL`) so their commit timestamps are
  // stamped atomically on commit alongside `min_compatible_read_ts`.
  {
    std::unordered_set<std::string> old_checks;
    old_checks.reserve(old_tbl.check_constraints.size());
    for (const CheckConstraintDef& chk : old_tbl.check_constraints) {
      old_checks.insert(chk.name);
    }
    for (CheckConstraintDef& chk : new_tbl.check_constraints) {
      if (!old_checks.contains(chk.name)) {
        chk.created_commit_ts = 0;
        flags.newly_added_check_names.push_back(chk.name);
      }
    }

    std::unordered_set<uint32_t> old_fks;
    old_fks.reserve(old_tbl.foreign_keys.size());
    for (const ForeignKeyConstraintDef& fk : old_tbl.foreign_keys) {
      old_fks.insert(fk.fk_id);
    }
    for (ForeignKeyConstraintDef& fk : new_tbl.foreign_keys) {
      if (!old_fks.contains(fk.fk_id)) {
        fk.created_commit_ts = 0;
        flags.newly_added_fk_ids.push_back(fk.fk_id);
      }
    }

    for (ColumnDef& col : new_tbl.columns) {
      if (col.nullable) {
        continue;
      }
      auto old_idx = old_tbl.FindColumnIndexById(col.col_id);
      if (!old_idx.has_value() || old_tbl.columns[*old_idx].nullable) {
        col.not_null_commit_ts = 0;
        flags.newly_set_not_null_col_ids.push_back(col.col_id);
      }
    }
  }

  // Tombstone all old base-table logical keys first so PK layout changes
  // (e.g., `_rowid` <-> explicit PK, or altered PK values) leave zero ghosts.
  for (const LiveRowSnapshot& old_row : old_rows) {
    if (Status st = txn->BufferDelete(old_row.old_pk_key); !st.ok()) {
      return st;
    }
  }

  // Track PK and non-NULL UNIQUE index keys across `new_rows` to enforce
  // uniqueness (`23505`) before staging the new catalog snapshot.
  std::unordered_set<std::string> seen_pks;
  seen_pks.reserve(new_rows.size());
  std::vector<std::unordered_set<std::string>> seen_unique_idx(
      new_tbl.indexes.size());

  std::vector<Value> pk_vals;
  for (const std::vector<Value>& row : new_rows) {
    const std::string pk_key =
        detail::EncodePkFromRowValues(new_tbl, row, &pk_vals);
    if (!seen_pks.insert(pk_key).second) {
      const std::string pk_name = new_tbl.EffectivePkName();
      return Status::Errorf(
          SqlState::UNIQUE_VIOLATION,
          "could not create unique index \"{}\": duplicate key value",
          pk_name.empty() ? (new_tbl.table_name + "_pkey") : pk_name);
    }

    std::string encoded_row =
        RowCodec::EncodeLiveRow(new_tbl.schema_version, row);
    if (Status st = txn->BufferPut(pk_key, std::move(encoded_row),
                                   WriteIntent::INSERT);
        !st.ok()) {
      return st;
    }

    for (size_t i = 0; i < new_tbl.indexes.size(); ++i) {
      const IndexCatalogEntry& idx = new_tbl.indexes[i];
      detail::EncodedIndexRecord rec = detail::EncodeIndexRecordFromRow(
          new_tbl.table_id, idx, row, pk_vals);
      if (rec.is_unique_non_null &&
          !seen_unique_idx[i].insert(rec.key).second) {
        return Status::Errorf(
            SqlState::UNIQUE_VIOLATION,
            "could not create unique index \"{}\": duplicate key value",
            idx.index_name);
      }
      if (Status st = txn->BufferPut(rec.key, std::move(rec.val),
                                     WriteIntent::INSERT);
          !st.ok()) {
        return st;
      }
    }
  }

  if (Status st = catalog->StageTableMutationInTxn(
          txn->txn_id(), savepoint_depth,
          std::make_shared<const TableCatalogEntry>(std::move(new_tbl)), flags);
      !st.ok()) {
    return st;
  }

  return txn->CommitStatement();
}

// =============================================================================
// Per-Action Handlers
// =============================================================================

// 1. `ALTER TABLE t RENAME TO new_name`
Status HandleRenameTable(const TableCatalogEntry& cur,
                         const ast::AlterTableAction& act, Catalog* catalog,
                         Transaction* txn, size_t sp_depth,
                         std::string* current_table_name) {
  if (act.new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "new table name cannot be empty");
  }
  if (act.new_name == cur.table_name) {
    return Status::Ok();
  }
  if (auto dep_views = catalog->ListDependentViewsOfTable(cur.table_id);
      !dep_views.empty()) {
    return Status::Errorf(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot rename table \"{}\" because view \"{}\" depends on it",
        cur.table_name, dep_views.front()->view_name);
  }
  if (RelationNameExists(*catalog, cur.schema_name, act.new_name)) {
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

  if (Status st = catalog->StageTableMutationInTxn(
          txn->txn_id(), sp_depth,
          std::make_shared<const TableCatalogEntry>(std::move(updated)), {});
      !st.ok()) {
    return st;
  }

  *current_table_name = act.new_name;
  return Status::Ok();
}

// 2. `ALTER TABLE t RENAME COLUMN old_col TO new_col`
Status HandleRenameColumn(const TableCatalogEntry& cur,
                          const ast::AlterTableAction& act, Catalog* catalog,
                          Transaction* txn, size_t sp_depth) {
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
  if (auto dep_views = catalog->ListDependentViewsOfTableColumn(
          cur.table_id, cur.columns[*old_idx].col_id);
      !dep_views.empty()) {
    return Status::Errorf(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot rename column \"{}\" of table \"{}\" because view \"{}\" "
        "depends on it",
        act.col_name, cur.table_name, dep_views.front()->view_name);
  }
  if (cur.FindColumnIndex(act.new_name).has_value()) {
    return Status::Errorf(SqlState::DUPLICATE_COLUMN,
                          "column \"{}\" of relation \"{}\" already exists",
                          act.new_name, cur.table_name);
  }

  TableCatalogEntry updated = cur;
  updated.columns[*old_idx].name = act.new_name;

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

  return catalog->StageTableMutationInTxn(
      txn->txn_id(), sp_depth,
      std::make_shared<const TableCatalogEntry>(std::move(updated)), {});
}

// 3. `ALTER TABLE t ALTER COLUMN col SET DEFAULT <expr> | DROP DEFAULT`
Status HandleSetOrDropDefault(const TableCatalogEntry& cur,
                              const ast::AlterTableAction& act,
                              Catalog* catalog, Transaction* txn,
                              size_t sp_depth) {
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

  if (act.kind == ast::AlterTableActionKind::SET_DEFAULT) {
    if (act.default_expr == nullptr) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "SET DEFAULT requires an expression");
    }
    auto bound_res =
        Binder::BindColumnDefaultExpr(*act.default_expr, col.type, *catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    col.default_expr_sql = act.default_expr_sql;
    col.default_seq_refs =
        Binder::ExtractDefaultSequenceRefs(*act.default_expr, *catalog);
  } else {
    col.default_expr_sql.reset();
    col.default_seq_refs.clear();
  }

  return catalog->StageTableMutationInTxn(
      txn->txn_id(), sp_depth,
      std::make_shared<const TableCatalogEntry>(std::move(updated)), {});
}

// 4. `ALTER TABLE t ALTER COLUMN col SET NOT NULL | DROP NOT NULL`
Status HandleSetOrDropNotNull(const TableCatalogEntry& cur,
                              const ast::AlterTableAction& act,
                              Catalog* catalog, Transaction* txn,
                              size_t sp_depth) {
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
    if (Status st =
            GuardPostSnapshotWrites(*catalog, cur.table_id, *txn, "SET NOT NULL");
        !st.ok()) {
      return st;
    }

    auto rows_res = ReadAllLiveRows(cur, *txn);
    if (!rows_res.ok()) {
      return rows_res.status();
    }
    for (const LiveRowSnapshot& row : rows_res.value()) {
      if (row.values[*col_idx].IsNull()) {
        return Status::Errorf(
            SqlState::NOT_NULL_VIOLATION,
            "column \"{}\" of relation \"{}\" contains null values",
            act.col_name, cur.table_name);
      }
    }

    TableCatalogEntry updated = cur;
    updated.columns[*col_idx].nullable = false;
    updated.columns[*col_idx].not_null_commit_ts = 0;

    TableOverlayMutationFlags flags;
    flags.newly_set_not_null_col_ids.push_back(
        updated.columns[*col_idx].col_id);
    return catalog->StageTableMutationInTxn(
        txn->txn_id(), sp_depth,
        std::make_shared<const TableCatalogEntry>(std::move(updated)), flags);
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

  if (cur.columns[*col_idx].nullable) {
    return Status::Ok();
  }

  TableCatalogEntry updated = cur;
  updated.columns[*col_idx].nullable = true;
  updated.columns[*col_idx].not_null_commit_ts = 0;

  TableOverlayMutationFlags flags;
  flags.dropped_not_null_col_ids.push_back(updated.columns[*col_idx].col_id);
  return catalog->StageTableMutationInTxn(
      txn->txn_id(), sp_depth,
      std::make_shared<const TableCatalogEntry>(std::move(updated)), flags);
}

// 5. `ALTER TABLE t ADD [CONSTRAINT name] CHECK (expr)`
Status HandleAddCheck(const TableCatalogEntry& cur,
                      const ast::AlterTableAction& act, Catalog* catalog,
                      Transaction* txn, size_t sp_depth,
                      const ExecContext* exec_ctx) {
  if (act.check_spec.expr == nullptr) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "CHECK constraint missing expression");
  }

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
    cname = PickAutoName(used, cur.table_name + "_check",
                         /*check_relation_ns=*/false, *catalog,
                         cur.schema_name);
  }

  auto bound_chk_res =
      Binder::BindTableCheckExpr(cur, *act.check_spec.expr, *catalog);
  if (!bound_chk_res.ok()) {
    return bound_chk_res.status();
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

  auto rows_res = ReadAllLiveRows(cur, *txn);
  if (!rows_res.ok()) {
    return rows_res.status();
  }

  for (const LiveRowSnapshot& row : rows_res.value()) {
    auto eval_res = EvalSingleRowExpr(
        *bound_chk_res.value(), user_types,
        std::span<const Value>(row.values.data(), user_types.size()), exec_ctx);
    if (!eval_res.ok()) {
      return eval_res.status();
    }
    if (!eval_res.value().IsNull() && !eval_res.value().GetBool()) {
      return Status::Errorf(
          SqlState::CHECK_VIOLATION,
          "check constraint \"{}\" of relation \"{}\" is violated by some row",
          cname, cur.table_name);
    }
  }

  TableCatalogEntry updated = cur;
  TableOverlayMutationFlags flags;
  flags.newly_added_check_names.push_back(cname);
  updated.check_constraints.push_back(
      CheckConstraintDef{std::move(cname), act.check_spec.expr_sql, 0u});

  return catalog->StageTableMutationInTxn(
      txn->txn_id(), sp_depth,
      std::make_shared<const TableCatalogEntry>(std::move(updated)), flags);
}

// 6. `ALTER TABLE t ADD [CONSTRAINT name] UNIQUE (cols...)`
Status HandleAddUnique(const TableCatalogEntry& cur,
                       const ast::AlterTableAction& act, Catalog* catalog,
                       Transaction* txn, size_t sp_depth) {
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
    key_cols.push_back(IndexColumnDef{*cidx, /*is_desc=*/false});
  }

  const auto used = CollectTableConstraintNames(cur);
  std::string cname = act.unique_spec.name;
  if (!cname.empty()) {
    if (used.contains(cname)) {
      return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                            "constraint \"{}\" for relation \"{}\" already "
                            "exists",
                            cname, cur.table_name);
    }
    if (RelationNameExists(*catalog, cur.schema_name, cname)) {
      return Status::Errorf(SqlState::DUPLICATE_TABLE,
                            "relation \"{}\" already exists", cname);
    }
  } else {
    std::string base = cur.table_name;
    for (const std::string& cn : act.unique_spec.columns) {
      base += "_" + cn;
    }
    base += "_key";
    cname = PickAutoName(used, base, /*check_relation_ns=*/true, *catalog,
                         cur.schema_name);
  }

  if (Status st =
          GuardPostSnapshotWrites(*catalog, cur.table_id, *txn, "ADD UNIQUE");
      !st.ok()) {
    return st;
  }

  auto iid_res = catalog->AllocateIndexIdInTxn(txn->txn_id(), sp_depth);
  if (!iid_res.ok()) {
    return iid_res.status();
  }

  IndexCatalogEntry new_idx(iid_res.value(), cur.table_id, cur.schema_name,
                            cname, /*unique=*/true, std::move(key_cols),
                            /*created_ts=*/0, /*constraint=*/true);

  auto rows_res = ReadAllLiveRows(cur, *txn);
  if (!rows_res.ok()) {
    return rows_res.status();
  }

  std::unordered_set<std::string> seen_unique;
  std::vector<Value> pk_vals;
  for (const LiveRowSnapshot& row : rows_res.value()) {
    (void)detail::EncodePkFromRowValues(cur, row.values, &pk_vals);
    detail::EncodedIndexRecord rec = detail::EncodeIndexRecordFromRow(
        cur.table_id, new_idx, row.values, pk_vals);
    if (rec.is_unique_non_null && !seen_unique.insert(rec.key).second) {
      return Status::Errorf(
          SqlState::UNIQUE_VIOLATION,
          "could not create unique index \"{}\": duplicate key value", cname);
    }
    if (Status st =
            txn->BufferPut(rec.key, std::move(rec.val), WriteIntent::INSERT);
        !st.ok()) {
      return st;
    }
  }

  TableCatalogEntry updated = cur;
  updated.indexes.push_back(new_idx);

  TableOverlayMutationFlags flags;
  flags.newly_created_index_ids.push_back(new_idx.index_id);
  if (Status st = catalog->StageTableMutationInTxn(
          txn->txn_id(), sp_depth,
          std::make_shared<const TableCatalogEntry>(std::move(updated)), flags);
      !st.ok()) {
    return st;
  }

  return txn->CommitStatement();
}

// 7. `ALTER TABLE t ADD [CONSTRAINT name] FOREIGN KEY (...) REFERENCES ...`
Status HandleAddForeignKey(const TableCatalogEntry& cur,
                           const ast::AlterTableAction& act, Catalog* catalog,
                           Transaction* txn, size_t sp_depth,
                           const ExecContext* exec_ctx) {
  auto fk_res =
      Binder::ValidateAndBuildAlterForeignKey(cur, act.fk_spec, *catalog);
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
    auto p_res = catalog->GetTableById(fk.ref_table_id);
    if (!p_res.ok()) {
      return p_res.status();
    }
    parent_holder = std::move(p_res).value();
    parent_ptr = parent_holder.get();
  }

  auto rows_res = ReadAllLiveRows(cur, *txn);
  if (!rows_res.ok()) {
    return rows_res.status();
  }

  for (const LiveRowSnapshot& row : rows_res.value()) {
    if (Status st = VerifyChildRowMatchesParentFk(cur, fk, *parent_ptr,
                                                  row.values, *txn, exec_ctx);
        !st.ok()) {
      return st;
    }
  }

  TableCatalogEntry updated = cur;
  fk.fk_id = updated.next_fk_id++;
  fk.created_commit_ts = 0;

  TableOverlayMutationFlags flags;
  flags.newly_added_fk_ids.push_back(fk.fk_id);
  updated.foreign_keys.push_back(std::move(fk));

  return catalog->StageTableMutationInTxn(
      txn->txn_id(), sp_depth,
      std::make_shared<const TableCatalogEntry>(std::move(updated)), flags);
}

// 8. `ALTER TABLE t ADD [CONSTRAINT name] PRIMARY KEY (cols...)`
Status HandleAddPrimaryKey(const TableCatalogEntry& cur,
                           const ast::AlterTableAction& act, Catalog* catalog,
                           Transaction* txn, size_t sp_depth) {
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
    new_pk_indices.push_back(*cidx);
  }

  const auto used = CollectTableConstraintNames(cur);
  std::string pk_name = act.constraint_name;
  if (!pk_name.empty()) {
    if (used.contains(pk_name)) {
      return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                            "constraint \"{}\" for relation \"{}\" already "
                            "exists",
                            pk_name, cur.table_name);
    }
    if (RelationNameExists(*catalog, cur.schema_name, pk_name)) {
      return Status::Errorf(SqlState::DUPLICATE_TABLE,
                            "relation \"{}\" already exists", pk_name);
    }
  } else {
    pk_name = PickAutoName(used, cur.table_name + "_pkey",
                           /*check_relation_ns=*/true, *catalog,
                           cur.schema_name);
  }

  if (Status st = GuardPostSnapshotWrites(*catalog, cur.table_id, *txn,
                                          "ADD PRIMARY KEY");
      !st.ok()) {
    return st;
  }

  auto old_rows_res = ReadAllLiveRows(cur, *txn);
  if (!old_rows_res.ok()) {
    return old_rows_res.status();
  }

  // Verify every live row has non-NULL PK columns before rewriting.
  for (const LiveRowSnapshot& row : old_rows_res.value()) {
    for (uint32_t pk_idx : new_pk_indices) {
      if (row.values[pk_idx].IsNull()) {
        return Status::Errorf(
            SqlState::NOT_NULL_VIOLATION,
            "column \"{}\" of relation \"{}\" contains null values",
            cur.columns[pk_idx].name, cur.table_name);
      }
    }
  }

  TableCatalogEntry updated = cur;
  // Strip trailing hidden `_rowid` column.
  if (updated.has_hidden_rowid && !updated.columns.empty()) {
    updated.columns.pop_back();
    updated.has_hidden_rowid = false;
  }
  updated.pk_col_indices = new_pk_indices;
  updated.pk_constraint_name = std::move(pk_name);
  for (uint32_t pk_idx : updated.pk_col_indices) {
    updated.columns[pk_idx].nullable = false;
  }

  // Drop the trailing `_rowid` value from every row vector.
  std::vector<std::vector<Value>> new_rows;
  new_rows.reserve(old_rows_res.value().size());
  for (const LiveRowSnapshot& old_row : old_rows_res.value()) {
    std::vector<Value> row(old_row.values.begin(),
                           old_row.values.begin() +
                               static_cast<std::ptrdiff_t>(user_cnt));
    new_rows.push_back(std::move(row));
  }

  return CommitRewrittenTableAndIndexes(cur, std::move(updated),
                                        old_rows_res.value(), new_rows, catalog,
                                        txn, sp_depth);
}

// Helper shared by `DROP CONSTRAINT <pk>` and `DROP COLUMN ... CASCADE` on a
// PK column: appends a hidden `_rowid INT8 NOT NULL` column to `updated` and
// appends freshly allocated `_rowid` values to every row in `new_rows`.
Status AppendHiddenRowIdLayout(TableCatalogEntry* updated,
                               std::vector<std::vector<Value>>* new_rows,
                               Catalog* catalog) {
  ColumnDef rowid_col(updated->next_col_id++, Catalog::kHiddenRowIdColumnName,
                      LogicalType{TypeId::INT8}, /*nullable=*/false);
  const uint32_t rowid_idx = static_cast<uint32_t>(updated->columns.size());
  updated->columns.push_back(std::move(rowid_col));
  updated->has_hidden_rowid = true;
  updated->pk_col_indices = {rowid_idx};
  updated->pk_constraint_name.clear();

  for (std::vector<Value>& row : *new_rows) {
    auto rid_res = catalog->AllocateRowId(updated->table_id);
    if (!rid_res.ok()) {
      return rid_res.status();
    }
    row.push_back(Value::MakeInt8(rid_res.value()));
  }
  return Status::Ok();
}

// Helper shared by `DROP CONSTRAINT` and `DROP COLUMN`: audits or cascades
// incoming FKs from child tables that depend on a dropped UNIQUE index,
// explicit PK, or dropped column.
Status AuditOrCascadeIncomingFks(
    const TableCatalogEntry& parent,
    const std::function<bool(const ForeignKeyConstraintDef&)>& depends_pred,
    bool cascade, std::string_view dropped_desc, Catalog* catalog,
    Transaction* txn, size_t sp_depth, TableCatalogEntry* self_updated_out) {
  std::unordered_map<uint32_t, std::unordered_set<uint32_t>> fks_to_drop_by_tid;

  for (const auto& [child_tbl, fk] :
       catalog->ListReferencingForeignKeys(parent.table_id)) {
    if (!depends_pred(fk)) {
      continue;
    }
    if (!cascade) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop {} because constraint \"{}\" on table \"{}\" depends on "
          "it",
          dropped_desc, fk.name, child_tbl->table_name);
    }
    fks_to_drop_by_tid[child_tbl->table_id].insert(fk.fk_id);
  }

  for (const auto& [child_tid, fk_ids] : fks_to_drop_by_tid) {
    if (child_tid == parent.table_id && self_updated_out != nullptr) {
      std::erase_if(self_updated_out->foreign_keys,
                    [&](const ForeignKeyConstraintDef& f) {
                      return fk_ids.contains(f.fk_id);
                    });
      continue;
    }

    auto child_res = catalog->GetTableById(child_tid);
    if (!child_res.ok()) {
      return child_res.status();
    }
    TableCatalogEntry child_upd = *child_res.value();
    std::erase_if(child_upd.foreign_keys,
                  [&](const ForeignKeyConstraintDef& f) {
                    return fk_ids.contains(f.fk_id);
                  });
    if (Status st = catalog->StageTableMutationInTxn(
            txn->txn_id(), sp_depth,
            std::make_shared<const TableCatalogEntry>(std::move(child_upd)), {});
        !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

// 9. `ALTER TABLE t DROP CONSTRAINT [IF EXISTS] name [RESTRICT | CASCADE]`
Status HandleDropConstraint(const TableCatalogEntry& cur,
                            const ast::AlterTableAction& act, Catalog* catalog,
                            Transaction* txn, size_t sp_depth) {
  const std::string& target = act.constraint_name;

  // (a) CHECK constraint
  for (size_t i = 0; i < cur.check_constraints.size(); ++i) {
    if (cur.check_constraints[i].name == target) {
      TableCatalogEntry updated = cur;
      updated.check_constraints.erase(
          updated.check_constraints.begin() + static_cast<std::ptrdiff_t>(i));
      return catalog->StageTableMutationInTxn(
          txn->txn_id(), sp_depth,
          std::make_shared<const TableCatalogEntry>(std::move(updated)), {});
    }
  }

  // (b) FOREIGN KEY constraint
  for (size_t i = 0; i < cur.foreign_keys.size(); ++i) {
    if (cur.foreign_keys[i].name == target) {
      TableCatalogEntry updated = cur;
      updated.foreign_keys.erase(
          updated.foreign_keys.begin() + static_cast<std::ptrdiff_t>(i));
      return catalog->StageTableMutationInTxn(
          txn->txn_id(), sp_depth,
          std::make_shared<const TableCatalogEntry>(std::move(updated)), {});
    }
  }

  // (c) UNIQUE constraint (`IndexCatalogEntry` with `is_constraint == true`)
  for (size_t i = 0; i < cur.indexes.size(); ++i) {
    const IndexCatalogEntry& idx = cur.indexes[i];
    if (idx.is_constraint && idx.index_name == target) {
      TableCatalogEntry updated = cur;
      const uint32_t dropped_iid = idx.index_id;

      // Any incoming FK referencing columns no longer covered by a remaining
      // PK or UNIQUE index depends on this UNIQUE constraint.
      auto dep_pred = [&](const ForeignKeyConstraintDef& fk) {
        return !Catalog::HasCoveringUniqueKey(
            cur, fk.ref_col_ids, /*excluded_index_id=*/dropped_iid,
            /*exclude_pk=*/false);
      };
      if (Status st = AuditOrCascadeIncomingFks(
              cur, dep_pred, act.cascade,
              "constraint \"" + target + "\" on table \"" + cur.table_name +
                  "\"",
              catalog, txn, sp_depth, &updated);
          !st.ok()) {
        return st;
      }

      updated.indexes.erase(updated.indexes.begin() +
                            static_cast<std::ptrdiff_t>(i));
      TableOverlayMutationFlags flags;
      flags.replaced_or_dropped_index_ids.push_back(dropped_iid);
      return catalog->StageTableMutationInTxn(
          txn->txn_id(), sp_depth,
          std::make_shared<const TableCatalogEntry>(std::move(updated)), flags);
    }
  }

  // (d) Explicit PRIMARY KEY constraint (rewrites rows to hidden `_rowid`
  //     layout while preserving former PK columns as `NOT NULL`, matching PG).
  const std::string pk_name = cur.EffectivePkName();
  if (!pk_name.empty() && pk_name == target) {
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
            catalog, txn, sp_depth, &updated);
        !st.ok()) {
      return st;
    }

    auto old_rows_res = ReadAllLiveRows(cur, *txn);
    if (!old_rows_res.ok()) {
      return old_rows_res.status();
    }

    std::vector<std::vector<Value>> new_rows;
    new_rows.reserve(old_rows_res.value().size());
    for (const LiveRowSnapshot& r : old_rows_res.value()) {
      new_rows.push_back(r.values);
    }

    if (Status st = AppendHiddenRowIdLayout(&updated, &new_rows, catalog);
        !st.ok()) {
      return st;
    }

    return CommitRewrittenTableAndIndexes(cur, std::move(updated),
                                          old_rows_res.value(), new_rows,
                                          catalog, txn, sp_depth);
  }

  if (act.if_exists) {
    return Status::Ok();
  }

  return Status::Errorf(SqlState::UNDEFINED_OBJECT,
                        "constraint \"{}\" of relation \"{}\" does not exist",
                        target, cur.table_name);
}

// 10. `ALTER TABLE t ADD COLUMN [IF NOT EXISTS] <col_spec>`
Status HandleAddColumn(const TableCatalogEntry& cur,
                       const ast::AlterTableAction& act, Catalog* catalog,
                       Transaction* txn, size_t sp_depth,
                       const ExecContext* exec_ctx) {
  const ast::ColumnSpec& spec = act.column_spec;
  if (spec.name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "column name cannot be empty");
  }
  if (spec.name == Catalog::kHiddenRowIdColumnName) {
    return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                         "column name \"_rowid\" is reserved");
  }

  if (cur.FindColumnIndex(spec.name).has_value()) {
    if (act.if_not_exists) {
      return Status::Ok();
    }
    return Status::Errorf(SqlState::DUPLICATE_COLUMN,
                          "column \"{}\" of relation \"{}\" already exists",
                          spec.name, cur.table_name);
  }

  if (spec.is_primary_key && !cur.has_hidden_rowid &&
      !cur.pk_col_indices.empty()) {
    return Status::Errorf(SqlState::INVALID_TABLE_DEFINITION,
                          "multiple primary keys for table \"{}\" are not "
                          "allowed",
                          cur.table_name);
  }

  auto resolved_type_res = Binder::ResolveTypeRef(spec.type_ref, *catalog);
  if (!resolved_type_res.ok()) {
    return resolved_type_res.status();
  }
  const LogicalType col_type = std::move(resolved_type_res).value();

  if ((spec.is_serial || spec.identity != IdentityKind::NONE) &&
      col_type.id != TypeId::INT4 && col_type.id != TypeId::INT8) {
    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "identity or serial column \"{}\" must have integer or bigint type",
        spec.name);
  }

  if (Status st =
          GuardPostSnapshotWrites(*catalog, cur.table_id, *txn, "ADD COLUMN");
      !st.ok()) {
    return st;
  }

  // Guard referenced parent tables for inline `REFERENCES` under RR/SER,
  // honoring `ScopedSearchPath` via `Catalog::ResolveTable`.
  for (const ast::ForeignKeySpec& fk_spec : spec.foreign_keys) {
    if (fk_spec.ref_schema == "pg_catalog") {
      continue;
    }
    auto p_res = catalog->ResolveTable(fk_spec.ref_schema, fk_spec.ref_table);
    if (p_res.ok() && p_res.value()->table_id != cur.table_id) {
      if (Status st = GuardPostSnapshotWrites(*catalog, p_res.value()->table_id,
                                              *txn, "ADD COLUMN REFERENCES");
          !st.ok()) {
        return st;
      }
    }
  }

  // Create transactional sequence first if `SERIAL` or `IDENTITY`.
  std::optional<SequenceCatalogEntry> created_seq;
  std::string effective_default_sql = spec.default_expr_sql;
  std::unique_ptr<BoundExpr> bound_default;

  if (spec.is_serial || spec.identity != IdentityKind::NONE) {
    CreateSequenceRequest sreq;
    sreq.schema_name = cur.schema_name;
    sreq.data_type = col_type;
    sreq.seq_name = PickAutoName(
        {}, cur.table_name + "_" + spec.name + "_seq",
        /*check_relation_ns=*/true, *catalog, cur.schema_name);

    if (spec.identity != IdentityKind::NONE &&
        spec.identity_options.has_value()) {
      const ast::SequenceOptions& opts = *spec.identity_options;
      if (opts.increment.has_value()) {
        sreq.increment = *opts.increment;
      }
      sreq.min_value = opts.min_value;
      sreq.max_value = opts.max_value;
      sreq.start_value = opts.start_value;
      if (opts.cache_size.has_value()) {
        sreq.cache_size = *opts.cache_size;
      }
      if (opts.cycle.has_value()) {
        sreq.cycle = *opts.cycle;
      }
    }

    auto seq_res =
        catalog->CreateSequenceInTxn(sreq, txn->txn_id(), sp_depth);
    if (!seq_res.ok()) {
      return seq_res.status();
    }
    created_seq = std::move(seq_res).value();

    if (spec.is_serial) {
      effective_default_sql =
          FormatSerialNextvalSql(cur.schema_name, created_seq->seq_name);
      auto expr_res = Parser::ParseExpr(effective_default_sql);
      if (!expr_res.ok()) {
        return expr_res.status();
      }
      auto bind_res =
          Binder::BindColumnDefaultExpr(*expr_res.value(), col_type, *catalog);
      if (!bind_res.ok()) {
        return bind_res.status();
      }
      bound_default = std::move(bind_res).value();
    }
  } else if (spec.default_expr != nullptr) {
    auto bind_res =
        Binder::BindColumnDefaultExpr(*spec.default_expr, col_type, *catalog);
    if (!bind_res.ok()) {
      return bind_res.status();
    }
    bound_default = std::move(bind_res).value();
  }

  // Construct the new `TableCatalogEntry` inserting the new column at
  // `insert_pos = UserColCount(cur)` (strictly before trailing `_rowid`).
  const size_t old_user_cnt = UserColCount(cur);
  const uint32_t insert_pos = static_cast<uint32_t>(old_user_cnt);

  TableCatalogEntry updated = cur;
  ColumnDef new_col(updated.next_col_id++, spec.name, col_type,
                    spec.nullable && !spec.is_primary_key && !spec.is_serial &&
                        spec.identity == IdentityKind::NONE);
  new_col.identity = spec.identity;
  if (spec.identity != IdentityKind::NONE && created_seq.has_value()) {
    new_col.identity_seq_id = created_seq->seq_id;
  } else if (!effective_default_sql.empty()) {
    new_col.default_expr_sql = effective_default_sql;
    if (spec.is_serial && created_seq.has_value()) {
      new_col.default_seq_refs = {DefaultSequenceRef{
          created_seq->seq_id,
          created_seq->schema_name,
          created_seq->seq_name,
      }};
    } else if (spec.default_expr != nullptr) {
      new_col.default_seq_refs =
          Binder::ExtractDefaultSequenceRefs(*spec.default_expr, *catalog);
    }
  }

  if (updated.has_hidden_rowid) {
    // Insert right before the trailing hidden `_rowid` column.
    updated.columns.insert(
        updated.columns.begin() + static_cast<std::ptrdiff_t>(insert_pos),
        std::move(new_col));
    if (spec.is_primary_key) {
      // Inline `PRIMARY KEY` promotes the keyless table to an explicit PK!
      updated.columns.pop_back();
      updated.has_hidden_rowid = false;
      updated.pk_col_indices = {insert_pos};
    } else {
      // `_rowid` shifted right by 1.
      updated.pk_col_indices = {
          static_cast<uint32_t>(updated.columns.size() - 1)};
    }
  } else {
    updated.columns.push_back(std::move(new_col));
  }

  // Resolve inline `PRIMARY KEY` constraint name if specified. Collect existing
  // constraint names from `cur` (strictly BEFORE the newly promoted PK) so the
  // default `<table>_pkey` name does not collide with itself!
  auto used_names = CollectTableConstraintNames(cur);
  if (spec.is_primary_key) {
    std::string pk_name = spec.pk_constraint_name;
    if (!pk_name.empty()) {
      if (used_names.contains(pk_name)) {
        return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                              "constraint \"{}\" for relation \"{}\" already "
                              "exists",
                              pk_name, cur.table_name);
      }
      if (RelationNameExists(*catalog, cur.schema_name, pk_name)) {
        return Status::Errorf(SqlState::DUPLICATE_TABLE,
                              "relation \"{}\" already exists", pk_name);
      }
    } else {
      pk_name = PickAutoName(used_names, cur.table_name + "_pkey",
                             /*check_relation_ns=*/true, *catalog,
                             cur.schema_name);
    }
    used_names.insert(pk_name);
    updated.pk_constraint_name = std::move(pk_name);
  }

  // Attach inline `UNIQUE` constraint index if requested.
  if (spec.is_unique) {
    std::string uname = spec.unique_constraint_name;
    if (!uname.empty()) {
      if (used_names.contains(uname)) {
        return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                              "constraint \"{}\" for relation \"{}\" already "
                              "exists",
                              uname, cur.table_name);
      }
      if (RelationNameExists(*catalog, cur.schema_name, uname)) {
        return Status::Errorf(SqlState::DUPLICATE_TABLE,
                              "relation \"{}\" already exists", uname);
      }
    } else {
      uname = PickAutoName(used_names, cur.table_name + "_" + spec.name + "_key",
                           /*check_relation_ns=*/true, *catalog,
                           cur.schema_name);
    }
    used_names.insert(uname);
    // `index_id` will be freshly assigned inside `CommitRewrittenTableAndIndexes`.
    updated.indexes.emplace_back(/*iid=*/0, updated.table_id,
                                 updated.schema_name, std::move(uname),
                                 /*unique=*/true,
                                 std::vector<IndexColumnDef>{{insert_pos, false}},
                                 /*created_ts=*/0, /*constraint=*/true);
  }

  // Bind and attach inline `CHECK` constraints on the new column.
  std::vector<std::unique_ptr<BoundExpr>> new_checks_bound;
  std::vector<std::string> new_check_names;
  for (const ast::CheckConstraintSpec& chk : spec.checks) {
    std::string cname = chk.name;
    if (!cname.empty()) {
      if (used_names.contains(cname)) {
        return Status::Errorf(SqlState::DUPLICATE_OBJECT,
                              "constraint \"{}\" for relation \"{}\" already "
                              "exists",
                              cname, cur.table_name);
      }
    } else {
      cname = PickAutoName(used_names,
                           cur.table_name + "_" + spec.name + "_check",
                           /*check_relation_ns=*/false, *catalog,
                           cur.schema_name);
    }
    used_names.insert(cname);

    auto bound_c = Binder::BindTableCheckExpr(updated, *chk.expr, *catalog);
    if (!bound_c.ok()) {
      return bound_c.status();
    }
    new_checks_bound.push_back(std::move(bound_c).value());
    new_check_names.push_back(cname);
    updated.check_constraints.push_back(
        CheckConstraintDef{std::move(cname), chk.expr_sql});
  }

  // Validate and attach inline `REFERENCES` FKs on the new column.
  std::vector<ForeignKeyConstraintDef> new_fks;
  for (const ast::ForeignKeySpec& fk_spec : spec.foreign_keys) {
    auto fk_res =
        Binder::ValidateAndBuildAlterForeignKey(updated, fk_spec, *catalog);
    if (!fk_res.ok()) {
      return fk_res.status();
    }
    ForeignKeyConstraintDef fk = std::move(fk_res).value();
    fk.fk_id = updated.next_fk_id++;
    new_fks.push_back(fk);
    updated.foreign_keys.push_back(std::move(fk));
  }

  // Read existing rows, evaluate per-row fill value, and check NOT NULL / CHECK.
  auto old_rows_res = ReadAllLiveRows(cur, *txn);
  if (!old_rows_res.ok()) {
    return old_rows_res.status();
  }

  std::vector<LogicalType> upd_full_types;
  std::vector<uint32_t> upd_full_indices;
  std::vector<LogicalType> upd_user_types;
  BuildTableTypes(updated, &upd_full_types, &upd_full_indices, &upd_user_types);

  std::vector<std::vector<Value>> new_rows;
  new_rows.reserve(old_rows_res.value().size());

  const bool col_not_null = !updated.columns[insert_pos].nullable;
  for (const LiveRowSnapshot& old_row : old_rows_res.value()) {
    Value fill_val = Value::Null(spec.type);
    if (spec.identity != IdentityKind::NONE && created_seq.has_value()) {
      auto nv_res = catalog->NextVal(created_seq->seq_id);
      if (!nv_res.ok()) {
        return nv_res.status();
      }
      if (spec.type.id == TypeId::INT4) {
        if (nv_res.value() < std::numeric_limits<int32_t>::min() ||
            nv_res.value() > std::numeric_limits<int32_t>::max()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        fill_val = Value::MakeInt4(static_cast<int32_t>(nv_res.value()));
      } else {
        fill_val = Value::MakeInt8(nv_res.value());
      }
    } else if (bound_default != nullptr) {
      auto eval_res = EvalSingleRowExpr(*bound_default, {}, {}, exec_ctx);
      if (!eval_res.ok()) {
        return eval_res.status();
      }
      fill_val = std::move(eval_res).value();
    }

    if (col_not_null && fill_val.IsNull()) {
      return Status::Errorf(
          SqlState::NOT_NULL_VIOLATION,
          "column \"{}\" of relation \"{}\" contains null values", spec.name,
          cur.table_name);
    }

    std::vector<Value> row;
    row.reserve(updated.columns.size());
    for (size_t c = 0; c < old_user_cnt; ++c) {
      row.push_back(old_row.values[c]);
    }
    row.push_back(std::move(fill_val));
    if (updated.has_hidden_rowid) {
      // Preserve existing hidden `_rowid` at the end.
      row.push_back(old_row.values.back());
    }

    // Validate newly attached column `CHECK` constraints on this row.
    for (size_t ci = 0; ci < new_checks_bound.size(); ++ci) {
      auto eval_res = EvalSingleRowExpr(
          *new_checks_bound[ci], upd_user_types,
          std::span<const Value>(row.data(), upd_user_types.size()), exec_ctx);
      if (!eval_res.ok()) {
        return eval_res.status();
      }
      if (!eval_res.value().IsNull() && !eval_res.value().GetBool()) {
        return Status::Errorf(
            SqlState::CHECK_VIOLATION,
            "check constraint \"{}\" of relation \"{}\" is violated by some row",
            new_check_names[ci], cur.table_name);
      }
    }

    new_rows.push_back(std::move(row));
  }

  // Rewrite rows + rebuild indexes + stage `updated` + `CommitStatement()`.
  const std::string final_col_name = spec.name;
  if (Status st = CommitRewrittenTableAndIndexes(
          cur, std::move(updated), old_rows_res.value(), new_rows, catalog, txn,
          sp_depth);
      !st.ok()) {
    return st;
  }

  // Validate inline `REFERENCES` FKs AFTER rewriting (so self-referencing
  // inline FKs observe the newly written rows & indexes cleanly).
  if (!new_fks.empty()) {
    auto refreshed_res = catalog->GetTableById(cur.table_id);
    if (!refreshed_res.ok()) {
      return refreshed_res.status();
    }
    const TableCatalogEntry& child_now = *refreshed_res.value();
    for (const ForeignKeyConstraintDef& fk : new_fks) {
      const TableCatalogEntry* parent_ptr = &child_now;
      std::shared_ptr<const TableCatalogEntry> parent_holder;
      if (fk.ref_table_id != child_now.table_id) {
        auto p_res = catalog->GetTableById(fk.ref_table_id);
        if (!p_res.ok()) {
          return p_res.status();
        }
        parent_holder = std::move(p_res).value();
        parent_ptr = parent_holder.get();
      }
      for (const std::vector<Value>& row : new_rows) {
        if (Status st = VerifyChildRowMatchesParentFk(child_now, fk,
                                                      *parent_ptr, row, *txn,
                                                      exec_ctx);
            !st.ok()) {
          return st;
        }
      }
    }
  }

  // Link newly created `SERIAL` / `IDENTITY` sequence's `OWNED BY` to the now-
  // staged column so `DROP COLUMN` / `DROP TABLE` / `pg_get_serial_sequence`
  // track it seamlessly.
  if (created_seq.has_value()) {
    AlterSequenceRequest own_req;
    own_req.schema_name = cur.schema_name;
    own_req.seq_name = created_seq->seq_name;
    own_req.has_owned_by = true;
    own_req.owned_by_schema = cur.schema_name;
    own_req.owned_by_table = cur.table_name;
    own_req.owned_by_col = final_col_name;
    if (Status st =
            catalog->AlterSequenceInTxn(own_req, txn->txn_id(), sp_depth);
        !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

// 11. `ALTER TABLE t DROP COLUMN [IF EXISTS] col [RESTRICT | CASCADE]`
Status HandleDropColumn(const TableCatalogEntry& cur,
                        const ast::AlterTableAction& act, Catalog* catalog,
                        Transaction* txn, size_t sp_depth) {
  if (act.col_name == Catalog::kHiddenRowIdColumnName) {
    return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                         "cannot drop system column \"_rowid\"");
  }

  const size_t user_cnt = UserColCount(cur);
  const auto drop_idx_opt = cur.FindColumnIndex(act.col_name);
  if (!drop_idx_opt.has_value() || *drop_idx_opt >= user_cnt) {
    if (act.if_exists) {
      return Status::Ok();
    }
    return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                          "column \"{}\" of relation \"{}\" does not exist",
                          act.col_name, cur.table_name);
  }

  if (user_cnt <= 1) {
    return Status::Errorf(
        SqlState::INVALID_TABLE_DEFINITION,
        "cannot drop the only user column \"{}\" of table \"{}\"", act.col_name,
        cur.table_name);
  }

  if (Status st =
          GuardPostSnapshotWrites(*catalog, cur.table_id, *txn, "DROP COLUMN");
      !st.ok()) {
    return st;
  }

  const uint32_t drop_idx = *drop_idx_opt;
  const uint32_t drop_col_id = cur.columns[drop_idx].col_id;

  // Audit views referencing `(cur.table_id, drop_col_id)` (`RESTRICT` rejects
  // `2BP01`; `CASCADE` drops all transitively dependent views in reverse
  // topological order after all pre-rewrite checks succeed).
  const auto direct_dep_views =
      catalog->ListDependentViewsOfTableColumn(cur.table_id, drop_col_id);
  if (!direct_dep_views.empty() && !act.cascade) {
    return Status::Errorf(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot drop column \"{}\" of table \"{}\" because view \"{}\" depends "
        "on it",
        act.col_name, cur.table_name, direct_dep_views.front()->view_name);
  }

  // Audit dependencies on `drop_col_id`:
  //   (a) Incoming child FKs referencing `drop_col_id` (always fail under
  //       `RESTRICT`; dropped under `CASCADE`).
  //   (b) Explicit PK containing `drop_idx`: in PostgreSQL, dropping a PK
  //       column drops the PK constraint automatically (and cascades to any
  //       incoming FKs that depended on that PK -> fail under `RESTRICT` if
  //       such FKs exist!).
  const bool in_explicit_pk =
      !cur.has_hidden_rowid &&
      std::find(cur.pk_col_indices.begin(), cur.pk_col_indices.end(),
                drop_idx) != cur.pk_col_indices.end();

  TableCatalogEntry updated = cur;

  auto incoming_dep_pred = [&](const ForeignKeyConstraintDef& fk) {
    // Direct reference to the dropped column.
    if (std::find(fk.ref_col_ids.begin(), fk.ref_col_ids.end(), drop_col_id) !=
        fk.ref_col_ids.end()) {
      return true;
    }
    // Indirect reference whose covering unique key was the dropped PK or a
    // dropped UNIQUE index touching `drop_idx`.
    bool still_covered = false;
    if (!in_explicit_pk && !cur.has_hidden_rowid &&
        cur.pk_col_indices.size() == fk.ref_col_ids.size()) {
      std::unordered_set<uint32_t> pk_cids;
      for (uint32_t p : cur.pk_col_indices) {
        pk_cids.insert(cur.columns[p].col_id);
      }
      still_covered = std::all_of(fk.ref_col_ids.begin(), fk.ref_col_ids.end(),
                                  [&](uint32_t c) { return pk_cids.contains(c); });
    }
    if (!still_covered) {
      for (const IndexCatalogEntry& idx : cur.indexes) {
        if (!idx.is_unique || idx.key_columns.size() != fk.ref_col_ids.size()) {
          continue;
        }
        bool touches_drop = false;
        std::unordered_set<uint32_t> icids;
        for (const IndexColumnDef& kc : idx.key_columns) {
          if (kc.col_idx == drop_idx) {
            touches_drop = true;
            break;
          }
          icids.insert(cur.columns[kc.col_idx].col_id);
        }
        if (!touches_drop &&
            std::all_of(fk.ref_col_ids.begin(), fk.ref_col_ids.end(),
                        [&](uint32_t c) { return icids.contains(c); })) {
          still_covered = true;
          break;
        }
      }
    }
    return !still_covered;
  };

  if (Status st = AuditOrCascadeIncomingFks(
          cur, incoming_dep_pred, act.cascade,
          "column \"" + act.col_name + "\" of table \"" + cur.table_name + "\"",
          catalog, txn, sp_depth, &updated);
      !st.ok()) {
    return st;
  }

  // Under `RESTRICT`, reject dropping a column referenced by the explicit PK,
  // any secondary/unique index, any `CHECK` constraint, or any outgoing FK.
  if (!act.cascade) {
    if (in_explicit_pk) {
      return Status::Errorf(
          SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
          "cannot drop column \"{}\" of table \"{}\" because constraint \"{}\" "
          "depends on it",
          act.col_name, cur.table_name, cur.EffectivePkName());
    }
    for (const IndexCatalogEntry& idx : cur.indexes) {
      for (const IndexColumnDef& kc : idx.key_columns) {
        if (kc.col_idx == drop_idx) {
          return Status::Errorf(
              SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
              "cannot drop column \"{}\" of table \"{}\" because index \"{}\" "
              "depends on it",
              act.col_name, cur.table_name, idx.index_name);
        }
      }
    }
    for (const CheckConstraintDef& chk : cur.check_constraints) {
      auto expr_res = Parser::ParseExpr(chk.expr_sql);
      if (!expr_res.ok()) {
        return expr_res.status();
      }
      if (ExprReferencesColumn(*expr_res.value(), cur.table_name,
                               act.col_name)) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop column \"{}\" of table \"{}\" because check "
            "constraint \"{}\" depends on it",
            act.col_name, cur.table_name, chk.name);
      }
    }
    for (const ForeignKeyConstraintDef& fk : cur.foreign_keys) {
      if (std::find(fk.col_ids.begin(), fk.col_ids.end(), drop_col_id) !=
          fk.col_ids.end()) {
        return Status::Errorf(
            SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
            "cannot drop column \"{}\" of table \"{}\" because foreign key "
            "constraint \"{}\" depends on it",
            act.col_name, cur.table_name, fk.name);
      }
    }
  }

  // Drop outgoing FKs on `cur` that reference `drop_col_id`.
  std::erase_if(updated.foreign_keys, [&](const ForeignKeyConstraintDef& fk) {
    return std::find(fk.col_ids.begin(), fk.col_ids.end(), drop_col_id) !=
           fk.col_ids.end();
  });

  // Drop CHECK constraints referencing `act.col_name`.
  std::vector<CheckConstraintDef> surviving_checks;
  for (const CheckConstraintDef& chk : updated.check_constraints) {
    auto expr_res = Parser::ParseExpr(chk.expr_sql);
    if (!expr_res.ok()) {
      return expr_res.status();
    }
    if (!ExprReferencesColumn(*expr_res.value(), cur.table_name, act.col_name)) {
      surviving_checks.push_back(chk);
    }
  }
  updated.check_constraints = std::move(surviving_checks);

  // Drop indexes touching `drop_idx` and shift surviving index `col_idx`s.
  std::vector<IndexCatalogEntry> surviving_indexes;
  for (IndexCatalogEntry idx : updated.indexes) {
    bool touches = false;
    for (IndexColumnDef& kc : idx.key_columns) {
      if (kc.col_idx == drop_idx) {
        touches = true;
        break;
      }
      if (kc.col_idx > drop_idx) {
        --kc.col_idx;
      }
    }
    if (!touches) {
      surviving_indexes.push_back(std::move(idx));
    }
  }
  updated.indexes = std::move(surviving_indexes);

  // Auto-drop any extended statistics object referencing `drop_col_id`
  // (matching PostgreSQL `DEPENDENCY_AUTO` semantics: succeeds under both
  // `RESTRICT` and `CASCADE`).
  std::erase_if(updated.extended_stats, [&](const ExtendedStatDef& def) {
    return std::find(def.col_ids.begin(), def.col_ids.end(), drop_col_id) !=
           def.col_ids.end();
  });

  // Remove column from `updated.columns`.
  updated.columns.erase(updated.columns.begin() +
                        static_cast<std::ptrdiff_t>(drop_idx));

  // Read live rows and slice out `drop_idx`.
  auto old_rows_res = ReadAllLiveRows(cur, *txn);
  if (!old_rows_res.ok()) {
    return old_rows_res.status();
  }

  std::vector<std::vector<Value>> new_rows;
  new_rows.reserve(old_rows_res.value().size());
  for (const LiveRowSnapshot& old_row : old_rows_res.value()) {
    std::vector<Value> row;
    row.reserve(old_row.values.size() - 1);
    for (size_t c = 0; c < old_row.values.size(); ++c) {
      if (c != drop_idx) {
        row.push_back(old_row.values[c]);
      }
    }
    new_rows.push_back(std::move(row));
  }

  // Update PK layout: if dropped column belonged to explicit PK, migrate to
  // hidden `_rowid`; otherwise shift every `pk_idx > drop_idx` down by 1.
  if (in_explicit_pk) {
    if (Status st = AppendHiddenRowIdLayout(&updated, &new_rows, catalog);
        !st.ok()) {
      return st;
    }
  } else {
    for (uint32_t& pk_idx : updated.pk_col_indices) {
      if (pk_idx > drop_idx) {
        --pk_idx;
      }
    }
  }

  // Drop any owned sequences (`SERIAL`, `IDENTITY`, or `OWNED BY`) attached to
  // `(cur.table_id, drop_col_id)`.
  // Drop transitively dependent views under `CASCADE` in reverse topological
  // order before dropping owned sequences and committing the rewritten table.
  if (!direct_dep_views.empty()) {
    const auto ordered_views =
        session_detail::CollectTransitiveDependentViewsReverseTopo(
            *catalog, direct_dep_views);
    for (const auto& v : ordered_views) {
      if (Status st = catalog->DropViewInTxn(v->schema_name, v->view_name,
                                             /*if_exists=*/false, txn->txn_id(),
                                             sp_depth);
          !st.ok()) {
        return st;
      }
    }
  }

  for (const SequenceCatalogEntry& seq :
       catalog->ListOwnedSequences(cur.table_id)) {
    if (seq.owned_by_col_id == drop_col_id) {
      if (Status st = catalog->DropOwnedSequenceInTxn(
              seq.seq_id, txn->txn_id(), sp_depth);
          !st.ok()) {
        return st;
      }
    }
  }

  return CommitRewrittenTableAndIndexes(cur, std::move(updated),
                                        old_rows_res.value(), new_rows, catalog,
                                        txn, sp_depth);
}

// 12. `ALTER TABLE t ALTER COLUMN col [SET DATA] TYPE <new_type> [USING expr]`
Status HandleAlterColumnType(const TableCatalogEntry& cur,
                             const ast::AlterTableAction& act, Catalog* catalog,
                             Transaction* txn, size_t sp_depth,
                             const ExecContext* exec_ctx) {
  if (act.col_name == Catalog::kHiddenRowIdColumnName) {
    return Status::Error(SqlState::INVALID_TABLE_DEFINITION,
                         "cannot alter type of system column \"_rowid\"");
  }

  const size_t user_cnt = UserColCount(cur);
  const auto col_idx_opt = cur.FindColumnIndex(act.col_name);
  if (!col_idx_opt.has_value() || *col_idx_opt >= user_cnt) {
    return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                          "column \"{}\" of relation \"{}\" does not exist",
                          act.col_name, cur.table_name);
  }

  const uint32_t col_idx = *col_idx_opt;
  const ColumnDef& old_col = cur.columns[col_idx];
  const uint32_t col_id = old_col.col_id;

  // Reject altering the type of any column referenced by a dependent view
  // (matching PostgreSQL's view column type dependency rule).
  if (auto dep_views =
          catalog->ListDependentViewsOfTableColumn(cur.table_id, col_id);
      !dep_views.empty()) {
    return Status::Errorf(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot alter type of column \"{}\" of table \"{}\" because view "
        "\"{}\" depends on it",
        act.col_name, cur.table_name, dep_views.front()->view_name);
  }

  auto resolved_new_type_res =
      Binder::ResolveTypeRef(act.new_type_ref, *catalog);
  if (!resolved_new_type_res.ok()) {
    return resolved_new_type_res.status();
  }
  const LogicalType new_type = std::move(resolved_new_type_res).value();

  // Identity columns must remain integer (`INT4` or `INT8`).
  if (old_col.identity != IdentityKind::NONE &&
      new_type.id != TypeId::INT4 && new_type.id != TypeId::INT8) {
    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "identity column \"{}\" must have integer or bigint type",
        old_col.name);
  }

  // No-op short-circuit when type is identical and no explicit `USING` expr.
  if (old_col.type == new_type && act.using_expr == nullptr) {
    return Status::Ok();
  }

  // Check FK type compatibility for both outgoing and incoming FKs touching
  // `col_id` (`CommonSuperType(child_type, parent_type) != INVALID`).
  for (const ForeignKeyConstraintDef& fk : cur.foreign_keys) {
    for (size_t i = 0; i < fk.col_ids.size(); ++i) {
      if (fk.col_ids[i] != col_id) {
        continue;
      }
      LogicalType parent_type;
      if (fk.ref_table_id == cur.table_id) {
        const auto pidx = cur.FindColumnIndexById(fk.ref_col_ids[i]);
        parent_type = (fk.ref_col_ids[i] == col_id)
                          ? new_type
                          : cur.columns[*pidx].type;
      } else {
        auto p_res = catalog->GetTableById(fk.ref_table_id);
        if (!p_res.ok()) {
          return p_res.status();
        }
        const auto pidx = p_res.value()->FindColumnIndexById(fk.ref_col_ids[i]);
        parent_type = p_res.value()->columns[*pidx].type;
      }
      if (CommonSuperType(new_type, parent_type).id == TypeId::INVALID) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "foreign key constraint \"{}\" cannot be implemented: incompatible "
            "types {} and {}",
            fk.name, new_type.Name(), parent_type.Name());
      }
    }
  }

  std::vector<
      std::pair<std::shared_ptr<const TableCatalogEntry>, ForeignKeyConstraintDef>>
      incoming_fks_touching_col;
  for (const auto& [child_tbl, fk] :
       catalog->ListReferencingForeignKeys(cur.table_id)) {
    for (size_t i = 0; i < fk.ref_col_ids.size(); ++i) {
      if (fk.ref_col_ids[i] != col_id) {
        continue;
      }
      const auto cidx = child_tbl->FindColumnIndexById(fk.col_ids[i]);
      const LogicalType child_type =
          (child_tbl->table_id == cur.table_id && fk.col_ids[i] == col_id)
              ? new_type
              : child_tbl->columns[*cidx].type;
      if (CommonSuperType(child_type, new_type).id == TypeId::INVALID) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "foreign key constraint \"{}\" cannot be implemented: incompatible "
            "types {} and {}",
            fk.name, child_type.Name(), new_type.Name());
      }
      incoming_fks_touching_col.emplace_back(child_tbl, fk);
      break;
    }
  }

  // Bind conversion expression (`USING <expr>` or implicit cast `col::new_type`).
  auto conv_expr_res = Binder::BindAlterColumnUsingExpr(
      cur, col_idx, new_type, act.using_expr.get(), *catalog);
  if (!conv_expr_res.ok()) {
    return conv_expr_res.status();
  }

  // Build candidate updated schema and revalidate column `DEFAULT` and all
  // table `CHECK` constraints against the new column type.
  TableCatalogEntry updated = cur;
  updated.columns[col_idx].type = new_type;

  if (updated.columns[col_idx].default_expr_sql.has_value()) {
    auto def_ast = Parser::ParseExpr(*updated.columns[col_idx].default_expr_sql);
    if (!def_ast.ok()) {
      return def_ast.status();
    }
    auto def_bind =
        Binder::BindColumnDefaultExpr(*def_ast.value(), new_type, *catalog);
    if (!def_bind.ok()) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "default for column \"{}\" cannot be cast automatically to type {}",
          old_col.name, new_type.Name());
    }
  }

  auto bound_checks_res = BindAllTableChecks(updated, *catalog);
  if (!bound_checks_res.ok()) {
    return bound_checks_res.status();
  }

  // Guard post-snapshot committed writes on target table and any FK-linked
  // tables that will be scanned for referential integrity verification.
  if (Status st = GuardPostSnapshotWrites(*catalog, cur.table_id, *txn,
                                          "ALTER COLUMN TYPE");
      !st.ok()) {
    return st;
  }
  for (const auto& [child_tbl, fk] : incoming_fks_touching_col) {
    (void)fk;
    if (child_tbl->table_id != cur.table_id) {
      if (Status st = GuardPostSnapshotWrites(*catalog, child_tbl->table_id,
                                              *txn, "ALTER COLUMN TYPE");
          !st.ok()) {
        return st;
      }
    }
  }
  for (const ForeignKeyConstraintDef& fk : cur.foreign_keys) {
    if (fk.ref_table_id == cur.table_id) {
      continue;
    }
    if (std::find(fk.col_ids.begin(), fk.col_ids.end(), col_id) !=
        fk.col_ids.end()) {
      if (Status st = GuardPostSnapshotWrites(*catalog, fk.ref_table_id, *txn,
                                              "ALTER COLUMN TYPE");
          !st.ok()) {
        return st;
      }
    }
  }

  std::vector<LogicalType> old_full_types;
  std::vector<uint32_t> old_full_indices;
  std::vector<LogicalType> old_user_types;
  BuildTableTypes(cur, &old_full_types, &old_full_indices, &old_user_types);

  std::vector<LogicalType> new_full_types;
  std::vector<uint32_t> new_full_indices;
  std::vector<LogicalType> new_user_types;
  BuildTableTypes(updated, &new_full_types, &new_full_indices, &new_user_types);

  auto old_rows_res = ReadAllLiveRows(cur, *txn);
  if (!old_rows_res.ok()) {
    return old_rows_res.status();
  }

  std::vector<std::vector<Value>> new_rows;
  new_rows.reserve(old_rows_res.value().size());

  const bool col_not_null = !updated.columns[col_idx].nullable;
  for (const LiveRowSnapshot& old_row : old_rows_res.value()) {
    auto new_val_res = EvalSingleRowExpr(
        *conv_expr_res.value(), old_user_types,
        std::span<const Value>(old_row.values.data(), old_user_types.size()),
        exec_ctx);
    if (!new_val_res.ok()) {
      return new_val_res.status();
    }

    if (col_not_null && new_val_res.value().IsNull()) {
      return Status::Errorf(
          SqlState::NOT_NULL_VIOLATION,
          "column \"{}\" of relation \"{}\" contains null values", old_col.name,
          cur.table_name);
    }

    std::vector<Value> row = old_row.values;
    row[col_idx] = std::move(new_val_res).value();

    if (Status st = ValidateRowChecks(
            updated, bound_checks_res.value(), new_user_types,
            std::span<const Value>(row.data(), new_user_types.size()), exec_ctx);
        !st.ok()) {
      return st;
    }

    new_rows.push_back(std::move(row));
  }

  // Sync owned identity sequence data type (`INT4 <-> INT8`) if applicable.
  if (old_col.identity != IdentityKind::NONE && old_col.identity_seq_id != 0 &&
      old_col.type != new_type) {
    auto seq_res = catalog->GetSequenceById(old_col.identity_seq_id);
    if (!seq_res.ok()) {
      return seq_res.status();
    }
    AlterSequenceRequest sreq;
    sreq.schema_name = seq_res.value().schema_name;
    sreq.seq_name = seq_res.value().seq_name;
    sreq.data_type = new_type;
    if (Status st = catalog->AlterSequenceInTxn(sreq, txn->txn_id(), sp_depth);
        !st.ok()) {
      return st;
    }
  }

  if (Status st = CommitRewrittenTableAndIndexes(
          cur, std::move(updated), old_rows_res.value(), new_rows, catalog, txn,
          sp_depth);
      !st.ok()) {
    return st;
  }

  // Revalidate outgoing FKs referencing `col_id` and incoming child FKs
  // referencing `col_id` against the freshly rewritten table & indexes.
  auto refreshed_res = catalog->GetTableById(cur.table_id);
  if (!refreshed_res.ok()) {
    return refreshed_res.status();
  }
  const TableCatalogEntry& tbl_now = *refreshed_res.value();

  for (const ForeignKeyConstraintDef& fk : tbl_now.foreign_keys) {
    if (std::find(fk.col_ids.begin(), fk.col_ids.end(), col_id) ==
        fk.col_ids.end()) {
      continue;
    }
    const TableCatalogEntry* parent_ptr = &tbl_now;
    std::shared_ptr<const TableCatalogEntry> parent_holder;
    if (fk.ref_table_id != tbl_now.table_id) {
      auto p_res = catalog->GetTableById(fk.ref_table_id);
      if (!p_res.ok()) {
        return p_res.status();
      }
      parent_holder = std::move(p_res).value();
      parent_ptr = parent_holder.get();
    }
    for (const std::vector<Value>& row : new_rows) {
      if (Status st = VerifyChildRowMatchesParentFk(tbl_now, fk, *parent_ptr,
                                                    row, *txn, exec_ctx);
          !st.ok()) {
        return st;
      }
    }
  }

  for (const auto& [child_tbl_old, fk] : incoming_fks_touching_col) {
    if (child_tbl_old->table_id == tbl_now.table_id) {
      // Self-FK already checked above (and rows live in `new_rows`).
      for (const std::vector<Value>& row : new_rows) {
        if (Status st = VerifyChildRowMatchesParentFk(tbl_now, fk, tbl_now, row,
                                                      *txn, exec_ctx);
            !st.ok()) {
          return st;
        }
      }
      continue;
    }
    auto child_now_res = catalog->GetTableById(child_tbl_old->table_id);
    if (!child_now_res.ok()) {
      return child_now_res.status();
    }
    auto child_rows_res = ReadAllLiveRows(*child_now_res.value(), *txn);
    if (!child_rows_res.ok()) {
      return child_rows_res.status();
    }
    for (const LiveRowSnapshot& crow : child_rows_res.value()) {
      if (Status st = VerifyChildRowMatchesParentFk(
              *child_now_res.value(), fk, tbl_now, crow.values, *txn, exec_ctx);
          !st.ok()) {
        return st;
      }
    }
  }

  return Status::Ok();
}

}  // namespace

// =============================================================================
// Session::ExecuteAlterTableTxn
// =============================================================================

Result<QueryResult> Session::ExecuteAlterTableTxn(
    const ast::AlterTableStmt& stmt, Transaction* txn,
    const ExecContext* exec_ctx) {
  Catalog* catalog = db_->catalog();
  if (stmt.schema_name == "pg_catalog") {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot alter system catalog relation in schema \"pg_catalog\"");
  }

  auto rel_res = catalog->ResolveRelation(stmt.schema_name, stmt.table_name);
  if (!rel_res.ok()) {
    if (stmt.if_exists &&
        rel_res.status().sql_state() == SqlState::INVALID_SCHEMA_NAME) {
      return QueryResult{.command_tag = "ALTER TABLE"};
    }
    return rel_res.status();
  }

  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::VIEW ||
      rel.kind == ResolvedRelationKind::SEQUENCE ||
      rel.kind == ResolvedRelationKind::VIRTUAL_PG_CATALOG) {
    return Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                          "\"{}\" is not a table", stmt.table_name);
  }
  if (rel.kind == ResolvedRelationKind::NONE || rel.table == nullptr) {
    if (stmt.if_exists) {
      return QueryResult{.command_tag = "ALTER TABLE"};
    }
    return Status::Errorf(
        SqlState::UNDEFINED_TABLE, "relation \"{}\" does not exist",
        stmt.schema_name.empty() ? stmt.table_name
                                 : (stmt.schema_name + "." + stmt.table_name));
  }

  const std::shared_ptr<const TableCatalogEntry>& initial_tbl = rel.table;

  if (Status st = Catalog::CheckTableSnapshotCompatible(*initial_tbl, *txn);
      !st.ok()) {
    return st;
  }

  ExecContext effective_ctx = session_detail::BuildEffectiveExecContext(
      exec_ctx, activity_.get(),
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
      gucs_.effective.enable_spill_compression);
  effective_ctx.txn = txn;
  effective_ctx.catalog = catalog;

  const uint32_t target_tid = initial_tbl->table_id;
  std::string current_table_name = initial_tbl->table_name;
  const size_t sp_depth = txn->savepoint_depth();

  for (const ast::AlterTableAction& act : stmt.actions) {
    if (Status st = effective_ctx.CheckCancelled(); !st.ok()) {
      return st;
    }

    // Re-fetch the latest staged `TableCatalogEntry` from the overlay before
    // each action so multi-action `ALTER TABLE` chains observe earlier steps.
    auto cur_res = catalog->GetTableById(target_tid);
    if (!cur_res.ok()) {
      return cur_res.status();
    }
    const TableCatalogEntry& cur = *cur_res.value();

    Status act_st = Status::Ok();
    switch (act.kind) {
      case ast::AlterTableActionKind::RENAME_TABLE:
        act_st = HandleRenameTable(cur, act, catalog, txn, sp_depth,
                                   &current_table_name);
        break;

      case ast::AlterTableActionKind::RENAME_COLUMN:
        act_st = HandleRenameColumn(cur, act, catalog, txn, sp_depth);
        break;

      case ast::AlterTableActionKind::SET_DEFAULT:
      case ast::AlterTableActionKind::DROP_DEFAULT:
        act_st = HandleSetOrDropDefault(cur, act, catalog, txn, sp_depth);
        break;

      case ast::AlterTableActionKind::SET_NOT_NULL:
      case ast::AlterTableActionKind::DROP_NOT_NULL:
        act_st = HandleSetOrDropNotNull(cur, act, catalog, txn, sp_depth);
        break;

      case ast::AlterTableActionKind::ADD_CHECK:
        act_st = HandleAddCheck(cur, act, catalog, txn, sp_depth, &effective_ctx);
        break;

      case ast::AlterTableActionKind::ADD_UNIQUE:
        act_st = HandleAddUnique(cur, act, catalog, txn, sp_depth);
        break;

      case ast::AlterTableActionKind::ADD_FOREIGN_KEY:
        act_st =
            HandleAddForeignKey(cur, act, catalog, txn, sp_depth, &effective_ctx);
        break;

      case ast::AlterTableActionKind::ADD_PRIMARY_KEY:
        act_st = HandleAddPrimaryKey(cur, act, catalog, txn, sp_depth);
        break;

      case ast::AlterTableActionKind::DROP_CONSTRAINT:
        act_st = HandleDropConstraint(cur, act, catalog, txn, sp_depth);
        break;

      case ast::AlterTableActionKind::ADD_COLUMN:
        act_st =
            HandleAddColumn(cur, act, catalog, txn, sp_depth, &effective_ctx);
        break;

      case ast::AlterTableActionKind::DROP_COLUMN:
        act_st = HandleDropColumn(cur, act, catalog, txn, sp_depth);
        break;

      case ast::AlterTableActionKind::ALTER_COLUMN_TYPE:
        act_st = HandleAlterColumnType(cur, act, catalog, txn, sp_depth,
                                       &effective_ctx);
        break;
    }

    if (!act_st.ok()) {
      return act_st;
    }
  }

  return QueryResult{.command_tag = "ALTER TABLE"};
}

}  // namespace rocksql
