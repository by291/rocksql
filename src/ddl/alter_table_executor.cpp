// =============================================================================
// ddl/alter_table_executor.cpp — Transactional `ALTER TABLE` Execution Engine
// =============================================================================
//
// Implements `ddl::ExecuteAlterTableStatement`, supporting PostgreSQL-compatible
// single- and multi-action `ALTER TABLE` statements inside the unified
// transactional DDL pipeline (`TxnCatalogOverlay` + `TxnWriteBuffer`) with
// zero `server/` and zero wire-protocol dependencies:
//
//   Metadata-only actions (zero `cf_data` row writes):
//     - `RENAME TO <new_name>` (freezes explicit PK name `t_pkey` into
//       `pk_constraint_name`, matching PostgreSQL)
//     - `RENAME COLUMN <old> TO <new>` (rewrites `CHECK` AST SQL strings)
//     - `SET DEFAULT <expr>` / `DROP DEFAULT` (never touches `missing_default_value`)
//     - `SET NOT NULL` (O(1)-RAM streaming scan -> `23502`) / `DROP NOT NULL`
//     - `ADD CONSTRAINT ... CHECK (...)` (O(1)-RAM streaming scan -> `23514`)
//     - `ADD CONSTRAINT ... UNIQUE (...)` (streaming index-only backfill -> `23505`)
//     - `ADD CONSTRAINT ... FOREIGN KEY (...)` (O(1)-RAM streaming scan -> `23503`)
//     - `DROP CONSTRAINT` for CHECK / FK / UNIQUE
//     - O(1) `ADD COLUMN` (NULL, constant, or STABLE default, non-PK,
//       `schema_version < UINT16_MAX`): appends `SchemaVersionEntry` to
//       `schema_history`, persists `missing_default_value`, zero `cf_data` writes
//     - O(1) `DROP COLUMN` (non-PK, `schema_version < UINT16_MAX`): appends
//       `SchemaVersionEntry`, enqueues ONLY dropped-column indexes in `gc_drop`,
//       decrements `col_idx` on surviving indexes without rebuilding them
//
//   Bounded, cooperatively cancellable streaming rewrites (zero `ReadAllLiveRows`):
//     - `StreamRewriteNonPkTable` (1-pass `ScanPrefix` -> `BufferPut` +
//       `HasPendingStatementWrite`): non-PK `ALTER COLUMN TYPE`, volatile /
//       `SERIAL` / `IDENTITY` `ADD COLUMN`, or `UINT16_MAX` wrap-around rewrite
//     - `StreamRewritePkChangingTable` (2-stage with `RootMemoryPool`-tracked
//       RAII `SpillableRowStream` + `HasPendingStatementWrite` `23505` checks):
//       `ADD PRIMARY KEY`, `DROP PRIMARY KEY`, `DROP COLUMN <pk> CASCADE`,
//       `ADD COLUMN ... PRIMARY KEY`, or `ALTER COLUMN <pk> TYPE`
//
//   All streaming loops check `ExecContext::CheckCancelled()` every
//   `ddl::kDdlCancelCheckStride` (256) rows and wrap inside `kInternalSp`
//   (explicit txn) or implicit autocommit txn for atomic rollback on error.
// =============================================================================

#include "ddl/alter_table_executor.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>

#include "common/base/binary_codec.hpp"
#include "runtime/resource/spill_engine.hpp"
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "binder/bound_expr_visitor.hpp"
#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "catalog/table_row_codec.hpp"
#include "columnar/columnar_manager.hpp"
#include "runtime/observability/logging.hpp"
#include "runtime/resource/memory_pool.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"
#include "runtime/vector/data_chunk.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "execution/spill_telemetry.hpp"
#include "runtime/vector/vector.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/physical_expr_lowering.hpp"
#include "parser/ast.hpp"
#include "parser/ast_visitor.hpp"
#include "parser/parser.hpp"
#include "planner/physical_expr.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"
#include "txn/txn_manager.hpp"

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
bool RelationNameExists(const CatalogView& catalog, std::string_view schema,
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
                         const CatalogView& catalog, std::string_view schema) {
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
  if (expr.kind == ast::ExprKind::SUBQUERY) {
    return false;
  }

  if (expr.kind == ast::ExprKind::COLUMN_REF) {
    const auto& ref = static_cast<const ast::ColumnRefExpr&>(expr);
    if (ref.parts.size() == 1) {
      return ref.parts[0] == col_name;
    }
    if (ref.parts.size() == 2) {
      // Either `table.col` or composite `col.field`.
      return (ref.parts[0] == table_name && ref.parts[1] == col_name) ||
             (ref.parts[0] == col_name);
    }
    if (ref.parts.size() == 3 || ref.parts.size() == 4) {
      // `schema.table.col[.field]`, `table.col.f1[.f2]`, or `col.f1.f2[.f3]`.
      return (ref.parts[1] == table_name && ref.parts[2] == col_name) ||
             (ref.parts[0] == table_name && ref.parts[1] == col_name) ||
             (ref.parts[0] == col_name);
    }
    if (ref.column_name != col_name) {
      return false;
    }
    return ref.table_name.empty() || ref.table_name == table_name;
  }

  bool found = false;
  ast::ForEachChildExpr(expr, [&](const ast::Expr* child) -> bool {
    if (ExprReferencesColumn(*child, table_name, col_name)) {
      found = true;
      return false;
    }
    return true;
  });
  return found;
}

// Rewrites every reference to `old_col` inside `expr` in place to `new_col`
// (used by `ALTER TABLE RENAME COLUMN` to keep persisted `CHECK` expressions
// valid and parseable).
void RenameColumnInExpr(ast::Expr* expr, std::string_view table_name,
                        std::string_view old_col, std::string_view new_col) {
  if (expr == nullptr || expr->kind == ast::ExprKind::SUBQUERY) {
    return;
  }

  if (expr->kind == ast::ExprKind::COLUMN_REF) {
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
      } else if (ref.parts.size() == 3 || ref.parts.size() == 4) {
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

  ast::ForEachChildExpr(*expr, [&](ast::Expr* child) {
    RenameColumnInExpr(child, table_name, old_col, new_col);
  });
}

// Rewrites table-qualified column references (`old_tbl.col` or
// `schema.old_tbl.col`) inside `expr` to `new_tbl.col` when a table is renamed
// via `ALTER TABLE old_tbl RENAME TO new_tbl`.
void RenameTableInExpr(ast::Expr* expr, std::string_view schema_name,
                       std::string_view old_tbl, std::string_view new_tbl) {
  if (expr == nullptr || expr->kind == ast::ExprKind::SUBQUERY) {
    return;
  }

  if (expr->kind == ast::ExprKind::COLUMN_REF) {
    auto& ref = static_cast<ast::ColumnRefExpr&>(*expr);
    if (!ref.parts.empty()) {
      bool changed = false;
      if (ref.parts.size() == 2 && ref.parts[0] == old_tbl) {
        ref.parts[0] = std::string(new_tbl);
        changed = true;
      } else if (ref.parts.size() == 3 || ref.parts.size() == 4) {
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

  ast::ForEachChildExpr(*expr, [&](ast::Expr* child) {
    RenameTableInExpr(child, schema_name, old_tbl, new_tbl);
  });
}

// =============================================================================
// 1-Row Expression Evaluation, CHECK Validation & Lossless FK Probing
// =============================================================================

// Evaluates a physical expression against a single row (or empty schema for
// column-free `DEFAULT` expressions).
Result<Value> EvalSingleRowExpr(const PhysicalExpr& expr,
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

// Parses, binds, and lowers all persisted `CHECK` constraints on `tbl` against
// its current user columns once up front so row-streaming validation avoids
// per-row lowering allocations.
Result<std::vector<std::unique_ptr<PhysicalExpr>>> BindAllTableChecks(
    const TableCatalogEntry& tbl, const CatalogView& catalog) {
  std::vector<std::unique_ptr<PhysicalExpr>> checks;
  checks.reserve(tbl.check_constraints.size());

  for (const CheckConstraintDef& chk : tbl.check_constraints) {
    auto ast_res = Parser::ParseExpr(chk.expr_sql);
    if (!ast_res.ok()) {
      return ast_res.status();
    }
    auto expr_res = Binder::BindTableCheckExpr(tbl, *ast_res.value(), catalog);
    if (!expr_res.ok()) {
      return expr_res.status();
    }
    auto phys_res = LowerSimpleBoundExprToPhysical(*expr_res.value());
    if (!phys_res.ok()) {
      return phys_res.status();
    }
    checks.push_back(std::move(phys_res).value());
  }

  return checks;
}

// Enforces all pre-lowered `CHECK` constraints on a single user row (`NULL`
// passes per SQL three-valued logic; `false` raises `23514 CHECK_VIOLATION`).
Status ValidateRowChecks(
    const TableCatalogEntry& tbl,
    const std::vector<std::unique_ptr<PhysicalExpr>>& checks,
    std::span<const LogicalType> user_types, std::span<const Value> row_vals,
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
  PhysicalCastExpr to_target(std::make_unique<PhysicalConstantExpr>(src_val),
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
  std::unique_ptr<PhysicalExpr> lhs =
      std::make_unique<PhysicalConstantExpr>(src_val);
  if (src_val.Type() != sup) {
    lhs = std::make_unique<PhysicalCastExpr>(std::move(lhs), sup);
  }
  std::unique_ptr<PhysicalExpr> rhs =
      std::make_unique<PhysicalConstantExpr>(converted);
  if (converted.Type() != sup) {
    rhs = std::make_unique<PhysicalCastExpr>(std::move(rhs), sup);
  }

  PhysicalBinaryExpr eq_expr(BinaryOp::EQ, LogicalType{TypeId::BOOLEAN},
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
      const uint32_t psid =
          parent.effective_storage_id_for_read_ts(txn.read_ts());
      txn.RecordStorageTableMapping(psid, parent.table_id);
      const std::string pk_key =
          KeyCodec::EncodeTableLogicalKey(psid, pk_probe);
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

    const uint32_t psid =
        parent.effective_storage_id_for_read_ts(txn.read_ts());
    txn.RecordStorageTableMapping(psid, parent.table_id);
    bool has_null = false;
    const std::string idx_key = KeyCodec::EncodeUniqueIndexKey(
        psid, idx.index_id, idx_vals, is_desc, /*pk_vals=*/{}, &has_null);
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
  RSQL_LOG_EVERY_N_MS(AUDIT, WARN, 5000,
                      "alter_table_fk_verify_full_scan_fallback",
                      KV("child_table", child.table_name),
                      KV("parent_table", parent.table_name),
                      KV("fk", fk.name));

  std::vector<LogicalType> p_full_types;
  std::vector<uint32_t> p_full_indices;
  std::vector<LogicalType> p_user_types;
  BuildTableTypes(parent, &p_full_types, &p_full_indices, &p_user_types);

  const uint32_t psid = parent.effective_storage_id_for_read_ts(txn.read_ts());
  txn.RecordStorageTableMapping(psid, parent.table_id);
  auto p_iter =
      txn.ScanPrefix(KeyCodec::EncodeTablePrefix(psid), kOlapScanReadOptions);
  if (!p_iter) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ALTER TABLE FK check failed to open parent iterator");
  }
  for (; p_iter->Valid(); p_iter->Next()) {
    auto dec =
        DecodeTableRow(parent, p_iter->Value(), p_full_types, p_full_indices);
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
// Schema-Evolution & Expression Purity Helpers
// =============================================================================

// Returns `true` iff `expr` invokes a `VOLATILE` scalar function (e.g.
// `nextval()`, `random()`, `pg_sleep()`) or contains a nested subquery.
// `IMMUTABLE` and `STABLE` expressions (such as `CURRENT_TIMESTAMP` / `NOW()`)
// return `false` so O(1) `ADD COLUMN` evaluates them once at DDL time.
bool ContainsVolatileExpr(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }

  return AnyBoundExpr(*expr, [](const BoundExpr& node) -> bool {
    if (node.kind == BoundExprKind::SCALAR_FUNC) {
      const auto& sf = static_cast<const BoundScalarFuncExpr&>(node);
      return sf.func == nullptr ||
             sf.func->volatility == FunctionVolatility::VOLATILE;
    }
    return node.kind == BoundExprKind::SUBQUERY;
  });
}

// Returns `true` iff every column reference in `expr` refers strictly to
// `target_col_idx` (or `expr` references zero columns), allowing an O(1)
// single-evaluation check on `fill_val` during metadata-only `ADD COLUMN`.
bool CheckExprReferencesOnlyColumn(const BoundExpr* expr,
                                   uint32_t target_col_idx) noexcept {
  if (expr == nullptr) {
    return true;
  }

  return !AnyBoundExpr(*expr, [target_col_idx](const BoundExpr& node) -> bool {
    if (node.kind == BoundExprKind::COLUMN_REF) {
      const auto& cref = static_cast<const BoundColumnRefExpr&>(node);
      return cref.col_idx != target_col_idx;
    }
    return node.kind == BoundExprKind::OUTER_COLUMN_REF ||
           node.kind == BoundExprKind::SUBQUERY;
  });
}

// Computes the next `schema_version` for a full-table rewrite that overwrites
// every live row in `cf_data`, wrapping `UINT16_MAX -> 1` cleanly.
[[nodiscard]] constexpr uint16_t NextRewriteSchemaVersion(
    uint16_t old_version) noexcept {
  return (old_version == std::numeric_limits<uint16_t>::max())
             ? uint16_t{1}
             : static_cast<uint16_t>(old_version + 1u);
}

// Records `cur`'s full physical `col_id` layout (including hidden `_rowid` on
// keyless tables) into `updated->schema_history`, advances `schema_version` by
// 1, and refreshes `updated->evolution_layouts`.
void AppendCurrentVersionToHistory(const TableCatalogEntry& cur,
                                   TableCatalogEntry* updated) {
  bool already_recorded = false;
  for (const SchemaVersionEntry& entry : updated->schema_history) {
    if (entry.schema_version == cur.schema_version) {
      already_recorded = true;
      break;
    }
  }

  if (!already_recorded) {
    SchemaVersionEntry hist;
    hist.schema_version = cur.schema_version;
    hist.physical_col_ids.reserve(cur.columns.size());
    for (const ColumnDef& col : cur.columns) {
      hist.physical_col_ids.push_back(col.col_id);
    }
    updated->schema_history.push_back(std::move(hist));
  }

  updated->schema_version = static_cast<uint16_t>(cur.schema_version + 1u);
  updated->RefreshEvolutionLayouts();
}

// Populates `flags` for any newly added `CHECK`, `FOREIGN KEY`, or `NOT NULL`
// constraints introduced between `old_tbl` and `new_tbl` so commit timestamps
// are stamped atomically alongside `min_compatible_read_ts`.
void PopulateNewConstraintFlags(const TableCatalogEntry& old_tbl,
                                TableCatalogEntry* new_tbl,
                                TableOverlayMutationFlags* flags) {
  std::unordered_set<std::string> old_checks;
  old_checks.reserve(old_tbl.check_constraints.size());
  for (const CheckConstraintDef& chk : old_tbl.check_constraints) {
    old_checks.insert(chk.name);
  }
  for (CheckConstraintDef& chk : new_tbl->check_constraints) {
    if (!old_checks.contains(chk.name)) {
      chk.created_commit_ts = 0;
      flags->newly_added_check_names.push_back(chk.name);
    }
  }

  std::unordered_set<uint32_t> old_fks;
  old_fks.reserve(old_tbl.foreign_keys.size());
  for (const ForeignKeyConstraintDef& fk : old_tbl.foreign_keys) {
    old_fks.insert(fk.fk_id);
  }
  for (ForeignKeyConstraintDef& fk : new_tbl->foreign_keys) {
    if (!old_fks.contains(fk.fk_id)) {
      fk.created_commit_ts = 0;
      flags->newly_added_fk_ids.push_back(fk.fk_id);
    }
  }

  for (ColumnDef& col : new_tbl->columns) {
    if (col.nullable) {
      continue;
    }
    auto old_idx = old_tbl.FindColumnIndexById(col.col_id);
    if (!old_idx.has_value() || old_tbl.columns[*old_idx].nullable) {
      col.not_null_commit_ts = 0;
      flags->newly_set_not_null_col_ids.push_back(col.col_id);
    }
  }
}

// =============================================================================
// Bounded, Cancellable Streaming Validation & Spill-Backed Rewrite Engine
// =============================================================================

// O(1) check returning `true` iff `tbl` has at least one live row visible in
// `txn` (opens one prefix seek and closes immediately).
Result<bool> HasAnyLiveRow(const TableCatalogEntry& tbl,
                           const Transaction& txn) {
  const uint32_t sid = tbl.effective_storage_id_for_read_ts(txn.read_ts());
  txn.RecordStorageTableMapping(sid, tbl.table_id);
  auto iter =
      txn.ScanPrefix(KeyCodec::EncodeTablePrefix(sid), kOlapScanReadOptions);
  if (!iter) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ALTER TABLE failed to open table existence iterator");
  }
  const bool found = iter->Valid();
  if (!iter->status().ok()) {
    return iter->status();
  }
  return found;
}

// Read-only O(1)-RAM streaming validation over all live rows of `tbl`,
// decoding via `DecodeTableRow` (evolution-aware) and checking cancellation
// every `ddl::kDdlCancelCheckStride` (256) rows.
Status StreamValidateTableRows(
    const TableCatalogEntry& tbl, const Transaction& txn,
    const ExecContext* exec_ctx,
    const std::function<Status(std::span<const Value>)>& validator) {
  std::vector<LogicalType> full_types;
  std::vector<uint32_t> full_indices;
  std::vector<LogicalType> user_types;
  BuildTableTypes(tbl, &full_types, &full_indices, &user_types);

  const uint32_t sid = tbl.effective_storage_id_for_read_ts(txn.read_ts());
  txn.RecordStorageTableMapping(sid, tbl.table_id);
  auto iter =
      txn.ScanPrefix(KeyCodec::EncodeTablePrefix(sid), kOlapScanReadOptions);
  if (!iter) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "ALTER TABLE failed to open validation scan iterator");
  }

  uint64_t rows_scanned = 0;
  for (; iter->Valid(); iter->Next()) {
    if (exec_ctx != nullptr &&
        (rows_scanned++ % ddl::kDdlCancelCheckStride) == 0) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    auto dec = DecodeTableRow(tbl, iter->Value(), full_types, full_indices);
    if (!dec.ok()) {
      return dec.status();
    }
    if (Status st = validator(dec.value()); !st.ok()) {
      return st;
    }
  }

  if (!iter->status().ok()) {
    return iter->status();
  }
  return Status::Ok();
}

// RAII bounded, spill-backed stream of `(new_pk_key, new_encoded_row)` pairs
// used between Stage 1 (tombstone old keys) and Stage 2 (insert new keys) of
// `StreamRewritePkChangingTable`.
//
// Memory & Disk Guarantees:
//   - Tracks in-memory pairs strictly against `RootMemoryPool` + `work_mem_bytes`.
//   - On hitting budget, spills seamlessly to a unique temp file under
//     `spill_dir` (framing each record as `[u32 pk_len][pk][u32 row_len][row]`)
//     and releases all buffered RAM immediately.
//   - Unlinks and closes any spill file unconditionally in `~SpillableRowStream()`
//     and releases all tracked bytes BEFORE `tracker_` destroys.
class SpillableRowStream {
 public:
  explicit SpillableRowStream(const ExecContext* exec_ctx) noexcept
      : tracker_(MakeOperatorPool(
            exec_ctx,
            (exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes
                                  : kDefaultWorkMemBytes,
            ((exec_ctx != nullptr) ? exec_ctx->config.work_mem_bytes
                                   : kDefaultWorkMemBytes) > 0)),
        spill_scratch_pool_(MakeOperatorPool(exec_ctx, /*work_mem_bytes=*/0,
                                             /*is_spillable=*/false)),
        spill_dir_((exec_ctx != nullptr) ? exec_ctx->config.spill_dir
                                         : std::string{}),
        codec_((exec_ctx != nullptr) ? exec_ctx->config.spill_compression
                                     : SpillCompressionCodec::LZ4),
        spill_engine_(SpillEngineForExec(exec_ctx)) {}

  ~SpillableRowStream() noexcept { Cleanup(); }

  SpillableRowStream(const SpillableRowStream&) = delete;
  SpillableRowStream& operator=(const SpillableRowStream&) = delete;
  SpillableRowStream(SpillableRowStream&&) = delete;
  SpillableRowStream& operator=(SpillableRowStream&&) = delete;

  [[nodiscard]] Status Append(std::string pk_key, std::string encoded_row) {
    if (spilled_) {
      return WriteRecordToStream(pk_key, encoded_row);
    }

    const uint64_t entry_bytes =
        static_cast<uint64_t>(sizeof(std::pair<std::string, std::string>)) +
        pk_key.size() + encoded_row.size() + 32u;

    if (!tracker_.TryReserve(entry_bytes)) {
      if (Status st = SpillToDisk(); !st.ok()) {
        return st;
      }
      return WriteRecordToStream(pk_key, encoded_row);
    }

    mem_rows_.emplace_back(std::move(pk_key), std::move(encoded_row));
    mem_bytes_ += entry_bytes;
    return Status::Ok();
  }

  [[nodiscard]] Status RewindForRead() {
    read_idx_ = 0;
    if (!spilled_) {
      return Status::Ok();
    }

    reader_ = stream_.NewReader();
    return reader_.status();
  }

  // Reads the next `(pk_key, encoded_row)` pair; returns `false` at EOF.
  [[nodiscard]] Result<bool> Next(std::string* out_pk_key,
                                  std::string* out_encoded_row) {
    if (!spilled_) {
      if (read_idx_ >= mem_rows_.size()) {
        return false;
      }
      *out_pk_key = std::move(mem_rows_[read_idx_].first);
      *out_encoded_row = std::move(mem_rows_[read_idx_].second);
      ++read_idx_;
      return true;
    }

    if (!reader_.status().ok()) {
      return reader_.status();
    }
    if (!reader_.Valid()) {
      return false;
    }

    const std::string_view rec = reader_.Payload();
    if (rec.size() < 4u) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ALTER TABLE spill record truncated before pk_len");
    }

    const uint32_t pk_len =
        binary_codec::DecodeU32Le(reinterpret_cast<const uint8_t*>(rec.data()));
    if (static_cast<size_t>(pk_len) > rec.size() - 4u) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ALTER TABLE spill record truncated inside pk_key");
    }

    out_pk_key->assign(rec.data() + 4u, pk_len);
    out_encoded_row->assign(rec.data() + 4u + pk_len,
                            rec.size() - 4u - pk_len);
    reader_.Next();
    if (!reader_.status().ok()) {
      return reader_.status();
    }
    return true;
  }

  [[nodiscard]] bool spilled() const noexcept { return spilled_; }

 private:
  Status SpillToDisk() {
    std::string dir = spill_dir_.empty()
                          ? std::filesystem::temp_directory_path().string()
                          : spill_dir_;
    stream_.Configure(std::move(dir), "alter_pk_rewrite", codec_, spill_engine_,
                      &spill_scratch_pool_);
    spilled_ = true;

    RSQL_LOG(AUDIT, WARN, "alter_table_pk_rewrite_spilled",
             KV("mem_rows", mem_rows_.size()), KV("mem_bytes", mem_bytes_));

    for (const auto& [pk, row] : mem_rows_) {
      if (Status st = WriteRecordToStream(pk, row); !st.ok()) {
        return st;
      }
    }

    if (Status st = stream_.Flush(); !st.ok()) {
      return st;
    }

    mem_rows_.clear();
    mem_rows_.shrink_to_fit();
    if (mem_bytes_ > 0) {
      tracker_.Release(mem_bytes_);
      mem_bytes_ = 0;
    }
    tracker_.RecordSpill(stream_.TotalUncompressedBytes(),
                         stream_.TotalDiskBytes(), /*runs=*/1);
    return Status::Ok();
  }

  Status WriteRecordToStream(std::string_view pk, std::string_view row) {
    // Pack `[pk_len: u32 LE][pk_bytes][row_bytes]` into one framed
    // `SpillStream` record so both keys and rows inherit LZ4/Zstd framing.
    record_scratch_.clear();
    record_scratch_.resize(4u + pk.size() + row.size());
    binary_codec::EncodeU32Le(
        static_cast<uint32_t>(pk.size()),
        reinterpret_cast<uint8_t*>(record_scratch_.data()));
    if (!pk.empty()) {
      std::memcpy(record_scratch_.data() + 4u, pk.data(), pk.size());
    }
    if (!row.empty()) {
      std::memcpy(record_scratch_.data() + 4u + pk.size(), row.data(),
                  row.size());
    }
    return stream_.AppendRecord(record_scratch_);
  }

  void Cleanup() noexcept {
    reader_ = SpillStream::Reader{};
    stream_.Reset();
    mem_rows_.clear();
    if (mem_bytes_ > 0) {
      tracker_.Release(mem_bytes_);
      mem_bytes_ = 0;
    }
  }

  // Declare `tracker_` and `spill_scratch_pool_` strictly BEFORE `mem_rows_`
  // and `stream_` so cleanup always runs while both pools are alive.
  OperatorMemoryPool tracker_;
  OperatorMemoryPool spill_scratch_pool_;
  std::string spill_dir_;
  SpillCompressionCodec codec_ = SpillCompressionCodec::LZ4;
  SpillEngine* spill_engine_ = nullptr;

  std::vector<std::pair<std::string, std::string>> mem_rows_;
  uint64_t mem_bytes_ = 0;
  size_t read_idx_ = 0;

  bool spilled_ = false;
  SpillStream stream_;
  SpillStream::Reader reader_;
  std::string record_scratch_;
};

// Prepares `new_tbl` and `flags` for a full-table streaming rewrite:
//   - Clears `schema_history` and every column's `missing_default_value`,
//     advancing `schema_version` (`UINT16_MAX` wraps cleanly to `1`).
//   - Detaches all old indexes (`replaced_or_dropped_index_ids`) and allocates
//     fresh monotonic `index_id`s for all indexes in `new_tbl`.
//   - Records newly added `CHECK`, `FOREIGN KEY`, and `NOT NULL` constraints.
Status PrepareFullRewriteCatalogAndFlags(const TableCatalogEntry& old_tbl,
                                         TableCatalogEntry* new_tbl,
                                         TableOverlayMutationFlags* flags,
                                         Catalog* catalog) {
  flags->row_layout_rewritten = true;
  flags->clear_stats = true;

  new_tbl->schema_version = NextRewriteSchemaVersion(old_tbl.schema_version);
  new_tbl->schema_history.clear();
  for (ColumnDef& col : new_tbl->columns) {
    col.missing_default_value.reset();
  }
  new_tbl->RefreshEvolutionLayouts();

  for (const IndexCatalogEntry& old_idx : old_tbl.indexes) {
    flags->replaced_or_dropped_index_ids.push_back(old_idx.index_id);
  }

  for (IndexCatalogEntry& idx : new_tbl->indexes) {
    auto new_iid_res = catalog->AllocateIndexId();
    if (!new_iid_res.ok()) {
      return new_iid_res.status();
    }
    idx.index_id = new_iid_res.value();
    idx.table_id = new_tbl->table_id;
    idx.schema_name = new_tbl->schema_name;
    idx.created_commit_ts = 0;
    flags->newly_created_index_ids.push_back(idx.index_id);
  }

  PopulateNewConstraintFlags(old_tbl, new_tbl, flags);

  // Rotate `replica_id` whenever a full-table rewrite mutates a table carrying
  // a columnar replica: `flags->row_layout_rewritten` suppresses `ChangeStream`
  // capture for the bulk rewrite so the ring never overflows, the retired
  // `old_rid` is staged into `DeferredDropQueue`, and post-commit builds a
  // fresh `.pax` replica from the rewritten committed table via
  // `ColumnarManager::OnReplicaCommitted`.
  if (old_tbl.columnar_replica.has_value() &&
      new_tbl->columnar_replica.has_value()) {
    const uint64_t old_rid = old_tbl.columnar_replica->replica_id;
    auto new_rid_res = catalog->AllocateColumnarReplicaId();
    if (!new_rid_res.ok()) {
      return new_rid_res.status();
    }
    if (old_rid != 0) {
      flags->retired_columnar_replica_ids.push_back(old_rid);
    }
    new_tbl->columnar_replica->replica_id = new_rid_res.value();
    new_tbl->columnar_replica->state = ColumnarReplicaState::READY;
  }

  return Status::Ok();
}

// Single-pass O(1)-RAM streaming rewrite used when PK logical key bytes do NOT
// change (non-PK `ALTER COLUMN TYPE`, volatile/`SERIAL`/`IDENTITY` `ADD COLUMN`,
// or `UINT16_MAX` non-PK wrap rewrite).
//
// `ScanPrefix` observes only the snapshot + prior committed statements, so
// overwriting each `old_pk_key` via `BufferPut(..., WriteIntent::UPDATE)` and
// writing new index keys into fresh `index_id`s completes in 1 streaming pass.
// Lightweight per-statement telemetry accumulated across all actions of a
// single `ALTER TABLE` statement for the final `ddl_alter_table` audit record.
struct AlterTableExecStats {
  bool full_rewrite = false;
  uint64_t rows_rewritten = 0;
  bool spilled = false;
};

Status StreamRewriteNonPkTable(
    const TableCatalogEntry& old_tbl, TableCatalogEntry new_tbl,
    const std::function<Result<std::vector<Value>>(std::span<const Value>)>&
        transform_row,
    Catalog* catalog, Transaction* txn, const ExecContext* exec_ctx,
    AlterTableExecStats* stats = nullptr) {
  TableOverlayMutationFlags flags;
  if (Status st =
          PrepareFullRewriteCatalogAndFlags(old_tbl, &new_tbl, &flags, catalog);
      !st.ok()) {
    return st;
  }

  std::vector<LogicalType> old_full_types;
  std::vector<uint32_t> old_full_indices;
  std::vector<LogicalType> old_user_types;
  BuildTableTypes(old_tbl, &old_full_types, &old_full_indices, &old_user_types);

  const uint32_t read_sid =
      old_tbl.effective_storage_id_for_read_ts(txn->read_ts());
  const uint32_t write_sid = new_tbl.effective_storage_id();
  // `ALTER TABLE` holds `ACCESS_EXCLUSIVE` MDL and already rejected post-
  // snapshot writes under RR/SER (while RC refreshed `read_ts` before DDL), so
  // `read_sid` and `write_sid` always match and `iter->LogicalKey()` writes
  // directly into `write_sid`'s physical keyspace.
  assert(read_sid == write_sid);
  txn->RecordStorageTableMapping(read_sid, old_tbl.table_id);
  txn->RecordStorageTableMapping(write_sid, new_tbl.table_id);

  uint64_t rows_rewritten = 0;
  {
    auto iter = txn->ScanPrefix(KeyCodec::EncodeTablePrefix(read_sid),
                                kOlapScanReadOptions);
    if (!iter) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "ALTER TABLE failed to open rewrite scan iterator");
    }

    std::vector<Value> pk_vals;

    for (; iter->Valid(); iter->Next()) {
      if (exec_ctx != nullptr &&
          (rows_rewritten % ddl::kDdlCancelCheckStride) == 0) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }
      ++rows_rewritten;

      auto dec =
          DecodeTableRow(old_tbl, iter->Value(), old_full_types, old_full_indices);
      if (!dec.ok()) {
        return dec.status();
      }

      auto new_row_res = transform_row(dec.value());
      if (!new_row_res.ok()) {
        return new_row_res.status();
      }
      const std::vector<Value>& new_row = new_row_res.value();

      std::string encoded_row =
          RowCodec::EncodeLiveRow(new_tbl.schema_version, new_row);
      if (Status st = txn->BufferPut(std::string(iter->LogicalKey()),
                                     std::move(encoded_row),
                                     WriteIntent::UPDATE_OR_DELETE);
          !st.ok()) {
        return st;
      }

      if (!new_tbl.indexes.empty()) {
        (void)detail::EncodePkFromRowValues(new_tbl, new_row, &pk_vals);
        for (const IndexCatalogEntry& idx : new_tbl.indexes) {
          detail::EncodedIndexRecord rec = detail::EncodeIndexRecordFromRow(
              write_sid, idx, new_row, pk_vals);
          if (rec.is_unique_non_null) {
            auto dup_res = txn->HasPendingStatementWrite(rec.key);
            if (!dup_res.ok()) {
              return dup_res.status();
            }
            if (dup_res.value()) {
              return Status::Errorf(
                  SqlState::UNIQUE_VIOLATION,
                  "could not create unique index \"{}\": duplicate key value",
                  idx.index_name);
            }
          }
          if (Status st = txn->BufferPut(rec.key, std::move(rec.val),
                                         WriteIntent::INSERT);
              !st.ok()) {
            return st;
          }
        }
      }
    }

    if (!iter->status().ok()) {
      return iter->status();
    }
  }  // Destroy `TxnIterator` strictly before `CommitStatement()`.

  if (Status st = catalog->StageTableMutationInTxn(
          txn, std::make_shared<const TableCatalogEntry>(std::move(new_tbl)),
          flags);
      !st.ok()) {
    return st;
  }

  if (Status st = txn->CommitStatement(); !st.ok()) {
    return st;
  }
  if (stats != nullptr) {
    stats->full_rewrite = true;
    stats->rows_rewritten += rows_rewritten;
  }
  return Status::Ok();
}

// Two-stage spill-backed streaming rewrite used when PK logical key bytes
// change (`ADD PRIMARY KEY`, `DROP PRIMARY KEY`, `DROP COLUMN <pk> CASCADE`,
// `ADD COLUMN ... PRIMARY KEY`, or `ALTER COLUMN <pk> TYPE`):
//   - Stage 1: Streams `old_tbl`, transforms rows, spools `(new_pk_key,
//     new_encoded_row)` to `SpillableRowStream`, tombstones every `old_pk_key`,
//     and calls `CommitStatement()` (inside `kInternalSp` / implicit txn).
//   - Stage 2: Rewinds `SpillableRowStream`, checks `HasPendingStatementWrite`
//     for duplicate PK (`23505`, immune to old-vs-new key swaps), writes new
//     base rows and fresh secondary/unique index entries (with `23505` checks),
//     stages `new_tbl`, and calls `CommitStatement()`.
Status StreamRewritePkChangingTable(
    const TableCatalogEntry& old_tbl, TableCatalogEntry new_tbl,
    const std::function<Result<std::vector<Value>>(std::span<const Value>)>&
        transform_row,
    Catalog* catalog, Transaction* txn, const ExecContext* exec_ctx,
    AlterTableExecStats* stats = nullptr) {
  TableOverlayMutationFlags flags;
  if (Status st =
          PrepareFullRewriteCatalogAndFlags(old_tbl, &new_tbl, &flags, catalog);
      !st.ok()) {
    return st;
  }

  std::vector<LogicalType> old_full_types;
  std::vector<uint32_t> old_full_indices;
  std::vector<LogicalType> old_user_types;
  BuildTableTypes(old_tbl, &old_full_types, &old_full_indices, &old_user_types);

  std::vector<LogicalType> new_full_types;
  std::vector<uint32_t> new_full_indices;
  std::vector<LogicalType> new_user_types;
  BuildTableTypes(new_tbl, &new_full_types, &new_full_indices, &new_user_types);

  SpillableRowStream row_stream(exec_ctx);

  const uint32_t read_sid =
      old_tbl.effective_storage_id_for_read_ts(txn->read_ts());
  const uint32_t write_sid = new_tbl.effective_storage_id();
  // `ALTER TABLE` holds `ACCESS_EXCLUSIVE` MDL and already rejected post-
  // snapshot writes under RR/SER (while RC refreshed `read_ts` before DDL), so
  // `read_sid` and `write_sid` always match and `iter->LogicalKey()` writes
  // directly into `write_sid`'s physical keyspace.
  assert(read_sid == write_sid);
  txn->RecordStorageTableMapping(read_sid, old_tbl.table_id);
  txn->RecordStorageTableMapping(write_sid, new_tbl.table_id);

  // --- Stage 1: Transform, spool new rows, and tombstone old PK keys ---
  {
    auto iter = txn->ScanPrefix(KeyCodec::EncodeTablePrefix(read_sid),
                                kOlapScanReadOptions);
    if (!iter) {
      return Status::Error(
          SqlState::INTERNAL_ERROR,
          "ALTER TABLE failed to open PK-rewrite scan iterator");
    }

    std::vector<Value> pk_vals;
    uint64_t rows_scanned = 0;

    for (; iter->Valid(); iter->Next()) {
      if (exec_ctx != nullptr &&
          (rows_scanned++ % ddl::kDdlCancelCheckStride) == 0) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      auto dec =
          DecodeTableRow(old_tbl, iter->Value(), old_full_types, old_full_indices);
      if (!dec.ok()) {
        return dec.status();
      }

      auto new_row_res = transform_row(dec.value());
      if (!new_row_res.ok()) {
        return new_row_res.status();
      }
      const std::vector<Value>& new_row = new_row_res.value();

      std::string new_pk_key =
          detail::EncodePkFromRowValues(new_tbl, new_row, &pk_vals);
      std::string new_encoded_row =
          RowCodec::EncodeLiveRow(new_tbl.schema_version, new_row);

      if (Status st =
              row_stream.Append(std::move(new_pk_key), std::move(new_encoded_row));
          !st.ok()) {
        return st;
      }

      if (Status st = txn->BufferDelete(std::string(iter->LogicalKey()));
          !st.ok()) {
        return st;
      }
    }

    if (!iter->status().ok()) {
      return iter->status();
    }
  }  // Destroy `TxnIterator` strictly before `CommitStatement()`.

  // Commit Stage-1 tombstones inside `kInternalSp` / implicit txn so Stage 2
  // starts with an empty `stmt_write_set_` for collision-free `23505` checks.
  if (Status st = txn->CommitStatement(); !st.ok()) {
    return st;
  }

  // --- Stage 2: Stream spooled rows, verify PK/UNIQUE, and write new keys ---
  if (Status st = row_stream.RewindForRead(); !st.ok()) {
    return st;
  }

  const std::string pk_name = new_tbl.EffectivePkName();
  std::string new_pk_key;
  std::string new_encoded_row;
  std::vector<Value> pk_vals;
  uint64_t rows_written = 0;

  for (;;) {
    if (exec_ctx != nullptr &&
        (rows_written % ddl::kDdlCancelCheckStride) == 0) {
      if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
        return st;
      }
    }

    auto next_res = row_stream.Next(&new_pk_key, &new_encoded_row);
    if (!next_res.ok()) {
      return next_res.status();
    }
    if (!next_res.value()) {
      break;
    }
    ++rows_written;

    auto pk_dup_res = txn->HasPendingStatementWrite(new_pk_key);
    if (!pk_dup_res.ok()) {
      return pk_dup_res.status();
    }
    if (pk_dup_res.value()) {
      return Status::Errorf(
          SqlState::UNIQUE_VIOLATION,
          "could not create unique index \"{}\": duplicate key value",
          pk_name.empty() ? (new_tbl.table_name + "_pkey") : pk_name);
    }

    if (!new_tbl.indexes.empty()) {
      auto dec =
          RowCodec::DecodeRow(new_encoded_row, new_full_types, new_full_indices);
      if (!dec.ok()) {
        return dec.status();
      }
      const std::vector<Value>& row = dec.value();
      (void)detail::EncodePkFromRowValues(new_tbl, row, &pk_vals);

      for (const IndexCatalogEntry& idx : new_tbl.indexes) {
        detail::EncodedIndexRecord rec = detail::EncodeIndexRecordFromRow(
            write_sid, idx, row, pk_vals);
        if (rec.is_unique_non_null) {
          auto dup_res = txn->HasPendingStatementWrite(rec.key);
          if (!dup_res.ok()) {
            return dup_res.status();
          }
          if (dup_res.value()) {
            return Status::Errorf(
                SqlState::UNIQUE_VIOLATION,
                "could not create unique index \"{}\": duplicate key value",
                idx.index_name);
          }
        }
        if (Status st = txn->BufferPut(rec.key, std::move(rec.val),
                                       WriteIntent::INSERT);
            !st.ok()) {
          return st;
        }
      }
    }

    if (Status st = txn->BufferPut(std::move(new_pk_key),
                                   std::move(new_encoded_row),
                                   WriteIntent::INSERT);
        !st.ok()) {
      return st;
    }
  }

  if (Status st = catalog->StageTableMutationInTxn(
          txn, std::make_shared<const TableCatalogEntry>(std::move(new_tbl)),
          flags);
      !st.ok()) {
    return st;
  }

  if (Status st = txn->CommitStatement(); !st.ok()) {
    return st;
  }
  if (stats != nullptr) {
    stats->full_rewrite = true;
    stats->rows_rewritten += rows_written;
    if (row_stream.spilled()) {
      stats->spilled = true;
    }
  }
  return Status::Ok();
}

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
    if (Status st =
            GuardPostSnapshotWrites(*catalog, cur.table_id, *txn, "SET NOT NULL");
        !st.ok()) {
      return st;
    }

    if (Status st = StreamValidateTableRows(
            cur, *txn, exec_ctx, [&](std::span<const Value> row) -> Status {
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
    cname = PickAutoName(used, cur.table_name + "_check",
                         /*check_relation_ns=*/false, cat_view,
                         cur.schema_name);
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
          cur, *txn, exec_ctx, [&](std::span<const Value> row) -> Status {
            auto eval_res = EvalSingleRowExpr(
                *phys_chk_res.value(), user_types,
                std::span<const Value>(row.data(), user_types.size()), exec_ctx);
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

    for (; iter->Valid(); iter->Next()) {
      if (exec_ctx != nullptr &&
          (rows_scanned++ % ddl::kDdlCancelCheckStride) == 0) {
        if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
          return st;
        }
      }

      auto dec = DecodeTableRow(cur, iter->Value(), full_types, full_indices);
      if (!dec.ok()) {
        return dec.status();
      }
      const std::vector<Value>& row = dec.value();

      (void)detail::EncodePkFromRowValues(cur, row, &pk_vals);
      detail::EncodedIndexRecord rec = detail::EncodeIndexRecordFromRow(
          write_sid, new_idx, row, pk_vals);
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
          cur, *txn, exec_ctx, [&](std::span<const Value> row) -> Status {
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
    pk_name = PickAutoName(used, cur.table_name + "_pkey",
                           /*check_relation_ns=*/true, cat_view,
                           cur.schema_name);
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

  auto transform = [&](std::span<const Value> old_row)
      -> Result<std::vector<Value>> {
    for (uint32_t pk_idx : new_pk_indices) {
      if (old_row[pk_idx].IsNull()) {
        return Status::Errorf(
            SqlState::NOT_NULL_VIOLATION,
            "column \"{}\" of relation \"{}\" contains null values",
            cur.columns[pk_idx].name, cur.table_name);
      }
    }
    return std::vector<Value>(old_row.begin(),
                              old_row.begin() +
                                  static_cast<std::ptrdiff_t>(user_cnt));
  };

  return StreamRewritePkChangingTable(cur, std::move(updated), transform,
                                      catalog, txn, exec_ctx, stats);
}

// Appends a hidden `_rowid INT8 NOT NULL` column to `updated`'s metadata
// (shared by `DROP CONSTRAINT <pk>` and `DROP COLUMN <pk> CASCADE`).
void AppendHiddenRowIdMetadata(TableCatalogEntry* updated) {
  ColumnDef rowid_col(updated->next_col_id++, Catalog::kHiddenRowIdColumnName,
                      LogicalType{TypeId::INT8}, /*nullable=*/false);
  const uint32_t rowid_idx = static_cast<uint32_t>(updated->columns.size());
  updated->columns.push_back(std::move(rowid_col));
  updated->has_hidden_rowid = true;
  updated->pk_col_indices = {rowid_idx};
  updated->pk_constraint_name.clear();
}

// Audits or cascades incoming FKs from child tables depending on a dropped
// UNIQUE index, explicit PK, or dropped column.
Status AuditOrCascadeIncomingFks(
    const TableCatalogEntry& parent,
    const std::function<bool(const ForeignKeyConstraintDef&)>& depends_pred,
    bool cascade, std::string_view dropped_desc, Catalog* catalog,
    Transaction* txn, TableCatalogEntry* self_updated_out) {
  const CatalogView cat_view = catalog->View(txn);
  std::unordered_map<uint32_t, std::unordered_set<uint32_t>> fks_to_drop_by_tid;

  for (const auto& [child_tbl, fk] :
       cat_view.ListReferencingForeignKeys(parent.table_id)) {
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

    auto child_res = cat_view.GetTableById(child_tid);
    if (!child_res.ok()) {
      return child_res.status();
    }
    TableCatalogEntry child_upd = *child_res.value();
    std::erase_if(child_upd.foreign_keys,
                  [&](const ForeignKeyConstraintDef& f) {
                    return fk_ids.contains(f.fk_id);
                  });
    if (Status st = catalog->StageTableMutationInTxn(
            txn, std::make_shared<const TableCatalogEntry>(std::move(child_upd)),
            {});
        !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

// 9. `ALTER TABLE t DROP CONSTRAINT [IF EXISTS] name [RESTRICT | CASCADE]`
Status HandleDropConstraint(const TableCatalogEntry& cur,
                            const ast::AlterTableAction& act, Catalog* catalog,
                            Transaction* txn, const ExecContext* exec_ctx,
                            AlterTableExecStats* stats) {
  const std::string& target = act.constraint_name;

  // (a) CHECK constraint
  for (size_t i = 0; i < cur.check_constraints.size(); ++i) {
    if (cur.check_constraints[i].name == target) {
      TableCatalogEntry updated = cur;
      updated.check_constraints.erase(
          updated.check_constraints.begin() + static_cast<std::ptrdiff_t>(i));
      return catalog->StageTableMutationInTxn(
          txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
          {});
    }
  }

  // (b) FOREIGN KEY constraint
  for (size_t i = 0; i < cur.foreign_keys.size(); ++i) {
    if (cur.foreign_keys[i].name == target) {
      TableCatalogEntry updated = cur;
      updated.foreign_keys.erase(
          updated.foreign_keys.begin() + static_cast<std::ptrdiff_t>(i));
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
        return !Catalog::HasCoveringUniqueKey(
            cur, fk.ref_col_ids, /*excluded_index_id=*/dropped_iid,
            /*exclude_pk=*/false);
      };
      if (Status st = AuditOrCascadeIncomingFks(
              cur, dep_pred, act.cascade,
              "constraint \"" + target + "\" on table \"" + cur.table_name +
                  "\"",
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

    auto transform = [&](std::span<const Value> old_row)
        -> Result<std::vector<Value>> {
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

// 10. `ALTER TABLE t ADD COLUMN [IF NOT EXISTS] <col_spec>`
Status HandleAddColumn(const TableCatalogEntry& cur,
                       const ast::AlterTableAction& act, Catalog* catalog,
                       Transaction* txn, const ExecContext* exec_ctx,
                       AlterTableExecStats* stats) {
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

  const CatalogView cat_view = exec_ctx->CatalogView();
  auto resolved_type_res = Binder::ResolveTypeRef(spec.type_ref, cat_view);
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
  // honoring `cat_view`'s explicit `search_path` via `CatalogView::ResolveTable`.
  for (const ast::ForeignKeySpec& fk_spec : spec.foreign_keys) {
    if (fk_spec.ref_schema == "pg_catalog") {
      continue;
    }
    auto p_res = cat_view.ResolveTable(fk_spec.ref_schema, fk_spec.ref_table);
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
        /*check_relation_ns=*/true, cat_view, cur.schema_name);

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

    auto seq_res = catalog->CreateSequenceInTxn(sreq, txn);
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
          Binder::BindColumnDefaultExpr(*expr_res.value(), col_type, cat_view);
      if (!bind_res.ok()) {
        return bind_res.status();
      }
      bound_default = std::move(bind_res).value();
    }
  } else if (spec.default_expr != nullptr) {
    auto bind_res =
        Binder::BindColumnDefaultExpr(*spec.default_expr, col_type, cat_view);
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
          Binder::ExtractDefaultSequenceRefs(*spec.default_expr, cat_view);
    }
  }

  if (updated.has_hidden_rowid) {
    updated.columns.insert(
        updated.columns.begin() + static_cast<std::ptrdiff_t>(insert_pos),
        std::move(new_col));
    if (spec.is_primary_key) {
      updated.columns.pop_back();
      updated.has_hidden_rowid = false;
      updated.pk_col_indices = {insert_pos};
    } else {
      updated.pk_col_indices = {
          static_cast<uint32_t>(updated.columns.size() - 1)};
    }
  } else {
    updated.columns.push_back(std::move(new_col));
  }

  // Resolve inline `PRIMARY KEY` constraint name if specified.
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
      if (RelationNameExists(cat_view, cur.schema_name, pk_name)) {
        return Status::Errorf(SqlState::DUPLICATE_TABLE,
                              "relation \"{}\" already exists", pk_name);
      }
    } else {
      pk_name = PickAutoName(used_names, cur.table_name + "_pkey",
                             /*check_relation_ns=*/true, cat_view,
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
      if (RelationNameExists(cat_view, cur.schema_name, uname)) {
        return Status::Errorf(SqlState::DUPLICATE_TABLE,
                              "relation \"{}\" already exists", uname);
      }
    } else {
      uname = PickAutoName(used_names, cur.table_name + "_" + spec.name + "_key",
                           /*check_relation_ns=*/true, cat_view,
                           cur.schema_name);
    }
    used_names.insert(uname);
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
                           /*check_relation_ns=*/false, cat_view,
                           cur.schema_name);
    }
    used_names.insert(cname);

    auto bound_c = Binder::BindTableCheckExpr(updated, *chk.expr, cat_view);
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
        Binder::ValidateAndBuildAlterForeignKey(updated, fk_spec, cat_view);
    if (!fk_res.ok()) {
      return fk_res.status();
    }
    ForeignKeyConstraintDef fk = std::move(fk_res).value();
    fk.fk_id = updated.next_fk_id++;
    new_fks.push_back(fk);
    updated.foreign_keys.push_back(std::move(fk));
  }

  std::vector<LogicalType> upd_full_types;
  std::vector<uint32_t> upd_full_indices;
  std::vector<LogicalType> upd_user_types;
  BuildTableTypes(updated, &upd_full_types, &upd_full_indices, &upd_user_types);

  const bool col_not_null = !updated.columns[insert_pos].nullable;
  const std::string final_col_name = spec.name;

  // Pre-lower `bound_default` and `new_checks_bound` once before the metadata
  // fast path or streaming row rewrite so row loops never re-lower expressions.
  std::unique_ptr<PhysicalExpr> phys_default;
  if (bound_default != nullptr) {
    auto phys_def_res = LowerSimpleBoundExprToPhysical(*bound_default);
    if (!phys_def_res.ok()) {
      return phys_def_res.status();
    }
    phys_default = std::move(phys_def_res).value();
  }

  std::vector<std::unique_ptr<PhysicalExpr>> new_checks_phys;
  new_checks_phys.reserve(new_checks_bound.size());
  for (const auto& bound_chk : new_checks_bound) {
    auto phys_chk_res = LowerSimpleBoundExprToPhysical(*bound_chk);
    if (!phys_chk_res.ok()) {
      return phys_chk_res.status();
    }
    new_checks_phys.push_back(std::move(phys_chk_res).value());
  }

  // =========================================================================
  // Fast Path: O(1) Metadata-Only `ADD COLUMN` (Zero `cf_data` Row Writes)
  // =========================================================================
  const bool instant_eligible_semantics =
      !spec.is_primary_key && !spec.is_serial &&
      spec.identity == IdentityKind::NONE &&
      (bound_default == nullptr || !ContainsVolatileExpr(bound_default.get()));
  const bool history_within_bounds =
      cur.schema_version < std::numeric_limits<uint16_t>::max() &&
      cur.schema_history.size() < kMaxSchemaHistoryVersions;
  const bool can_evolve_metadata_only =
      instant_eligible_semantics && history_within_bounds;

  if (instant_eligible_semantics && !history_within_bounds) {
    RSQL_LOG(AUDIT, WARN, "alter_table_schema_history_rewrite_fallback",
             KV("table_id", cur.table_id), KV("table", cur.table_name),
             KV("schema_version", cur.schema_version),
             KV("history_len", cur.schema_history.size()));
  }

  if (can_evolve_metadata_only) {
    // Evaluate `missing_default_value` ONCE at `ALTER TABLE` time (supports
    // NULL, immutable constants, and STABLE functions like `CURRENT_TIMESTAMP`).
    Value fill_val = Value::Null(col_type);
    if (phys_default != nullptr) {
      auto eval_res = EvalSingleRowExpr(*phys_default, {}, {}, exec_ctx);
      if (!eval_res.ok()) {
        return eval_res.status();
      }
      fill_val = std::move(eval_res).value();
    }

    updated.columns[insert_pos].missing_default_value = fill_val;
    AppendCurrentVersionToHistory(cur, &updated);

    TableOverlayMutationFlags flags;
    flags.row_layout_rewritten = true;
    flags.clear_stats = true;
    PopulateNewConstraintFlags(cur, &updated, &flags);

    // Lazily probe `HasAnyLiveRow` (O(1) seek) only when constraints need it.
    std::optional<bool> has_rows_opt;
    auto ensure_has_rows = [&]() -> Result<bool> {
      if (!has_rows_opt.has_value()) {
        auto r = HasAnyLiveRow(cur, *txn);
        if (!r.ok()) {
          return r.status();
        }
        has_rows_opt = r.value();
      }
      return *has_rows_opt;
    };

    // 1. O(1) `NOT NULL` validation.
    if (col_not_null && fill_val.IsNull()) {
      auto hr = ensure_has_rows();
      if (!hr.ok()) {
        return hr.status();
      }
      if (hr.value()) {
        return Status::Errorf(
            SqlState::NOT_NULL_VIOLATION,
            "column \"{}\" of relation \"{}\" contains null values", spec.name,
            cur.table_name);
      }
    }

    // 2. Inline `CHECK` validation: O(1) single-eval for single-column checks;
    //    read-only streaming scan for multi-column checks (zero `cf_data` writes).
    if (!new_checks_bound.empty()) {
      auto hr = ensure_has_rows();
      if (!hr.ok()) {
        return hr.status();
      }
      if (hr.value()) {
        std::vector<size_t> single_col_checks;
        std::vector<size_t> multi_col_checks;
        for (size_t ci = 0; ci < new_checks_bound.size(); ++ci) {
          if (CheckExprReferencesOnlyColumn(new_checks_bound[ci].get(),
                                            insert_pos) &&
              !ContainsVolatileExpr(new_checks_bound[ci].get())) {
            single_col_checks.push_back(ci);
          } else {
            multi_col_checks.push_back(ci);
          }
        }

        if (!single_col_checks.empty()) {
          std::vector<Value> probe_row;
          probe_row.reserve(upd_user_types.size());
          for (size_t c = 0; c < upd_user_types.size(); ++c) {
            probe_row.push_back((c == insert_pos)
                                    ? fill_val
                                    : Value::Null(upd_user_types[c]));
          }
          for (size_t ci : single_col_checks) {
            auto eval_res = EvalSingleRowExpr(*new_checks_phys[ci],
                                              upd_user_types, probe_row,
                                              exec_ctx);
            if (!eval_res.ok()) {
              return eval_res.status();
            }
            if (!eval_res.value().IsNull() && !eval_res.value().GetBool()) {
              return Status::Errorf(
                  SqlState::CHECK_VIOLATION,
                  "check constraint \"{}\" of relation \"{}\" is violated by "
                  "some row",
                  new_check_names[ci], cur.table_name);
            }
          }
        }

        if (!multi_col_checks.empty()) {
          if (Status st = StreamValidateTableRows(
                  cur, *txn, exec_ctx,
                  [&](std::span<const Value> old_row) -> Status {
                    std::vector<Value> full_user_row;
                    full_user_row.reserve(upd_user_types.size());
                    for (size_t c = 0; c < old_user_cnt; ++c) {
                      full_user_row.push_back(old_row[c]);
                    }
                    full_user_row.push_back(fill_val);
                    for (size_t ci : multi_col_checks) {
                      auto eval_res = EvalSingleRowExpr(
                          *new_checks_phys[ci], upd_user_types, full_user_row,
                          exec_ctx);
                      if (!eval_res.ok()) {
                        return eval_res.status();
                      }
                      if (!eval_res.value().IsNull() &&
                          !eval_res.value().GetBool()) {
                        return Status::Errorf(
                            SqlState::CHECK_VIOLATION,
                            "check constraint \"{}\" of relation \"{}\" is "
                            "violated by some row",
                            new_check_names[ci], cur.table_name);
                      }
                    }
                    return Status::Ok();
                  });
              !st.ok()) {
            return st;
          }
        }
      }
    }

    // 3. Inline `UNIQUE` index-only streaming backfill (zero `cf_data` writes,
    //    zero existing index rebuilds).
    if (spec.is_unique) {
      auto new_iid_res = catalog->AllocateIndexId();
      if (!new_iid_res.ok()) {
        return new_iid_res.status();
      }
      IndexCatalogEntry& new_idx = updated.indexes.back();
      new_idx.index_id = new_iid_res.value();
      new_idx.table_id = updated.table_id;
      new_idx.schema_name = updated.schema_name;
      new_idx.created_commit_ts = 0;
      flags.newly_created_index_ids.push_back(new_idx.index_id);

      std::vector<LogicalType> old_full_types;
      std::vector<uint32_t> old_full_indices;
      std::vector<LogicalType> old_user_types;
      BuildTableTypes(cur, &old_full_types, &old_full_indices, &old_user_types);

      const uint32_t read_sid =
          cur.effective_storage_id_for_read_ts(txn->read_ts());
      const uint32_t write_sid = updated.effective_storage_id();
      txn->RecordStorageTableMapping(read_sid, cur.table_id);
      txn->RecordStorageTableMapping(write_sid, updated.table_id);

      {
        auto iter = txn->ScanPrefix(KeyCodec::EncodeTablePrefix(read_sid),
                                    kOlapScanReadOptions);
        if (!iter) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "ALTER TABLE ADD COLUMN UNIQUE failed to open table scan");
        }

        std::vector<Value> pk_vals;
        std::vector<Value> synthetic_row(updated.columns.size());
        uint64_t rows_scanned = 0;

        for (; iter->Valid(); iter->Next()) {
          if (exec_ctx != nullptr &&
              (rows_scanned++ % ddl::kDdlCancelCheckStride) == 0) {
            if (Status st = exec_ctx->CheckCancelled(); !st.ok()) {
              return st;
            }
          }

          auto dec =
              DecodeTableRow(cur, iter->Value(), old_full_types, old_full_indices);
          if (!dec.ok()) {
            return dec.status();
          }
          const std::vector<Value>& old_row = dec.value();

          (void)detail::EncodePkFromRowValues(cur, old_row, &pk_vals);
          synthetic_row[insert_pos] = fill_val;

          detail::EncodedIndexRecord rec = detail::EncodeIndexRecordFromRow(
              write_sid, new_idx, synthetic_row, pk_vals);
          if (rec.is_unique_non_null) {
            auto dup_res = txn->HasPendingStatementWrite(rec.key);
            if (!dup_res.ok()) {
              return dup_res.status();
            }
            if (dup_res.value()) {
              return Status::Errorf(
                  SqlState::UNIQUE_VIOLATION,
                  "could not create unique index \"{}\": duplicate key value",
                  new_idx.index_name);
            }
          }
          if (Status st = txn->BufferPut(rec.key, std::move(rec.val),
                                         WriteIntent::INSERT);
              !st.ok()) {
            return st;
          }
        }

        if (!iter->status().ok()) {
          return iter->status();
        }
      }  // Destroy `TxnIterator` strictly before `CommitStatement()`.
    }

    // 4. Stage `updated` catalog entry (`0x03` meta put only when non-unique!)
    //    and promote so subsequent actions / FK checks observe the new schema.
    if (Status st = catalog->StageTableMutationInTxn(
            txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
            flags);
        !st.ok()) {
      return st;
    }
    if (Status st = txn->CommitStatement(); !st.ok()) {
      return st;
    }

    // 5. O(1) inline `REFERENCES` FK check (probe ONCE for non-NULL `fill_val`
    //    when the table has at least one live row).
    if (!new_fks.empty() && !fill_val.IsNull()) {
      auto hr = ensure_has_rows();
      if (!hr.ok()) {
        return hr.status();
      }
      if (hr.value()) {
        auto refreshed_res = cat_view.GetTableById(cur.table_id);
        if (!refreshed_res.ok()) {
          return refreshed_res.status();
        }
        const TableCatalogEntry& child_now = *refreshed_res.value();

        std::vector<Value> probe_row(child_now.columns.size());
        for (size_t c = 0; c < child_now.columns.size(); ++c) {
          probe_row[c] = (c == insert_pos)
                             ? fill_val
                             : Value::Null(child_now.columns[c].type);
        }

        for (const ForeignKeyConstraintDef& fk : new_fks) {
          const TableCatalogEntry* parent_ptr = &child_now;
          std::shared_ptr<const TableCatalogEntry> parent_holder;
          if (fk.ref_table_id != child_now.table_id) {
            auto p_res = cat_view.GetTableById(fk.ref_table_id);
            if (!p_res.ok()) {
              return p_res.status();
            }
            parent_holder = std::move(p_res).value();
            parent_ptr = parent_holder.get();
          }
          if (Status st = VerifyChildRowMatchesParentFk(
                  child_now, fk, *parent_ptr, probe_row, *txn, exec_ctx);
              !st.ok()) {
            return st;
          }
        }
      }
    }

    return Status::Ok();
  }

  // =========================================================================
  // Streaming Rewrite Fallback (`SERIAL`, `IDENTITY`, Volatile `DEFAULT`,
  // `PRIMARY KEY`, or `schema_version == UINT16_MAX`)
  // =========================================================================
  const bool keep_hidden_rowid = updated.has_hidden_rowid;
  const size_t updated_col_cnt = updated.columns.size();

  auto transform = [&](std::span<const Value> old_row)
      -> Result<std::vector<Value>> {
    Value fill_val = Value::Null(col_type);
    if (spec.identity != IdentityKind::NONE && created_seq.has_value()) {
      auto nv_res = catalog->NextVal(created_seq->seq_id, txn);
      if (!nv_res.ok()) {
        return nv_res.status();
      }
      if (col_type.id == TypeId::INT4) {
        if (nv_res.value() < std::numeric_limits<int32_t>::min() ||
            nv_res.value() > std::numeric_limits<int32_t>::max()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        fill_val = Value::MakeInt4(static_cast<int32_t>(nv_res.value()));
      } else {
        fill_val = Value::MakeInt8(nv_res.value());
      }
    } else if (phys_default != nullptr) {
      auto eval_res = EvalSingleRowExpr(*phys_default, {}, {}, exec_ctx);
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
    row.reserve(updated_col_cnt);
    for (size_t c = 0; c < old_user_cnt; ++c) {
      row.push_back(old_row[c]);
    }
    row.push_back(std::move(fill_val));
    if (keep_hidden_rowid) {
      row.push_back(old_row.back());
    }

    for (size_t ci = 0; ci < new_checks_phys.size(); ++ci) {
      auto eval_res = EvalSingleRowExpr(
          *new_checks_phys[ci], upd_user_types,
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

    return row;
  };

  Status rewrite_st =
      spec.is_primary_key
          ? StreamRewritePkChangingTable(cur, std::move(updated), transform,
                                         catalog, txn, exec_ctx, stats)
          : StreamRewriteNonPkTable(cur, std::move(updated), transform, catalog,
                                    txn, exec_ctx, stats);
  if (!rewrite_st.ok()) {
    return rewrite_st;
  }

  // Stream-validate inline `REFERENCES` FKs against the freshly committed
  // rows & indexes (supporting self-referencing FKs cleanly).
  if (!new_fks.empty()) {
    auto refreshed_res = cat_view.GetTableById(cur.table_id);
    if (!refreshed_res.ok()) {
      return refreshed_res.status();
    }
    const TableCatalogEntry& child_now = *refreshed_res.value();

    for (const ForeignKeyConstraintDef& fk : new_fks) {
      const TableCatalogEntry* parent_ptr = &child_now;
      std::shared_ptr<const TableCatalogEntry> parent_holder;
      if (fk.ref_table_id != child_now.table_id) {
        auto p_res = cat_view.GetTableById(fk.ref_table_id);
        if (!p_res.ok()) {
          return p_res.status();
        }
        parent_holder = std::move(p_res).value();
        parent_ptr = parent_holder.get();
      }
      if (Status st = StreamValidateTableRows(
              child_now, *txn, exec_ctx,
              [&](std::span<const Value> row) -> Status {
                return VerifyChildRowMatchesParentFk(child_now, fk, *parent_ptr,
                                                     row, *txn, exec_ctx);
              });
          !st.ok()) {
        return st;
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
    if (Status st = catalog->AlterSequenceInTxn(own_req, txn); !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

// 11. `ALTER TABLE t DROP COLUMN [IF EXISTS] col [RESTRICT | CASCADE]`
Status HandleDropColumn(const TableCatalogEntry& cur,
                        const ast::AlterTableAction& act, Catalog* catalog,
                        Transaction* txn, const ExecContext* exec_ctx,
                        AlterTableExecStats* stats) {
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

  const CatalogView cat_view = exec_ctx->CatalogView();
  const auto direct_dep_views =
      cat_view.ListDependentViewsOfTableColumn(cur.table_id, drop_col_id);
  if (!direct_dep_views.empty() && !act.cascade) {
    return Status::Errorf(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot drop column \"{}\" of table \"{}\" because view \"{}\" depends "
        "on it",
        act.col_name, cur.table_name, direct_dep_views.front()->view_name);
  }

  const bool in_explicit_pk =
      !cur.has_hidden_rowid &&
      std::find(cur.pk_col_indices.begin(), cur.pk_col_indices.end(),
                drop_idx) != cur.pk_col_indices.end();

  TableCatalogEntry updated = cur;

  auto incoming_dep_pred = [&](const ForeignKeyConstraintDef& fk) {
    if (std::find(fk.ref_col_ids.begin(), fk.ref_col_ids.end(), drop_col_id) !=
        fk.ref_col_ids.end()) {
      return true;
    }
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
          catalog, txn, &updated);
      !st.ok()) {
    return st;
  }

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

  // Partition indexes into dropped (touching `drop_idx`) vs surviving (shift
  // `kc.col_idx > drop_idx` down by 1 while keeping `index_id` intact on the
  // O(1) path!).
  std::vector<IndexCatalogEntry> surviving_indexes;
  std::vector<uint32_t> dropped_index_ids;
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
    if (touches) {
      dropped_index_ids.push_back(idx.index_id);
    } else {
      surviving_indexes.push_back(std::move(idx));
    }
  }
  updated.indexes = std::move(surviving_indexes);

  // Auto-drop extended statistics referencing `drop_col_id`.
  std::erase_if(updated.extended_stats, [&](const ExtendedStatDef& def) {
    return std::find(def.col_ids.begin(), def.col_ids.end(), drop_col_id) !=
           def.col_ids.end();
  });

  // Remove column from `updated.columns`.
  updated.columns.erase(updated.columns.begin() +
                        static_cast<std::ptrdiff_t>(drop_idx));

  // Drop transitively dependent views under `CASCADE` in reverse topological
  // order, plus any owned sequences (`SERIAL`, `IDENTITY`, or `OWNED BY`)
  // attached to `(cur.table_id, drop_col_id)`.
  if (!direct_dep_views.empty()) {
    const auto ordered_views =
        cat_view.CollectTransitiveDependentViewsReverseTopo(direct_dep_views);
    for (const auto& v : ordered_views) {
      if (Status st = catalog->DropViewInTxn(v->schema_name, v->view_name,
                                             /*if_exists=*/false, txn);
          !st.ok()) {
        return st;
      }
    }
  }

  for (const SequenceCatalogEntry& seq :
       cat_view.ListOwnedSequences(cur.table_id)) {
    if (seq.owned_by_col_id == drop_col_id) {
      if (Status st = catalog->DropOwnedSequenceInTxn(seq.seq_id, txn);
          !st.ok()) {
        return st;
      }
    }
  }

  // =========================================================================
  // Fast Path: O(1) Metadata-Only `DROP COLUMN` (Non-PK, bounded history)
  // =========================================================================
  if (!in_explicit_pk &&
      cur.schema_version < std::numeric_limits<uint16_t>::max() &&
      cur.schema_history.size() < kMaxSchemaHistoryVersions) {
    for (uint32_t& pk_idx : updated.pk_col_indices) {
      if (pk_idx > drop_idx) {
        --pk_idx;
      }
    }

    AppendCurrentVersionToHistory(cur, &updated);

    // Enqueue ONLY dropped-column indexes in `gc_drop`; surviving indexes keep
    // their exact `index_id`s and existing RocksDB entries with zero rebuilds!
    TableOverlayMutationFlags flags;
    flags.row_layout_rewritten = true;
    flags.clear_stats = true;
    flags.replaced_or_dropped_index_ids = std::move(dropped_index_ids);

    if (Status st = catalog->StageTableMutationInTxn(
            txn, std::make_shared<const TableCatalogEntry>(std::move(updated)),
            flags);
        !st.ok()) {
      return st;
    }

    return txn->CommitStatement();
  }

  // =========================================================================
  // Streaming Rewrite Fallbacks:
  //   - `in_explicit_pk == true`: migrates to hidden `_rowid` via 2-stage
  //     `StreamRewritePkChangingTable` (all PK & index keys change).
  //   - `!in_explicit_pk && schema_version == UINT16_MAX`: 1-pass
  //     `StreamRewriteNonPkTable` wrapping `schema_version` back to `1`.
  // =========================================================================
  if (in_explicit_pk) {
    AppendHiddenRowIdMetadata(&updated);
    const uint32_t tid = updated.table_id;

    auto transform = [&](std::span<const Value> old_row)
        -> Result<std::vector<Value>> {
      auto rid_res = catalog->AllocateRowId(tid, txn);
      if (!rid_res.ok()) {
        return rid_res.status();
      }
      std::vector<Value> row;
      row.reserve(old_row.size());
      for (size_t c = 0; c < old_row.size(); ++c) {
        if (c != drop_idx) {
          row.push_back(old_row[c]);
        }
      }
      row.push_back(Value::MakeInt8(rid_res.value()));
      return row;
    };

    return StreamRewritePkChangingTable(cur, std::move(updated), transform,
                                        catalog, txn, exec_ctx, stats);
  }

  RSQL_LOG(AUDIT, WARN, "alter_table_schema_history_rewrite_fallback",
           KV("table_id", cur.table_id), KV("table", cur.table_name),
           KV("schema_version", cur.schema_version),
           KV("history_len", cur.schema_history.size()));

  for (uint32_t& pk_idx : updated.pk_col_indices) {
    if (pk_idx > drop_idx) {
      --pk_idx;
    }
  }

  auto transform = [&](std::span<const Value> old_row)
      -> Result<std::vector<Value>> {
    std::vector<Value> row;
    row.reserve(old_row.size() - 1);
    for (size_t c = 0; c < old_row.size(); ++c) {
      if (c != drop_idx) {
        row.push_back(old_row[c]);
      }
    }
    return row;
  };

  return StreamRewriteNonPkTable(cur, std::move(updated), transform, catalog,
                                 txn, exec_ctx, stats);
}

// 12. `ALTER TABLE t ALTER COLUMN col [SET DATA] TYPE <new_type> [USING expr]`
Status HandleAlterColumnType(const TableCatalogEntry& cur,
                             const ast::AlterTableAction& act, Catalog* catalog,
                             Transaction* txn, const ExecContext* exec_ctx,
                             AlterTableExecStats* stats) {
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

  const CatalogView cat_view = exec_ctx->CatalogView();
  if (auto dep_views =
          cat_view.ListDependentViewsOfTableColumn(cur.table_id, col_id);
      !dep_views.empty()) {
    return Status::Errorf(
        SqlState::DEPENDENT_OBJECTS_STILL_EXIST,
        "cannot alter type of column \"{}\" of table \"{}\" because view "
        "\"{}\" depends on it",
        act.col_name, cur.table_name, dep_views.front()->view_name);
  }

  auto resolved_new_type_res =
      Binder::ResolveTypeRef(act.new_type_ref, cat_view);
  if (!resolved_new_type_res.ok()) {
    return resolved_new_type_res.status();
  }
  const LogicalType new_type = std::move(resolved_new_type_res).value();

  if (old_col.identity != IdentityKind::NONE &&
      new_type.id != TypeId::INT4 && new_type.id != TypeId::INT8) {
    return Status::Errorf(
        SqlState::DATATYPE_MISMATCH,
        "identity column \"{}\" must have integer or bigint type",
        old_col.name);
  }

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
        auto p_res = cat_view.GetTableById(fk.ref_table_id);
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
       cat_view.ListReferencingForeignKeys(cur.table_id)) {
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

  auto conv_expr_res = Binder::BindAlterColumnUsingExpr(
      cur, col_idx, new_type, act.using_expr.get(), cat_view);
  if (!conv_expr_res.ok()) {
    return conv_expr_res.status();
  }

  TableCatalogEntry updated = cur;
  updated.columns[col_idx].type = new_type;

  if (updated.columns[col_idx].default_expr_sql.has_value()) {
    auto def_ast = Parser::ParseExpr(*updated.columns[col_idx].default_expr_sql);
    if (!def_ast.ok()) {
      return def_ast.status();
    }
    auto def_bind =
        Binder::BindColumnDefaultExpr(*def_ast.value(), new_type, cat_view);
    if (!def_bind.ok()) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "default for column \"{}\" cannot be cast automatically to type {}",
          old_col.name, new_type.Name());
    }
  }

  auto bound_checks_res = BindAllTableChecks(updated, cat_view);
  if (!bound_checks_res.ok()) {
    return bound_checks_res.status();
  }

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

  // Sync owned identity sequence data type (`INT4 <-> INT8`) if applicable.
  if (old_col.identity != IdentityKind::NONE && old_col.identity_seq_id != 0 &&
      old_col.type != new_type) {
    auto seq_res = cat_view.GetSequenceById(old_col.identity_seq_id);
    if (!seq_res.ok()) {
      return seq_res.status();
    }
    AlterSequenceRequest sreq;
    sreq.schema_name = seq_res.value().schema_name;
    sreq.seq_name = seq_res.value().seq_name;
    sreq.data_type = new_type;
    if (Status st = catalog->AlterSequenceInTxn(sreq, txn); !st.ok()) {
      return st;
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

  const bool col_not_null = !updated.columns[col_idx].nullable;
  const bool alters_pk =
      !cur.has_hidden_rowid &&
      std::find(cur.pk_col_indices.begin(), cur.pk_col_indices.end(),
                col_idx) != cur.pk_col_indices.end();

  // Keep a copy of `updated`'s check names/metadata for row validation while
  // `updated` is moved into the streaming rewrite helper.
  const TableCatalogEntry check_meta = updated;

  auto phys_conv_res = LowerSimpleBoundExprToPhysical(*conv_expr_res.value());
  if (!phys_conv_res.ok()) {
    return phys_conv_res.status();
  }

  auto transform = [&](std::span<const Value> old_row)
      -> Result<std::vector<Value>> {
    auto new_val_res = EvalSingleRowExpr(
        *phys_conv_res.value(), old_user_types,
        std::span<const Value>(old_row.data(), old_user_types.size()),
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

    std::vector<Value> row(old_row.begin(), old_row.end());
    row[col_idx] = std::move(new_val_res).value();

    if (Status st = ValidateRowChecks(
            check_meta, bound_checks_res.value(), new_user_types,
            std::span<const Value>(row.data(), new_user_types.size()), exec_ctx);
        !st.ok()) {
      return st;
    }

    return row;
  };

  Status rewrite_st =
      alters_pk
          ? StreamRewritePkChangingTable(cur, std::move(updated), transform,
                                         catalog, txn, exec_ctx, stats)
          : StreamRewriteNonPkTable(cur, std::move(updated), transform, catalog,
                                    txn, exec_ctx, stats);
  if (!rewrite_st.ok()) {
    return rewrite_st;
  }

  // Stream-revalidate outgoing FKs referencing `col_id` and incoming child FKs
  // referencing `col_id` against the freshly committed table & indexes.
  auto refreshed_res = cat_view.GetTableById(cur.table_id);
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
      auto p_res = cat_view.GetTableById(fk.ref_table_id);
      if (!p_res.ok()) {
        return p_res.status();
      }
      parent_holder = std::move(p_res).value();
      parent_ptr = parent_holder.get();
    }
    if (Status st = StreamValidateTableRows(
            tbl_now, *txn, exec_ctx,
            [&](std::span<const Value> row) -> Status {
              return VerifyChildRowMatchesParentFk(tbl_now, fk, *parent_ptr,
                                                   row, *txn, exec_ctx);
            });
        !st.ok()) {
      return st;
    }
  }

  for (const auto& [child_tbl_old, fk] : incoming_fks_touching_col) {
    if (child_tbl_old->table_id == tbl_now.table_id) {
      if (Status st = StreamValidateTableRows(
              tbl_now, *txn, exec_ctx,
              [&](std::span<const Value> row) -> Status {
                return VerifyChildRowMatchesParentFk(tbl_now, fk, tbl_now, row,
                                                     *txn, exec_ctx);
              });
          !st.ok()) {
        return st;
      }
      continue;
    }

    auto child_now_res = cat_view.GetTableById(child_tbl_old->table_id);
    if (!child_now_res.ok()) {
      return child_now_res.status();
    }
    const TableCatalogEntry& child_now = *child_now_res.value();
    if (Status st = StreamValidateTableRows(
            child_now, *txn, exec_ctx,
            [&](std::span<const Value> crow) -> Status {
              return VerifyChildRowMatchesParentFk(child_now, fk, tbl_now, crow,
                                                   *txn, exec_ctx);
            });
        !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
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
    const ddl::DdlContext& ctx, bool pure_reloptions_stmt,
    Catalog* catalog, Transaction* txn, const ExecContext* exec_ctx,
    std::optional<ddl::PrebuiltColumnarBackfill>* out_prebuilt) {
  const bool is_reset =
      (act.kind == ast::AlterTableActionKind::RESET_RELOPTIONS);

  auto opts_res =
      Binder::BindTableStorageOptions(act.storage_options, is_reset);
  if (!opts_res.ok()) {
    return opts_res.status();
  }
  const BoundTableStorageOptions& opts = opts_res.value();

  if (ctx.in_explicit_txn) {
    return Status::Error(
        SqlState::ACTIVE_SQL_TRANSACTION,
        "ALTER TABLE SET/RESET (columnar_replica ...) cannot run inside a "
        "transaction block");
  }

  const bool currently_enabled = cur.columnar_replica.has_value();
  const bool target_enabled = opts.columnar_replica.value_or(currently_enabled);

  // Reject conflicting `SET (columnar_replica = off, columnar_compression = ...)`
  // or configuring columnar parameters on a disabled table without enabling it.
  if (!is_reset && !target_enabled &&
      (opts.columnar_compression.has_value() ||
       opts.columnar_row_group_rows.has_value())) {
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

  // Case 1: Disable (or no-op when already disabled).
  if (!target_enabled) {
    if (!currently_enabled) {
      return Status::Ok();
    }

    // If an earlier action in the same statement staged a prebuilt directory,
    // clean it up immediately since the final state disables the replica.
    if (out_prebuilt != nullptr && out_prebuilt->has_value()) {
      (*out_prebuilt)->CleanupStagingDirNow();
      out_prebuilt->reset();
    }

    const uint64_t old_rid = cur.columnar_replica->replica_id;
    TableCatalogEntry updated = cur;
    updated.columnar_replica.reset();

    TableOverlayMutationFlags flags;
    flags.replica_only = true;
    if (old_rid != 0) {
      flags.retired_columnar_replica_ids.push_back(old_rid);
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

  // Case 2: Enable or Re-Configure.
  const ColumnarCompression target_compression =
      opts.columnar_compression.value_or(
          currently_enabled ? cur.columnar_replica->compression
                            : ColumnarCompression::ZSTD);
  const uint32_t target_rg_rows =
      opts.columnar_row_group_rows.value_or(
          currently_enabled ? cur.columnar_replica->row_group_target_rows
                            : 65536u);

  if (currently_enabled &&
      cur.columnar_replica->compression == target_compression &&
      cur.columnar_replica->row_group_target_rows == target_rg_rows) {
    return Status::Ok();
  }

  const uint64_t old_rid =
      currently_enabled ? cur.columnar_replica->replica_id : 0u;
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
  new_spec.auto_managed = false;

  TableCatalogEntry updated = cur;
  updated.columnar_replica = new_spec;

  // Determine whether we can perform non-blocking online backfill directly
  // against a fresh `REPEATABLE_READ READ_ONLY` snapshot (pure reloptions
  // statement with zero prior uncommitted schema/data mutations in `txn`).
  const bool can_online_backfill =
      pure_reloptions_stmt && !txn->HasMetaWrites() &&
      !txn->HasCommittedDataWrites() && ctx.columnar_manager != nullptr &&
      ctx.txn_mgr != nullptr && out_prebuilt != nullptr;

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
    auto table_for_backfill = std::make_shared<const TableCatalogEntry>(updated);
    std::function<Status()> cancel_check;
    if (exec_ctx != nullptr) {
      cancel_check = [exec_ctx]() { return exec_ctx->CheckCancelled(); };
    }

    if (Status build_st = ctx.columnar_manager->PrebuildReplicaSnapshotToDir(
            table_for_backfill, new_rid, backfill_read_ts, cancel_check);
        !build_st.ok()) {
      return build_st;
    }

    // 4. Close `backfill_txn` cleanly now that `manifest.pb` is durably written.
    backfill_guard.CloseNow();

    ddl::PrebuiltColumnarBackfill prebuilt;
    prebuilt.table_id = cur.table_id;
    prebuilt.new_replica_id = new_rid;
    prebuilt.old_replica_id = old_rid;
    prebuilt.backfill_read_ts = backfill_read_ts;
    prebuilt.staging_dir = ctx.columnar_manager->ReplicaDirPath(new_rid);
    prebuilt.pre_backfill_sub = std::move(pre_backfill_sub);
    prebuilt.cleanup_on_destroy = true;

    TableOverlayMutationFlags flags;
    flags.replica_only = true;
    flags.prebuilt_columnar_replica_activated = true;
    if (old_rid != 0) {
      flags.retired_columnar_replica_ids.push_back(old_rid);
    }

    if (Status st = catalog->StageTableMutationInTxn(
            txn, std::move(table_for_backfill), flags);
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
    flags.retired_columnar_replica_ids.push_back(old_rid);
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
  if (ctx.catalog == nullptr || ctx.txn == nullptr) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        "ddl::ExecuteAlterTableStatement called without catalog or txn");
  }

  Catalog* catalog = ctx.catalog;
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
      rel.kind == ResolvedRelationKind::SEQUENCE ||
      rel.kind == ResolvedRelationKind::VIRTUAL_PG_CATALOG) {
    return Status::Errorf(SqlState::WRONG_OBJECT_TYPE,
                          "\"{}\" is not a table", stmt.table_name);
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

  if (Status st = Catalog::CheckTableSnapshotCompatible(*initial_tbl, *txn);
      !st.ok()) {
    return st;
  }
  if (Status st =
          catalog->CheckTableWriteCompatible(initial_tbl->table_id, *txn);
      !st.ok()) {
    return st;
  }

  ExecContext effective_ctx = BuildDdlExecContext(ctx, /*allow_parallel=*/false,
                                                  txn->start_pg_usecs());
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
      break;
    }
  }
  std::optional<PrebuiltColumnarBackfill> prebuilt_backfill;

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

    Status act_st = Status::Ok();
    switch (act.kind) {
      case ast::AlterTableActionKind::RENAME_TABLE:
        act_st = HandleRenameTable(cur, act, catalog, txn, &effective_ctx,
                                   &current_table_name);
        break;

      case ast::AlterTableActionKind::RENAME_COLUMN:
        act_st = HandleRenameColumn(cur, act, catalog, txn, &effective_ctx);
        break;

      case ast::AlterTableActionKind::SET_DEFAULT:
      case ast::AlterTableActionKind::DROP_DEFAULT:
        act_st = HandleSetOrDropDefault(cur, act, catalog, txn, &effective_ctx);
        break;

      case ast::AlterTableActionKind::SET_NOT_NULL:
      case ast::AlterTableActionKind::DROP_NOT_NULL:
        act_st =
            HandleSetOrDropNotNull(cur, act, catalog, txn, &effective_ctx);
        break;

      case ast::AlterTableActionKind::ADD_CHECK:
        act_st = HandleAddCheck(cur, act, catalog, txn, &effective_ctx);
        break;

      case ast::AlterTableActionKind::ADD_UNIQUE:
        act_st = HandleAddUnique(cur, act, catalog, txn, &effective_ctx);
        break;

      case ast::AlterTableActionKind::ADD_FOREIGN_KEY:
        act_st = HandleAddForeignKey(cur, act, catalog, txn, &effective_ctx);
        break;

      case ast::AlterTableActionKind::ADD_PRIMARY_KEY:
        act_st = HandleAddPrimaryKey(cur, act, catalog, txn, &effective_ctx,
                                     &stats);
        break;

      case ast::AlterTableActionKind::DROP_CONSTRAINT:
        act_st = HandleDropConstraint(cur, act, catalog, txn, &effective_ctx,
                                      &stats);
        break;

      case ast::AlterTableActionKind::ADD_COLUMN:
        act_st = HandleAddColumn(cur, act, catalog, txn, &effective_ctx,
                                 &stats);
        break;

      case ast::AlterTableActionKind::DROP_COLUMN:
        act_st = HandleDropColumn(cur, act, catalog, txn, &effective_ctx,
                                  &stats);
        break;

      case ast::AlterTableActionKind::ALTER_COLUMN_TYPE:
        act_st = HandleAlterColumnType(cur, act, catalog, txn, &effective_ctx,
                                       &stats);
        break;

      case ast::AlterTableActionKind::SET_RELOPTIONS:
      case ast::AlterTableActionKind::RESET_RELOPTIONS:
        act_st = HandleSetOrResetRelOptions(cur, act, ctx, pure_reloptions_stmt,
                                            catalog, txn, &effective_ctx,
                                            &prebuilt_backfill);
        break;
    }

    if (!act_st.ok()) {
      return act_st;
    }
  }

  const double elapsed_ms =
      std::chrono::duration<double, std::milli>(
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
  res.prebuilt_columnar_backfill = std::move(prebuilt_backfill);
  return res;
}

}  // namespace ddl
}  // namespace rocksql
