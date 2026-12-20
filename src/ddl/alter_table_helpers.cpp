// =============================================================================
// ddl/alter_table_helpers.cpp — ALTER TABLE Schema, AST & Row Validation Helpers
// =============================================================================
//
// Implements:
//   - Schema layout, relation/constraint naming, and snapshot write guards.
//   - AST column/table reference inspection and CHECK constraint rewriting.
//   - Single-row physical expression evaluation, CHECK validation, and
//     lossless foreign-key parent probing.
//   - Schema-evolution history recording and expression purity checks.
// =============================================================================

#include "ddl/alter_table_internal.hpp"

#include <algorithm>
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
#include "binder/bound_expr_visitor.hpp"
#include "catalog/catalog.hpp"
#include "catalog/table_row_codec.hpp"
#include "common/obs/logging.hpp"
#include "common/vector/data_chunk.hpp"
#include "common/vector/vector.hpp"
#include "execution/exec_context.hpp"
#include "execution/expression_executor.hpp"
#include "execution/operators/epq_helpers.hpp"
#include "function/scalar_function.hpp"
#include "optimizer/physical/physical_expr_lowering.hpp"
#include "parser/ast.hpp"
#include "parser/ast_visitor.hpp"
#include "parser/parser.hpp"
#include "plan/physical_expr.hpp"
#include "storage/key_codec.hpp"
#include "storage/row_codec.hpp"
#include "txn/txn.hpp"
#include "txn/txn_iterator.hpp"

namespace rocksql::ddl::alter_detail {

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
    auto eval_res =
        EvalSingleRowExpr(*checks[i], user_types, row_vals, exec_ctx);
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
Result<std::optional<Value>> TryConvertForFkProbe(
    const Value& src_val, const LogicalType& target_type,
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
    if (!idx.IsPlainBtree() || !idx.is_unique || idx.key_columns.size() != n) {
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
                      KV("parent_table", parent.table_name), KV("fk", fk.name));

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
  const TxnToastResolver toast_resolver(&txn, /*include_statement=*/false,
                                        kOlapScanReadOptions);
  for (; p_iter->Valid(); p_iter->Next()) {
    auto dec = DecodeTableRow(parent, p_iter->Value(), p_full_types,
                              p_full_indices, &toast_resolver);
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

void AppendHiddenRowIdMetadata(TableCatalogEntry* updated) {
  ColumnDef rowid_col(updated->next_col_id++, Catalog::kHiddenRowIdColumnName,
                      LogicalType{TypeId::INT8}, /*is_nullable=*/false);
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
            txn,
            std::make_shared<const TableCatalogEntry>(std::move(child_upd)),
            {});
        !st.ok()) {
      return st;
    }
  }

  return Status::Ok();
}

Status CheckNoAuthoritativePaxForRowRewrite(const TableCatalogEntry& cur,
                                            const CatalogView& cat_view,
                                            std::string_view action_desc) {
  if (cur.EffectiveColumnarMode() == ColumnarStorageMode::APPEND_ONLY) {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot execute {} on append_only (USING pax) table \"{}\"; "
        "row-rewriting ALTER TABLE is not supported on append_only tables",
        action_desc, cur.table_name);
  }
  if (cur.IsTieredCold()) {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot execute {} on cold tiered partition \"{}\"; thaw cold "
        "partition(s) to 'hot' before row-rewriting ALTER TABLE",
        action_desc, cur.table_name);
  }
  if (cur.IsPartitionedParent() &&
      cur.EffectiveColumnarMode() == ColumnarStorageMode::TIERED) {
    for (uint32_t cid : cat_view.GetChildPartitionIds(cur.table_id)) {
      auto child_res = cat_view.GetTableById(cid);
      if (!child_res.ok()) {
        return child_res.status();
      }
      if (child_res.value()->IsTieredCold()) {
        return Status::Errorf(
            SqlState::FEATURE_NOT_SUPPORTED,
            "cannot execute {} on tiered table \"{}\" while partition \"{}\" "
            "is in 'cold' tier; thaw cold partition(s) to 'hot' before "
            "row-rewriting ALTER TABLE",
            action_desc, cur.table_name, child_res.value()->table_name);
      }
    }
  }
  return Status::Ok();
}

}  // namespace rocksql::ddl::alter_detail
