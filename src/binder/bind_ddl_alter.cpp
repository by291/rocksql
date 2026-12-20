// =============================================================================
// binder/bind_ddl_alter.cpp — ALTER DDL & Table Constraint/Option Binder
// =============================================================================
//
// Binds `ALTER SEQUENCE`, `ALTER SCHEMA`, and `ALTER VIEW`, and implements the
// `Binder` validation and expression-binding entry points shared by `CREATE
// TABLE`, `ALTER TABLE`, and `COPY ... WHERE`:
//   - `Binder::ValidateAndBuildAlterForeignKey`
//   - `Binder::BindColumnDefaultExpr` & `Binder::ExtractDefaultSequenceRefs`
//   - `Binder::BindTableCheckExpr` & `Binder::BindCopyWhereExpr`
//   - `Binder::BindAlterColumnUsingExpr`
//   - `Binder::BindTableStorageOptions`
// =============================================================================

#include "binder/binder_internal.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include "binder/bound_expr_visitor.hpp"
#include "binder/expr_immutability.hpp"
#include "binder/parsed_expr_cache.hpp"
#include "catalog/index_am.hpp"
#include "catalog/partition_directory.hpp"
#include "common/base/text_utils.hpp"
#include "parser/ast_visitor.hpp"

namespace rocksql {
namespace binder_detail {

// -----------------------------------------------------------------------------
// ALTER Statement Binders (`ALTER SEQUENCE`, `ALTER SCHEMA`, `ALTER VIEW`)
// -----------------------------------------------------------------------------

Result<std::unique_ptr<BoundStatement>> BindAlterSequence(
    const ast::AlterSequenceStmt& stmt, const CatalogView& catalog) {
  if (stmt.seq_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "sequence name cannot be empty");
  }

  if (stmt.schema_name == "pg_catalog") {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot alter system catalog sequence \"pg_catalog.{}\"",
        stmt.seq_name);
  }

  std::string schema = stmt.schema_name;
  auto rel_res = catalog.ResolveRelation(stmt.schema_name, stmt.seq_name);
  if (!rel_res.ok()) {
    if (!stmt.if_exists ||
        rel_res.status().sql_state() != SqlState::INVALID_SCHEMA_NAME) {
      return rel_res.status();
    }
  } else {
    const ResolvedRelation& rel = rel_res.value();
    if (rel.kind == ResolvedRelationKind::TABLE ||
        rel.kind == ResolvedRelationKind::VIEW) {
      return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                           "\"" + stmt.seq_name + "\" is not a sequence");
    }
    if (rel.kind == ResolvedRelationKind::SEQUENCE) {
      schema = rel.schema_name;
    } else if (schema.empty()) {
      schema = std::string(Catalog::kDefaultSchema);
    }
  }

  AlterSequenceRequest req;
  req.schema_name = std::move(schema);
  req.seq_name = stmt.seq_name;
  req.if_exists = stmt.if_exists;
  req.data_type = stmt.options.data_type;
  if (req.data_type.has_value() && req.data_type->id != TypeId::INT4 &&
      req.data_type->id != TypeId::INT8) {
    return Status::Error(SqlState::DATATYPE_MISMATCH,
                         "sequence type must be smallint, integer, or bigint");
  }

  req.increment = stmt.options.increment;
  req.min_value = stmt.options.min_value;
  req.no_min_value = stmt.options.no_min_value;
  req.max_value = stmt.options.max_value;
  req.no_max_value = stmt.options.no_max_value;
  req.start_value = stmt.options.start_value;
  req.has_restart = stmt.options.has_restart;
  req.restart_value = stmt.options.restart_value;
  req.cache_size = stmt.options.cache_size;
  req.cycle = stmt.options.cycle;
  req.has_owned_by = stmt.options.has_owned_by;
  req.owned_by_none = stmt.options.owned_by_none;
  if (stmt.options.has_owned_by && !stmt.options.owned_by_none) {
    req.owned_by_schema =
        stmt.options.owned_by_schema.empty()
            ? req.schema_name
            : NormalizeSchemaName(stmt.options.owned_by_schema);
    req.owned_by_table = stmt.options.owned_by_table;
    req.owned_by_col = stmt.options.owned_by_col;
  }

  return std::make_unique<BoundAlterSequence>(std::move(req));
}

// Binds `ALTER SCHEMA old_name RENAME TO new_name`.
Result<std::unique_ptr<BoundStatement>> BindAlterSchema(
    const ast::AlterSchemaStmt& stmt) {
  if (stmt.old_name.empty() || stmt.new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "schema name cannot be empty");
  }
  if (stmt.old_name == "pg_catalog" || stmt.old_name.starts_with("pg_")) {
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "cannot alter system schema \"{}\"", stmt.old_name);
  }
  if (stmt.new_name.starts_with("pg_")) {
    return Status::Errorf(
        SqlState::RESERVED_NAME,
        "unacceptable schema name \"{}\": the prefix \"pg_\" is reserved for "
        "system schemas",
        stmt.new_name);
  }

  return std::make_unique<BoundAlterSchema>(stmt.old_name, stmt.new_name);
}

// Binds `ALTER VIEW [IF EXISTS] [schema.]view_name RENAME TO new_name`.
Result<std::unique_ptr<BoundStatement>> BindAlterView(
    const ast::AlterViewStmt& stmt, const CatalogView& catalog) {
  if (stmt.view_name.empty() || stmt.new_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "view name cannot be empty");
  }
  if (stmt.schema_name == "pg_catalog") {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "cannot alter system catalog relation \"pg_catalog." +
                             stmt.view_name + "\"");
  }

  auto rel_res = catalog.ResolveRelation(stmt.schema_name, stmt.view_name);
  if (!rel_res.ok()) {
    if (stmt.if_exists &&
        rel_res.status().sql_state() == SqlState::INVALID_SCHEMA_NAME) {
      return std::make_unique<BoundAlterView>(stmt.schema_name, stmt.view_name,
                                              stmt.if_exists, stmt.new_name);
    }
    return rel_res.status();
  }

  const ResolvedRelation& rel = rel_res.value();
  if (rel.kind == ResolvedRelationKind::TABLE ||
      rel.kind == ResolvedRelationKind::SEQUENCE ||
      rel.kind == ResolvedRelationKind::VIRTUAL_PG_CATALOG) {
    return Status::Error(SqlState::WRONG_OBJECT_TYPE,
                         "\"" + stmt.view_name + "\" is not a view");
  }

  std::string resolved_schema =
      (rel.kind == ResolvedRelationKind::VIEW)
          ? rel.schema_name
          : (stmt.schema_name.empty() ? std::string(Catalog::kDefaultSchema)
                                      : stmt.schema_name);
  return std::make_unique<BoundAlterView>(std::move(resolved_schema),
                                          stmt.view_name, stmt.if_exists,
                                          stmt.new_name);
}

}  // namespace binder_detail

using namespace binder_detail;

// -----------------------------------------------------------------------------
// `Binder` Constraint, Default, Expression & Storage-Option Entry Points
// -----------------------------------------------------------------------------

Result<ForeignKeyConstraintDef> Binder::ValidateAndBuildAlterForeignKey(
    const TableCatalogEntry& child_table, const ast::ForeignKeySpec& spec,
    const CatalogView& catalog) {
  if (spec.columns.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "FOREIGN KEY constraint must specify columns");
  }

  const uint32_t child_user_cols =
      (child_table.has_hidden_rowid && !child_table.columns.empty())
          ? static_cast<uint32_t>(child_table.columns.size() - 1)
          : static_cast<uint32_t>(child_table.columns.size());

  std::vector<uint32_t> child_col_ids;
  std::vector<LogicalType> child_types;
  child_col_ids.reserve(spec.columns.size());
  child_types.reserve(spec.columns.size());
  std::unordered_set<uint32_t> seen_child_ids;
  for (const std::string& cname : spec.columns) {
    const auto idx = child_table.FindColumnIndex(cname);
    if (!idx.has_value() || *idx >= child_user_cols) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "column \"" + cname +
              "\" referenced in foreign key constraint does not exist");
    }
    const uint32_t cid = child_table.columns[*idx].col_id;
    if (!seen_child_ids.insert(cid).second) {
      return Status::Error(
          SqlState::INVALID_FOREIGN_KEY,
          "column \"" + cname + "\" appears twice in foreign key constraint");
    }
    child_col_ids.push_back(cid);
    child_types.push_back(child_table.columns[*idx].type);
  }

  if (spec.ref_schema == "pg_catalog") {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot create foreign key referencing system catalog relation "
        "\"pg_catalog." +
            spec.ref_table + "\"");
  }

  const TableCatalogEntry* parent_ptr = nullptr;
  std::shared_ptr<const TableCatalogEntry> parent_holder;
  if (!spec.ref_schema.empty() && spec.ref_schema == child_table.schema_name &&
      spec.ref_table == child_table.table_name) {
    parent_ptr = &child_table;
  } else {
    auto parent_res = catalog.ResolveTable(spec.ref_schema, spec.ref_table);
    if (!parent_res.ok()) {
      return parent_res.status();
    }
    if (parent_res.value()->table_id == child_table.table_id) {
      parent_ptr = &child_table;
    } else {
      parent_holder = std::move(parent_res).value();
      parent_ptr = parent_holder.get();
    }
  }
  const TableCatalogEntry& parent = *parent_ptr;

  if (parent.IsPartitionedParent()) {
    return Status::Errorf(
        SqlState::FEATURE_NOT_SUPPORTED,
        "foreign key referencing partitioned table \"{}\" is not supported in "
        "Stage 1A",
        parent.table_name);
  }

  const uint32_t parent_user_cols =
      (parent.has_hidden_rowid && !parent.columns.empty())
          ? static_cast<uint32_t>(parent.columns.size() - 1)
          : static_cast<uint32_t>(parent.columns.size());

  std::vector<std::string> resolved_ref_cols = spec.ref_columns;
  if (resolved_ref_cols.empty()) {
    if (parent.has_hidden_rowid || parent.pk_col_indices.empty()) {
      return Status::Error(SqlState::INVALID_FOREIGN_KEY,
                           "there is no primary key for referenced table \"" +
                               parent.table_name + "\"");
    }
    resolved_ref_cols.reserve(parent.pk_col_indices.size());
    for (uint32_t pk_idx : parent.pk_col_indices) {
      resolved_ref_cols.push_back(parent.columns[pk_idx].name);
    }
  }

  if (resolved_ref_cols.size() != spec.columns.size()) {
    return Status::Error(
        SqlState::INVALID_FOREIGN_KEY,
        "number of referencing and referenced columns for foreign key "
        "disagree");
  }

  std::vector<uint32_t> ref_col_ids;
  std::vector<LogicalType> parent_types;
  ref_col_ids.reserve(resolved_ref_cols.size());
  parent_types.reserve(resolved_ref_cols.size());
  std::unordered_set<uint32_t> seen_ref_ids;
  for (const std::string& rcol : resolved_ref_cols) {
    const auto ridx = parent.FindColumnIndex(rcol);
    if (!ridx.has_value() || *ridx >= parent_user_cols) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "column \"" + rcol +
              "\" referenced in foreign key constraint does not exist");
    }
    const uint32_t rcid = parent.columns[*ridx].col_id;
    if (!seen_ref_ids.insert(rcid).second) {
      return Status::Error(
          SqlState::INVALID_FOREIGN_KEY,
          "referenced column list in foreign key contains duplicates");
    }
    ref_col_ids.push_back(rcid);
    parent_types.push_back(parent.columns[*ridx].type);
  }

  if (!Catalog::HasCoveringUniqueKey(parent, ref_col_ids)) {
    return Status::Error(
        SqlState::INVALID_FOREIGN_KEY,
        "there is no unique constraint matching given keys for referenced "
        "table \"" +
            parent.table_name + "\"");
  }

  for (size_t i = 0; i < child_types.size(); ++i) {
    if (CommonSuperType(child_types[i], parent_types[i]).id ==
        TypeId::INVALID) {
      return Status::Errorf(
          SqlState::DATATYPE_MISMATCH,
          "foreign key constraint cannot be implemented: key columns \"{}\" "
          "and \"{}\" are of incompatible types: {} and {}",
          spec.columns[i], resolved_ref_cols[i], child_types[i].Name(),
          parent_types[i].Name());
    }
  }

  // Collect the table's unified constraint namespace (PK, UNIQUE, CHECK, FK).
  std::unordered_set<std::string> used_names;
  const std::string pk_name = child_table.EffectivePkName();
  if (!pk_name.empty()) {
    used_names.insert(pk_name);
  }
  for (const IndexCatalogEntry& idx : child_table.indexes) {
    if (idx.is_constraint) {
      used_names.insert(idx.index_name);
    }
  }
  for (const CheckConstraintDef& chk : child_table.check_constraints) {
    used_names.insert(chk.name);
  }
  for (const ForeignKeyConstraintDef& existing_fk : child_table.foreign_keys) {
    used_names.insert(existing_fk.name);
  }

  std::string final_name = spec.name;
  if (!final_name.empty()) {
    if (!used_names.insert(final_name).second) {
      return Status::Errorf(
          SqlState::DUPLICATE_OBJECT,
          "constraint \"{}\" for relation \"{}\" already exists", final_name,
          child_table.table_name);
    }
  } else {
    std::string base = child_table.table_name;
    for (const std::string& cn : spec.columns) {
      base += "_" + cn;
    }
    base += "_fkey";
    final_name = base;
    for (uint32_t suffix = 1; !used_names.insert(final_name).second; ++suffix) {
      final_name = base + std::to_string(suffix);
    }
  }

  ForeignKeyConstraintDef out;
  out.fk_id = child_table.next_fk_id;
  out.name = std::move(final_name);
  out.col_ids = std::move(child_col_ids);
  out.ref_table_id = parent.table_id;
  out.ref_col_ids = std::move(ref_col_ids);
  out.on_delete = spec.on_delete;
  out.on_update = spec.on_update;
  return out;
}

Result<std::unique_ptr<BoundExpr>> Binder::BindColumnDefaultExpr(
    const ast::Expr& expr, const LogicalType& target_type,
    const CatalogView& catalog) {
  BindContext empty_ctx;
  empty_ctx.allow_aggregates = false;
  empty_ctx.catalog = catalog;

  auto bound_res = BindExpr(expr, empty_ctx, target_type);
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  if (ExprContainsSubquery(*bound_res.value())) {
    return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                         "cannot use subquery in DEFAULT expression");
  }
  if (ExprContainsParam(*bound_res.value())) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "cannot use parameter in DEFAULT expression");
  }

  return CoerceForAssignment(std::move(bound_res.value()), expr, target_type);
}

namespace {

// Parses a static `[schema.]sequence_name` literal from `nextval('...')`,
// `currval('...')`, or `setval('...', ...)` (mirroring `mdl_extractor.cpp`
// identifier trimming, unquoting, and ASCII lowercasing for unquoted segments).
bool ParseDefaultSeqLiteralName(std::string_view raw, std::string* schema_out,
                                std::string* name_out) {
  auto trim = [](std::string_view sv) {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                           sv.front() == '\n' || sv.front() == '\r')) {
      sv.remove_prefix(1);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                           sv.back() == '\n' || sv.back() == '\r')) {
      sv.remove_suffix(1);
    }
    return sv;
  };

  auto unquote = [](std::string_view seg) -> std::string {
    if (seg.size() >= 2 && seg.front() == '"' && seg.back() == '"') {
      seg.remove_prefix(1);
      seg.remove_suffix(1);
      std::string out;
      out.reserve(seg.size());
      for (size_t i = 0; i < seg.size(); ++i) {
        if (seg[i] == '"' && i + 1 < seg.size() && seg[i + 1] == '"') {
          out.push_back('"');
          ++i;
        } else {
          out.push_back(seg[i]);
        }
      }
      return out;
    }
    std::string out(seg);
    for (char& ch : out) {
      if (ch >= 'A' && ch <= 'Z') {
        ch = static_cast<char>(ch - 'A' + 'a');
      }
    }
    return out;
  };

  raw = trim(raw);
  if (raw.empty()) {
    return false;
  }

  bool in_quotes = false;
  size_t dot_pos = std::string_view::npos;
  for (size_t i = 0; i < raw.size(); ++i) {
    if (raw[i] == '"') {
      if (in_quotes && i + 1 < raw.size() && raw[i + 1] == '"') {
        ++i;
      } else {
        in_quotes = !in_quotes;
      }
    } else if (raw[i] == '.' && !in_quotes) {
      if (dot_pos != std::string_view::npos) {
        return false;
      }
      dot_pos = i;
    }
  }

  if (dot_pos == std::string_view::npos) {
    schema_out->clear();
    *name_out = unquote(raw);
  } else {
    *schema_out = unquote(trim(raw.substr(0, dot_pos)));
    *name_out = unquote(trim(raw.substr(dot_pos + 1)));
  }
  return !name_out->empty();
}

// Extracts a static sequence string literal from `'seq'` or `'seq'::regclass`.
bool TryExtractDefaultStaticSeqLiteral(const ast::Expr* arg,
                                       std::string* schema_out,
                                       std::string* name_out) {
  if (arg == nullptr) {
    return false;
  }

  const ast::Expr* inner = arg;
  if (inner->kind == ast::ExprKind::TYPE_CAST) {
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
  return ParseDefaultSeqLiteralName(lit.value.GetText(), schema_out, name_out);
}

void WalkDefaultExprForSeqRefs(const ast::Expr* expr,
                               const CatalogView& catalog,
                               std::vector<DefaultSequenceRef>* out) {
  if (expr == nullptr || expr->kind == ast::ExprKind::SUBQUERY) {
    return;
  }

  if (expr->kind == ast::ExprKind::FUNC_CALL) {
    const auto& f = static_cast<const ast::FuncCallExpr&>(*expr);
    if (!f.args.empty() &&
        (f.func_name == "nextval" || f.func_name == "currval" ||
         f.func_name == "setval")) {
      std::string seq_schema;
      std::string seq_name;
      if (TryExtractDefaultStaticSeqLiteral(f.args[0].get(), &seq_schema,
                                            &seq_name)) {
        DefaultSequenceRef ref;
        if (auto resolved = catalog.ResolveSequence(seq_schema, seq_name);
            resolved.ok()) {
          ref.seq_id = resolved.value().seq_id;
          ref.schema_name = resolved.value().schema_name;
          ref.seq_name = resolved.value().seq_name;
        } else {
          ref.seq_id = 0;
          // Leave `schema_name` empty when unqualified and unresolved at DDL
          // bind time so runtime MDL extraction resolves through the active
          // `search_path` instead of hardcoding `"public"`.
          ref.schema_name = std::move(seq_schema);
          ref.seq_name = std::move(seq_name);
        }

        const bool duplicate = std::any_of(
            out->begin(), out->end(), [&](const DefaultSequenceRef& existing) {
              return existing.seq_id == ref.seq_id &&
                     existing.schema_name == ref.schema_name &&
                     existing.seq_name == ref.seq_name;
            });
        if (!duplicate) {
          out->push_back(std::move(ref));
        }
      }
    }
  }

  ast::ForEachChildExpr(*expr, [&](const ast::Expr* child) {
    WalkDefaultExprForSeqRefs(child, catalog, out);
  });
}

}  // namespace

std::vector<DefaultSequenceRef> Binder::ExtractDefaultSequenceRefs(
    const ast::Expr& expr, const CatalogView& catalog) {
  std::vector<DefaultSequenceRef> refs;
  WalkDefaultExprForSeqRefs(&expr, catalog, &refs);
  return refs;
}

namespace {

Result<std::unique_ptr<BoundExpr>> BindTableRowPredicateExpr(
    const TableCatalogEntry& table, const ast::Expr& expr,
    const CatalogView& catalog, std::string_view context_lower,
    std::string_view context_upper) {
  const uint32_t user_cols =
      (table.has_hidden_rowid && !table.columns.empty())
          ? static_cast<uint32_t>(table.columns.size() - 1)
          : static_cast<uint32_t>(table.columns.size());

  std::vector<binder_detail::BoundRelationColumn> cols;
  cols.reserve(user_cols);
  for (uint32_t c = 0; c < user_cols; ++c) {
    cols.push_back(binder_detail::BoundRelationColumn{table.columns[c].name,
                                                      table.columns[c].type});
  }

  binder_detail::BindContext ctx;
  ctx.allow_aggregates = false;
  ctx.catalog = catalog;
  if (Status st = binder_detail::AddRelationBinding(
          &ctx,
          binder_detail::TableBinding{table.schema_name, table.table_name, "",
                                      std::move(cols), AllocateTableIndex()});
      !st.ok()) {
    return st;
  }

  auto bound_res =
      binder_detail::BindExpr(expr, ctx, LogicalType{TypeId::BOOLEAN});
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  if (binder_detail::ExprContainsSubquery(*bound_res.value())) {
    return Status::Errorf(SqlState::FEATURE_NOT_SUPPORTED,
                          "cannot use subquery in {}", context_lower);
  }
  if (binder_detail::ExprContainsParam(*bound_res.value())) {
    return Status::Errorf(SqlState::SYNTAX_ERROR, "cannot use parameter in {}",
                          context_lower);
  }

  const TypeId ret_id = bound_res.value()->return_type.id;
  if (ret_id != TypeId::BOOLEAN && ret_id != TypeId::SQL_NULL) {
    return Status::Errorf(SqlState::DATATYPE_MISMATCH,
                          "argument of {} must be type boolean, not type {}",
                          context_upper, bound_res.value()->return_type.Name());
  }

  std::unique_ptr<BoundExpr> result = std::move(bound_res.value());
  if (ret_id == TypeId::SQL_NULL) {
    result = binder_detail::EnsureCast(std::move(result),
                                       LogicalType{TypeId::BOOLEAN});
  }

  // Resolve physical `col_idx = binding.column_index` so callers can pass a
  // `DataChunk` matching `table`'s user columns directly to
  // `ExpressionExecutor::Evaluate`.
  TransformBoundExpr(result, [](std::unique_ptr<BoundExpr>& slot) {
    if (slot != nullptr && slot->kind == BoundExprKind::COLUMN_REF) {
      auto& ref = static_cast<BoundColumnRefExpr&>(*slot);
      ref.col_idx = ref.binding.column_index;
    }
    return VisitControl::CONTINUE;
  });

  return result;
}

}  // namespace

Result<std::unique_ptr<BoundExpr>> Binder::BindTableCheckExpr(
    const TableCatalogEntry& table, const ast::Expr& expr,
    const CatalogView& catalog) {
  return BindTableRowPredicateExpr(table, expr, catalog, "check constraint",
                                   "CHECK");
}

Result<std::unique_ptr<BoundExpr>> Binder::BindTableGeneratedExpr(
    const TableCatalogEntry& table, uint64_t table_index,
    const LogicalType& target_type, const ast::Expr& expr,
    const CatalogView& catalog, std::vector<uint32_t>* out_ref_col_ids) {
  const uint32_t user_cols =
      (table.has_hidden_rowid && !table.columns.empty())
          ? static_cast<uint32_t>(table.columns.size() - 1)
          : static_cast<uint32_t>(table.columns.size());

  std::vector<binder_detail::BoundRelationColumn> cols;
  cols.reserve(user_cols);
  for (uint32_t c = 0; c < user_cols; ++c) {
    cols.push_back(binder_detail::BoundRelationColumn{table.columns[c].name,
                                                      table.columns[c].type});
  }

  const bool resolve_physical_slots =
      (table_index == ColumnBinding::kInvalidTableIndex);
  const uint64_t eff_table_index =
      resolve_physical_slots ? AllocateTableIndex() : table_index;

  binder_detail::BindContext ctx;
  ctx.allow_aggregates = false;
  ctx.catalog = catalog;
  if (Status st = binder_detail::AddRelationBinding(
          &ctx, binder_detail::TableBinding{table.schema_name, table.table_name,
                                            "", std::move(cols),
                                            eff_table_index});
      !st.ok()) {
    return st;
  }

  auto bound_res = binder_detail::BindExpr(expr, ctx, target_type);
  if (!bound_res.ok()) {
    return bound_res.status();
  }

  auto coerced_res = binder_detail::CoerceForAssignment(
      std::move(bound_res).value(), expr, target_type);
  if (!coerced_res.ok()) {
    return coerced_res.status();
  }

  std::unique_ptr<BoundExpr> result = std::move(coerced_res).value();
  auto valid_res = ValidateImmutableTableExpr(
      *result, table, ExprConstraintContext::GENERATED_STORED);
  if (!valid_res.ok()) {
    return valid_res.status();
  }
  if (out_ref_col_ids != nullptr) {
    *out_ref_col_ids = std::move(valid_res.value().referenced_col_ids);
  }

  if (resolve_physical_slots) {
    TransformBoundExpr(result, [](std::unique_ptr<BoundExpr>& slot) {
      if (slot != nullptr && slot->kind == BoundExprKind::COLUMN_REF) {
        auto& ref = static_cast<BoundColumnRefExpr&>(*slot);
        ref.col_idx = ref.binding.column_index;
      }
      return VisitControl::CONTINUE;
    });
  }

  return result;
}

Result<std::vector<BoundGeneratedCol>> Binder::BindTableGeneratedCols(
    const TableCatalogEntry& table, uint64_t table_index,
    const CatalogView& catalog) {
  std::vector<BoundGeneratedCol> out;
  const uint32_t user_cols =
      (table.has_hidden_rowid && !table.columns.empty())
          ? static_cast<uint32_t>(table.columns.size() - 1)
          : static_cast<uint32_t>(table.columns.size());

  for (uint32_t c = 0; c < user_cols; ++c) {
    const ColumnDef& col = table.columns[c];
    if (!col.IsGeneratedStored() || !col.generated_expr_sql.has_value()) {
      continue;
    }

    auto ast_res =
        ParsedExprCache::Instance().GetOrParseExpr(*col.generated_expr_sql);
    if (!ast_res.ok()) {
      return ast_res.status();
    }

    std::vector<uint32_t> ref_col_ids;
    auto bound_res = BindTableGeneratedExpr(table, table_index, col.type,
                                            *ast_res.value(), catalog,
                                            &ref_col_ids);
    if (!bound_res.ok()) {
      return bound_res.status();
    }

    BoundGeneratedCol bgc;
    bgc.col_idx = c;
    bgc.col_id = col.col_id;
    bgc.expr = std::move(bound_res).value();
    bgc.referenced_col_indices.reserve(ref_col_ids.size());
    for (uint32_t ref_cid : ref_col_ids) {
      if (auto ref_idx = table.FindColumnIndexById(ref_cid);
          ref_idx.has_value()) {
        bgc.referenced_col_indices.push_back(*ref_idx);
      }
    }
    std::sort(bgc.referenced_col_indices.begin(),
              bgc.referenced_col_indices.end());
    bgc.referenced_col_indices.erase(
        std::unique(bgc.referenced_col_indices.begin(),
                    bgc.referenced_col_indices.end()),
        bgc.referenced_col_indices.end());

    out.push_back(std::move(bgc));
  }

  return out;
}

Result<std::unique_ptr<BoundExpr>> Binder::BindTableIndexExpr(
    const TableCatalogEntry& table, uint64_t table_index, const ast::Expr& expr,
    const CatalogView& catalog, bool require_boolean,
    std::vector<uint32_t>* out_ref_col_ids) {
  const uint32_t user_cols =
      (table.has_hidden_rowid && !table.columns.empty())
          ? static_cast<uint32_t>(table.columns.size() - 1)
          : static_cast<uint32_t>(table.columns.size());

  std::vector<binder_detail::BoundRelationColumn> cols;
  cols.reserve(user_cols);
  for (uint32_t c = 0; c < user_cols; ++c) {
    cols.push_back(binder_detail::BoundRelationColumn{table.columns[c].name,
                                                      table.columns[c].type});
  }

  const bool resolve_physical_slots =
      (table_index == ColumnBinding::kInvalidTableIndex);
  const uint64_t eff_table_index =
      resolve_physical_slots ? AllocateTableIndex() : table_index;

  binder_detail::BindContext ctx;
  ctx.allow_aggregates = false;
  ctx.catalog = catalog;
  if (Status st = binder_detail::AddRelationBinding(
          &ctx, binder_detail::TableBinding{table.schema_name, table.table_name,
                                            "", std::move(cols),
                                            eff_table_index});
      !st.ok()) {
    return st;
  }

  std::unique_ptr<BoundExpr> result;
  if (require_boolean) {
    auto pred_res =
        binder_detail::BindBooleanPredicate(&expr, ctx, "index WHERE");
    if (!pred_res.ok()) {
      return pred_res.status();
    }
    result = std::move(pred_res).value();
  } else {
    auto expr_res = binder_detail::BindExpr(expr, ctx);
    if (!expr_res.ok()) {
      return expr_res.status();
    }
    result = std::move(expr_res).value();
  }

  auto valid_res = ValidateImmutableTableExpr(
      *result, table,
      require_boolean ? ExprConstraintContext::INDEX_PREDICATE
                      : ExprConstraintContext::INDEX_KEY_EXPR);
  if (!valid_res.ok()) {
    return valid_res.status();
  }
  if (out_ref_col_ids != nullptr) {
    *out_ref_col_ids = std::move(valid_res.value().referenced_col_ids);
  }

  if (resolve_physical_slots) {
    TransformBoundExpr(result, [](std::unique_ptr<BoundExpr>& slot) {
      if (slot != nullptr && slot->kind == BoundExprKind::COLUMN_REF) {
        auto& ref = static_cast<BoundColumnRefExpr&>(*slot);
        ref.col_idx = ref.binding.column_index;
      }
      return VisitControl::CONTINUE;
    });
  }

  return result;
}

Result<std::unique_ptr<BoundExpr>> Binder::BindTableIndexExprSql(
    const TableCatalogEntry& table, uint64_t table_index,
    std::string_view expr_sql, const CatalogView& catalog, bool require_boolean,
    std::vector<uint32_t>* out_ref_col_ids) {
  auto ast_res = ParsedExprCache::Instance().GetOrParseExpr(expr_sql);
  if (!ast_res.ok()) {
    return ast_res.status();
  }
  return BindTableIndexExpr(table, table_index, *ast_res.value(), catalog,
                            require_boolean, out_ref_col_ids);
}

Result<BoundInlineIndex> Binder::BindSingleInlineIndex(
    const TableCatalogEntry& table, size_t index_pos,
    const IndexCatalogEntry& idx, uint64_t table_index,
    const CatalogView& catalog) {
  BoundInlineIndex out;
  out.index_pos = index_pos;
  out.index_id = idx.index_id;
  out.access_method = idx.access_method;
  if (const GinIndexSpec* gin_spec = idx.SpecAs<GinIndexSpec>();
      gin_spec != nullptr) {
    out.gin_opclass = gin_spec->opclass;
  }
  out.is_unique = idx.is_unique;

  out.keys.reserve(idx.key_columns.size());
  for (const IndexColumnDef& kc : idx.key_columns) {
    BoundInlineIndexKey bk;
    bk.is_expression = kc.is_expression;
    bk.col_idx = kc.col_idx;
    bk.is_desc = kc.is_desc;
    if (kc.is_expression) {
      auto expr_res = BindTableIndexExprSql(table, table_index, kc.expr_sql,
                                            catalog, /*require_boolean=*/false);
      if (!expr_res.ok()) {
        return expr_res.status();
      }
      bk.key_type = expr_res.value()->return_type;
      bk.expr = std::move(expr_res).value();
    } else if (kc.col_idx < table.columns.size()) {
      bk.key_type = table.columns[kc.col_idx].type;
    }
    out.keys.push_back(std::move(bk));
  }

  if (idx.HasPredicate()) {
    auto pred_res = BindTableIndexExprSql(table, table_index,
                                          *idx.predicate_sql, catalog,
                                          /*require_boolean=*/true);
    if (!pred_res.ok()) {
      return pred_res.status();
    }
    out.predicate = std::move(pred_res).value();
  }

  const std::vector<uint32_t> ref_cids = idx.AllReferencedColumnIds(table);
  out.referenced_col_indices.reserve(ref_cids.size());
  for (uint32_t cid : ref_cids) {
    if (auto cidx = table.FindColumnIndexById(cid); cidx.has_value()) {
      out.referenced_col_indices.push_back(*cidx);
    }
  }
  std::sort(out.referenced_col_indices.begin(),
            out.referenced_col_indices.end());
  out.referenced_col_indices.erase(
      std::unique(out.referenced_col_indices.begin(),
                  out.referenced_col_indices.end()),
      out.referenced_col_indices.end());

  return out;
}

Result<std::vector<BoundInlineIndex>> Binder::BindTableInlineIndexes(
    const TableCatalogEntry& table, uint64_t table_index,
    const CatalogView& catalog) {
  std::vector<BoundInlineIndex> out;
  for (size_t i = 0; i < table.indexes.size(); ++i) {
    const IndexCatalogEntry& idx = table.indexes[i];
    if (!idx.IsInlineIndex()) {
      continue;
    }
    auto bound_res = BindSingleInlineIndex(table, i, idx, table_index, catalog);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    out.push_back(std::move(bound_res).value());
  }

  // For partitioned parents, also bind any child-local synchronous inline
  // indexes (`parent_index_id == 0`) so parent DML sinks (`INSERT`/`UPDATE`/
  // `DELETE`/`COPY FROM`) can maintain child-local expression, partial, and
  // GIN indexes without recompiling expressions at execution time.
  if (table.IsPartitionedParent()) {
    auto dir = catalog.GetPartitionDirectory(table.table_id);
    if (dir != nullptr) {
      for (uint32_t child_tid : dir->all_child_ids()) {
        auto child_res = catalog.GetTableById(child_tid);
        if (!child_res.ok() || child_res.value() == nullptr) {
          continue;
        }
        const TableCatalogEntry& child_tbl = *child_res.value();
        for (size_t i = 0; i < child_tbl.indexes.size(); ++i) {
          const IndexCatalogEntry& cidx = child_tbl.indexes[i];
          if (!cidx.IsInlineIndex() || cidx.parent_index_id != 0) {
            continue;
          }
          auto bound_res =
              BindSingleInlineIndex(child_tbl, i, cidx, table_index, catalog);
          if (!bound_res.ok()) {
            return bound_res.status();
          }
          out.push_back(std::move(bound_res).value());
        }
      }
    }
  }

  return out;
}

Result<std::unique_ptr<BoundExpr>> Binder::BindCopyWhereExpr(
    const TableCatalogEntry& table, const ast::Expr& expr,
    const CatalogView& catalog) {
  return BindTableRowPredicateExpr(table, expr, catalog, "COPY WHERE clause",
                                   "COPY WHERE");
}

Result<std::unique_ptr<BoundExpr>> Binder::BindAlterColumnUsingExpr(
    const TableCatalogEntry& table, uint32_t target_col_idx,
    const LogicalType& new_type, const ast::Expr* using_expr,
    const CatalogView& catalog) {
  const uint32_t user_cols =
      (table.has_hidden_rowid && !table.columns.empty())
          ? static_cast<uint32_t>(table.columns.size() - 1)
          : static_cast<uint32_t>(table.columns.size());
  if (target_col_idx >= user_cols) {
    return Status::Error(SqlState::UNDEFINED_COLUMN,
                         "column index out of range in ALTER COLUMN TYPE");
  }

  std::unique_ptr<BoundExpr> result;
  if (using_expr != nullptr) {
    std::vector<binder_detail::BoundRelationColumn> cols;
    cols.reserve(user_cols);
    for (uint32_t c = 0; c < user_cols; ++c) {
      cols.push_back(binder_detail::BoundRelationColumn{table.columns[c].name,
                                                        table.columns[c].type});
    }
    BindContext ctx;
    ctx.allow_aggregates = false;
    ctx.catalog = catalog;
    if (Status st = AddRelationBinding(
            &ctx, TableBinding{table.schema_name, table.table_name, "",
                               std::move(cols), AllocateTableIndex()});
        !st.ok()) {
      return st;
    }

    auto bound_res = BindExpr(*using_expr, ctx, new_type);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    if (ExprContainsSubquery(*bound_res.value())) {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "cannot use subquery in USING expression");
    }
    if (ExprContainsParam(*bound_res.value())) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "cannot use parameter in USING expression");
    }

    const LogicalType src_type = bound_res.value()->return_type;
    if (src_type != new_type) {
      if (!binder_detail::IsExplicitCastSupported(src_type, new_type)) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "result of USING expression of type {} cannot be cast to type {}",
            src_type.Name(), new_type.Name());
      }
      result = std::make_unique<BoundCastExpr>(std::move(bound_res.value()),
                                               new_type);
    } else {
      result = std::move(bound_res.value());
    }
  } else {
    const ColumnDef& col = table.columns[target_col_idx];
    auto col_ref = std::make_unique<BoundColumnRefExpr>(
        ColumnBinding{0, target_col_idx}, target_col_idx, col.type, col.name);
    if (col.type != new_type) {
      if (!binder_detail::IsExplicitCastSupported(col.type, new_type)) {
        return Status::Errorf(
            SqlState::DATATYPE_MISMATCH,
            "column \"{}\" cannot be cast automatically to type {}", col.name,
            new_type.Name());
      }
      result = std::make_unique<BoundCastExpr>(std::move(col_ref), new_type);
    } else {
      result = std::move(col_ref);
    }
  }

  TransformBoundExpr(result, [](std::unique_ptr<BoundExpr>& slot) {
    if (slot != nullptr && slot->kind == BoundExprKind::COLUMN_REF) {
      auto& ref = static_cast<BoundColumnRefExpr&>(*slot);
      ref.col_idx = ref.binding.column_index;
    }
    return VisitControl::CONTINUE;
  });

  return result;
}

Result<BoundTableStorageOptions> Binder::BindTableStorageOptions(
    const ast::TableStorageOptions& options, bool is_reset) {
  constexpr int64_t kMinRowGroupRows = 1024;
  constexpr int64_t kMaxRowGroupRows = 1048576;
  constexpr uint32_t kDefaultRowGroupRows = 65536;

  auto to_lower_ascii = [](std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
      out.push_back(text_utils::ToLowerAscii(ch));
    }
    return out;
  };

  BoundTableStorageOptions out;
  std::unordered_set<std::string> seen_keys;
  seen_keys.reserve(options.size());

  for (const ast::TableStorageOption& opt : options) {
    const std::string key = to_lower_ascii(opt.key);
    if (!seen_keys.insert(key).second) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "parameter \"{}\" specified more than once", key);
    }

    if (key == "columnar_replica") {
      if (is_reset) {
        out.columnar_replica = false;
        continue;
      }

      switch (opt.value_kind) {
        case ast::TableStorageOption::ValueKind::NONE:
          out.columnar_replica = true;
          break;
        case ast::TableStorageOption::ValueKind::BOOLEAN:
          out.columnar_replica = opt.bool_val;
          break;
        case ast::TableStorageOption::ValueKind::INTEGER:
          if (opt.int_val == 1) {
            out.columnar_replica = true;
          } else if (opt.int_val == 0) {
            out.columnar_replica = false;
          } else {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "invalid value \"{}\" for boolean parameter \"{}\"",
                opt.int_val, key);
          }
          break;
        case ast::TableStorageOption::ValueKind::STRING: {
          const std::string val = to_lower_ascii(opt.str_val);
          if (val == "on" || val == "true" || val == "1") {
            out.columnar_replica = true;
          } else if (val == "off" || val == "false" || val == "0") {
            out.columnar_replica = false;
          } else {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "invalid value \"{}\" for boolean parameter \"{}\"",
                opt.str_val, key);
          }
          break;
        }
        case ast::TableStorageOption::ValueKind::FLOAT:
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "invalid value \"{}\" for boolean parameter \"{}\"", opt.str_val,
              key);
      }
      continue;
    }

    if (key == "columnar_compression") {
      if (is_reset) {
        out.columnar_compression = ColumnarCompression::ZSTD;
        continue;
      }

      if (opt.value_kind != ast::TableStorageOption::ValueKind::STRING) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value for parameter \"{}\": expected 'zstd', 'lz4', or "
            "'none'",
            key);
      }
      const std::string val = to_lower_ascii(opt.str_val);
      if (val == "zstd") {
        out.columnar_compression = ColumnarCompression::ZSTD;
      } else if (val == "lz4") {
        out.columnar_compression = ColumnarCompression::LZ4;
      } else if (val == "none") {
        out.columnar_compression = ColumnarCompression::NONE;
      } else {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value \"{}\" for parameter \"{}\": expected 'zstd', "
            "'lz4', or 'none'",
            opt.str_val, key);
      }
      continue;
    }

    if (key == "columnar_row_group_rows") {
      if (is_reset) {
        out.columnar_row_group_rows = kDefaultRowGroupRows;
        continue;
      }

      if (opt.value_kind != ast::TableStorageOption::ValueKind::INTEGER) {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "invalid value for integer parameter \"{}\"",
                              key);
      }
      if (opt.int_val < kMinRowGroupRows || opt.int_val > kMaxRowGroupRows) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "value {} for parameter \"{}\" is out of range [{}, {}]",
            opt.int_val, key, kMinRowGroupRows, kMaxRowGroupRows);
      }
      out.columnar_row_group_rows = static_cast<uint32_t>(opt.int_val);
      continue;
    }

    if (key == "toast_threshold") {
      if (is_reset) {
        out.toast_threshold = ToastStorageOptions::kDefaultToastThreshold;
        continue;
      }

      if (opt.value_kind != ast::TableStorageOption::ValueKind::INTEGER) {
        return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                              "invalid value for integer parameter \"{}\"",
                              key);
      }
      const int64_t val = opt.int_val;
      if (val != 0 &&
          (val < static_cast<int64_t>(ToastStorageOptions::kMinToastThreshold) ||
           val >
               static_cast<int64_t>(ToastStorageOptions::kMaxToastThreshold))) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "value {} for parameter \"{}\" must be 0 or in range [{}, {}]", val,
            key, ToastStorageOptions::kMinToastThreshold,
            ToastStorageOptions::kMaxToastThreshold);
      }
      out.toast_threshold = static_cast<uint32_t>(val);
      continue;
    }

    if (key == "toast_compression") {
      if (is_reset) {
        out.toast_compression = ToastCompression::LZ4;
        continue;
      }

      if (opt.value_kind != ast::TableStorageOption::ValueKind::STRING) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value for parameter \"{}\": expected 'lz4', 'zstd', or "
            "'none'",
            key);
      }
      auto parsed = ToastCodec::ParseCompressionName(opt.str_val);
      if (!parsed.has_value()) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value \"{}\" for parameter \"{}\": expected 'lz4', "
            "'zstd', or 'none'",
            opt.str_val, key);
      }
      out.toast_compression = *parsed;
      continue;
    }

    if (key == "columnar_mode") {
      if (is_reset) {
        out.columnar_mode = ColumnarStorageMode::NONE;
        continue;
      }

      if (opt.value_kind != ast::TableStorageOption::ValueKind::STRING) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value for parameter \"{}\": expected 'none', 'replica', "
            "'tiered', or 'append_only'",
            key);
      }
      const std::string val = to_lower_ascii(opt.str_val);
      if (val == "none") {
        out.columnar_mode = ColumnarStorageMode::NONE;
      } else if (val == "replica") {
        out.columnar_mode = ColumnarStorageMode::REPLICA;
      } else if (val == "tiered") {
        out.columnar_mode = ColumnarStorageMode::TIERED;
      } else if (val == "append_only") {
        out.columnar_mode = ColumnarStorageMode::APPEND_ONLY;
      } else {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value \"{}\" for parameter \"{}\": expected 'none', "
            "'replica', 'tiered', or 'append_only'",
            opt.str_val, key);
      }
      continue;
    }

    if (key == "columnar_order_by") {
      if (is_reset) {
        out.columnar_order_by = std::string{};
        continue;
      }
      if (opt.value_kind != ast::TableStorageOption::ValueKind::STRING) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value for parameter \"{}\": expected non-empty column "
            "list string",
            key);
      }
      std::string_view trimmed(opt.str_val);
      while (!trimmed.empty() &&
             (trimmed.front() == ' ' || trimmed.front() == '\t' ||
              trimmed.front() == '\n' || trimmed.front() == '\r')) {
        trimmed.remove_prefix(1);
      }
      while (!trimmed.empty() &&
             (trimmed.back() == ' ' || trimmed.back() == '\t' ||
              trimmed.back() == '\n' || trimmed.back() == '\r')) {
        trimmed.remove_suffix(1);
      }
      if (trimmed.empty()) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value for parameter \"{}\": expected non-empty column "
            "list string",
            key);
      }
      out.columnar_order_by = opt.str_val;
      continue;
    }

    if (key == "columnar_tier_after") {
      if (is_reset) {
        out.columnar_tier_after = std::string{};
        continue;
      }
      if (opt.value_kind != ast::TableStorageOption::ValueKind::STRING ||
          opt.str_val.empty()) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value for parameter \"{}\": expected non-empty interval "
            "string",
            key);
      }
      out.columnar_tier_after = opt.str_val;
      continue;
    }

    if (key == "columnar_hot_replica") {
      if (is_reset) {
        out.columnar_hot_replica = false;
        continue;
      }
      switch (opt.value_kind) {
        case ast::TableStorageOption::ValueKind::NONE:
          out.columnar_hot_replica = true;
          break;
        case ast::TableStorageOption::ValueKind::BOOLEAN:
          out.columnar_hot_replica = opt.bool_val;
          break;
        case ast::TableStorageOption::ValueKind::INTEGER:
          if (opt.int_val == 1) {
            out.columnar_hot_replica = true;
          } else if (opt.int_val == 0) {
            out.columnar_hot_replica = false;
          } else {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "invalid value \"{}\" for boolean parameter \"{}\"",
                opt.int_val, key);
          }
          break;
        case ast::TableStorageOption::ValueKind::STRING: {
          const std::string val = to_lower_ascii(opt.str_val);
          if (val == "on" || val == "true" || val == "1") {
            out.columnar_hot_replica = true;
          } else if (val == "off" || val == "false" || val == "0") {
            out.columnar_hot_replica = false;
          } else {
            return Status::Errorf(
                SqlState::INVALID_PARAMETER_VALUE,
                "invalid value \"{}\" for boolean parameter \"{}\"",
                opt.str_val, key);
          }
          break;
        }
        case ast::TableStorageOption::ValueKind::FLOAT:
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "invalid value \"{}\" for boolean parameter \"{}\"", opt.str_val,
              key);
      }
      continue;
    }

    if (key == "columnar_tier") {
      if (is_reset) {
        out.columnar_tier = PartitionStorageTier::HOT;
        continue;
      }
      if (opt.value_kind != ast::TableStorageOption::ValueKind::STRING) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value for parameter \"{}\": expected 'hot' or 'cold'",
            key);
      }
      const std::string val = to_lower_ascii(opt.str_val);
      if (val == "hot") {
        out.columnar_tier = PartitionStorageTier::HOT;
      } else if (val == "cold") {
        out.columnar_tier = PartitionStorageTier::COLD;
      } else {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value \"{}\" for parameter \"{}\": expected 'hot' or "
            "'cold'",
            opt.str_val, key);
      }
      continue;
    }

    if (key == "partition_interval") {
      if (is_reset) {
        out.partition_interval = std::string{};
        continue;
      }
      if (opt.value_kind == ast::TableStorageOption::ValueKind::STRING) {
        if (opt.str_val.empty()) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "invalid value for parameter \"{}\": expected non-empty interval "
              "or positive integer",
              key);
        }
        out.partition_interval = opt.str_val;
      } else if (opt.value_kind ==
                 ast::TableStorageOption::ValueKind::INTEGER) {
        if (opt.int_val <= 0) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "invalid value for parameter \"{}\": must be strictly positive",
              key);
        }
        out.partition_interval = std::to_string(opt.int_val);
      } else {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value for parameter \"{}\": expected interval string or "
            "positive integer",
            key);
      }
      continue;
    }

    if (key == "retention") {
      if (is_reset) {
        out.retention = std::string{};
        continue;
      }
      if (opt.value_kind != ast::TableStorageOption::ValueKind::STRING ||
          opt.str_val.empty()) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value for parameter \"{}\": expected non-empty interval "
            "string",
            key);
      }
      out.retention = opt.str_val;
      continue;
    }

    if (key == "partition_precreate") {
      if (is_reset) {
        out.partition_precreate = 2u;
        continue;
      }
      int64_t val = -1;
      if (opt.value_kind == ast::TableStorageOption::ValueKind::INTEGER) {
        val = opt.int_val;
      } else if (opt.value_kind == ast::TableStorageOption::ValueKind::STRING) {
        std::string_view trimmed(opt.str_val);
        while (!trimmed.empty() &&
               (trimmed.front() == ' ' || trimmed.front() == '\t' ||
                trimmed.front() == '\n' || trimmed.front() == '\r')) {
          trimmed.remove_prefix(1);
        }
        while (!trimmed.empty() &&
               (trimmed.back() == ' ' || trimmed.back() == '\t' ||
                trimmed.back() == '\n' || trimmed.back() == '\r')) {
          trimmed.remove_suffix(1);
        }
        if (trimmed.empty()) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "invalid value \"{}\" for integer parameter \"{}\"", opt.str_val,
              key);
        }
        const char* begin = trimmed.data();
        const char* end = begin + trimmed.size();
        const auto [ptr, ec] = std::from_chars(begin, end, val, 10);
        if (ec != std::errc{} || ptr != end) {
          return Status::Errorf(
              SqlState::INVALID_PARAMETER_VALUE,
              "invalid value \"{}\" for integer parameter \"{}\"", opt.str_val,
              key);
        }
      } else {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid value for parameter \"{}\": expected integer in [0, 32]",
            key);
      }
      if (val < 0 || val > 32) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "value {} out of bounds for parameter \"{}\" (valid range: 0..32)",
            val, key);
      }
      out.partition_precreate = static_cast<uint32_t>(val);
      continue;
    }

    return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                          "unrecognized parameter \"{}\"", key);
  }

  // Validate cross-option consistency (`22023`) BEFORE checking Stage 1A
  // feature activation gates (`0A000`) so contradictory parameter combinations
  // always report `INVALID_PARAMETER_VALUE`.
  if (!is_reset && out.columnar_replica.has_value() &&
      out.columnar_mode.has_value()) {
    const bool want_replica = *out.columnar_replica;
    const ColumnarStorageMode mode = *out.columnar_mode;
    const bool consistent =
        (want_replica && mode == ColumnarStorageMode::REPLICA) ||
        (!want_replica && mode == ColumnarStorageMode::NONE);
    if (!consistent) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "conflicting options: columnar_replica = {} cannot be combined with "
          "columnar_mode = '{}'",
          want_replica ? "on" : "off", ColumnarStorageModeName(mode));
    }
  }

  // Explicit runtime activation gates (`SQLSTATE 0A000`) for future stages
  // whose wire schema and syntax are already locked (`columnar_order_by` is
  // active in Stage 2A; `TIERED` and `APPEND_ONLY` activate in Stages 2B/2C).
  if ((out.columnar_mode.has_value() &&
       *out.columnar_mode == ColumnarStorageMode::TIERED) ||
      out.columnar_tier_after.has_value() ||
      out.columnar_hot_replica.has_value() || out.columnar_tier.has_value()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "tiered columnar storage requires Stage 2B");
  }
  if (out.columnar_mode.has_value() &&
      *out.columnar_mode == ColumnarStorageMode::APPEND_ONLY) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "append_only (USING pax) storage requires Stage 2C");
  }

  return out;
}

Result<std::pair<std::vector<uint32_t>, std::vector<bool>>>
Binder::ResolveColumnarOrderBySpec(std::string_view raw_spec,
                                   std::span<const ColumnDef> columns) {
  auto is_ws = [](char c) noexcept {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
  };
  auto skip_ws = [&](size_t& pos) noexcept {
    while (pos < raw_spec.size() && is_ws(raw_spec[pos])) {
      ++pos;
    }
  };
  auto is_unquoted_ident_start = [](unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_' ||
           c >= 0x80u;
  };
  auto is_unquoted_ident_cont = [](unsigned char c) noexcept {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') || c == '_' || c == '$' || c >= 0x80u;
  };

  size_t pos = 0;
  skip_ws(pos);
  if (pos >= raw_spec.size()) {
    return Status::Error(
        SqlState::INVALID_PARAMETER_VALUE,
        "invalid columnar_order_by specification: empty column list");
  }

  std::vector<uint32_t> col_ids;
  std::vector<bool> desc_flags;
  ankerl::unordered_dense::set<uint32_t> seen_col_ids;

  for (;;) {
    skip_ws(pos);
    if (pos >= raw_spec.size() || raw_spec[pos] == ',') {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "invalid columnar_order_by specification \"{}\": empty item",
          raw_spec);
    }

    // Parse `<identifier>` (either double-quoted or PG unquoted lowercase).
    std::string ident;
    if (raw_spec[pos] == '"') {
      ++pos;
      bool closed = false;
      while (pos < raw_spec.size()) {
        if (raw_spec[pos] == '"') {
          if (pos + 1 < raw_spec.size() && raw_spec[pos + 1] == '"') {
            ident.push_back('"');
            pos += 2;
            continue;
          }
          ++pos;
          closed = true;
          break;
        }
        ident.push_back(raw_spec[pos++]);
      }
      if (!closed || ident.empty()) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid columnar_order_by specification \"{}\": malformed quoted "
            "identifier",
            raw_spec);
      }
    } else {
      const unsigned char first = static_cast<unsigned char>(raw_spec[pos]);
      if (!is_unquoted_ident_start(first)) {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid columnar_order_by specification \"{}\": invalid "
            "identifier",
            raw_spec);
      }
      while (pos < raw_spec.size()) {
        const unsigned char c = static_cast<unsigned char>(raw_spec[pos]);
        if (!is_unquoted_ident_cont(c)) {
          break;
        }
        ident.push_back(text_utils::ToLowerAscii(raw_spec[pos++]));
      }
    }

    // Parse optional direction token (`ASC` | `DESC`), rejecting any trailing
    // tokens such as `NULLS FIRST` or extra words.
    skip_ws(pos);
    bool is_desc = false;
    if (pos < raw_spec.size() && raw_spec[pos] != ',') {
      const size_t dir_start = pos;
      while (pos < raw_spec.size() && !is_ws(raw_spec[pos]) &&
             raw_spec[pos] != ',') {
        ++pos;
      }
      std::string dir_lower;
      dir_lower.reserve(pos - dir_start);
      for (size_t k = dir_start; k < pos; ++k) {
        dir_lower.push_back(text_utils::ToLowerAscii(raw_spec[k]));
      }
      if (dir_lower == "asc") {
        is_desc = false;
      } else if (dir_lower == "desc") {
        is_desc = true;
      } else {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid columnar_order_by specification \"{}\": expected ASC or "
            "DESC, got \"{}\"",
            raw_spec, raw_spec.substr(dir_start, pos - dir_start));
      }

      skip_ws(pos);
      if (pos < raw_spec.size() && raw_spec[pos] != ',') {
        return Status::Errorf(
            SqlState::INVALID_PARAMETER_VALUE,
            "invalid columnar_order_by specification \"{}\": unexpected "
            "trailing token",
            raw_spec);
      }
    }

    // Resolve column against table schema and validate uniqueness + type.
    // Explicitly skip hidden system `_rowid` so keyless tables cannot store
    // `_rowid` in `order_by_col_ids` (which would become dangling after `ADD
    // PRIMARY KEY` removes `_rowid`).
    const ColumnDef* matched_col = nullptr;
    for (const ColumnDef& col : columns) {
      if (col.name == Catalog::kHiddenRowIdColumnName) {
        continue;
      }
      if (col.name == ident) {
        matched_col = &col;
        break;
      }
    }
    if (matched_col == nullptr) {
      return Status::Errorf(SqlState::UNDEFINED_COLUMN,
                            "column \"{}\" does not exist", ident);
    }

    if (!seen_col_ids.insert(matched_col->col_id).second) {
      return Status::Errorf(SqlState::INVALID_PARAMETER_VALUE,
                            "duplicate column \"{}\" in columnar_order_by",
                            matched_col->name);
    }

    if (!IsColumnarOrderByType(matched_col->type)) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "column \"{}\" of type {} cannot be used in columnar_order_by",
          matched_col->name, matched_col->type.Name());
    }

    if (col_ids.size() >= kMaxColumnarOrderByColumns) {
      return Status::Errorf(
          SqlState::INVALID_PARAMETER_VALUE,
          "columnar_order_by supports at most {} columns",
          kMaxColumnarOrderByColumns);
    }

    col_ids.push_back(matched_col->col_id);
    desc_flags.push_back(is_desc);

    if (pos >= raw_spec.size()) {
      break;
    }
    // Consume separating comma and continue to next item.
    ++pos;
  }

  return std::make_pair(std::move(col_ids), std::move(desc_flags));
}

}  // namespace rocksql
