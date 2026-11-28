// =============================================================================
// binder/binder.cpp — SQL Semantic Binding, Name Resolution & Coercion Rules
// =============================================================================

#include "binder/binder.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace rocksql {
namespace {

uint64_t NextBoundSubqueryId() noexcept {
  static std::atomic<uint64_t> next_id{1};
  return next_id.fetch_add(1, std::memory_order_relaxed);
}

std::unique_ptr<BoundSelect> CloneBoundSelect(const BoundSelect& src);

std::unique_ptr<BoundTableRef> CloneBoundTableRef(const BoundTableRef& ref) {
  switch (ref.kind) {
    case BoundTableRefKind::BASE_TABLE: {
      const auto& b = static_cast<const BoundBaseTableRef&>(ref);
      return std::make_unique<BoundBaseTableRef>(b.table, b.alias,
                                                 b.col_offset);
    }
    case BoundTableRefKind::VIRTUAL_TABLE: {
      const auto& v = static_cast<const BoundVirtualTableRef&>(ref);
      return std::make_unique<BoundVirtualTableRef>(v.virtual_kind,
                                                    v.table_name, v.alias,
                                                    v.col_offset);
    }
    case BoundTableRefKind::SUBQUERY: {
      const auto& s = static_cast<const BoundSubqueryTableRef&>(ref);
      return std::make_unique<BoundSubqueryTableRef>(
          s.subquery ? CloneBoundSelect(*s.subquery) : nullptr, s.alias,
          s.col_names, s.col_offset);
    }
    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(ref);
      return std::make_unique<BoundJoinRef>(
          j.join_type, j.left ? CloneBoundTableRef(*j.left) : nullptr,
          j.right ? CloneBoundTableRef(*j.right) : nullptr,
          j.condition ? j.condition->Clone() : nullptr);
    }
    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(ref);
      std::vector<std::unique_ptr<BoundExpr>> cloned_args;
      cloned_args.reserve(tf.args.size());
      for (const auto& a : tf.args) {
        cloned_args.push_back(a ? a->Clone() : nullptr);
      }
      return std::make_unique<BoundTableFuncRef>(
          tf.func_name, std::move(cloned_args), tf.alias, tf.col_name,
          tf.col_type, tf.col_offset);
    }
  }
  return nullptr;
}

std::unique_ptr<BoundSelect> CloneBoundSelect(const BoundSelect& src) {
  auto copy = std::make_unique<BoundSelect>();
  copy->set_op = src.set_op;
  copy->set_left = src.set_left ? CloneBoundSelect(*src.set_left) : nullptr;
  copy->set_right = src.set_right ? CloneBoundSelect(*src.set_right) : nullptr;
  copy->values_rows.reserve(src.values_rows.size());
  for (const auto& row : src.values_rows) {
    std::vector<std::unique_ptr<BoundExpr>> cloned_row;
    cloned_row.reserve(row.size());
    for (const auto& cell : row) {
      cloned_row.push_back(cell ? cell->Clone() : nullptr);
    }
    copy->values_rows.push_back(std::move(cloned_row));
  }
  copy->table = src.table;
  copy->from_ref = src.from_ref ? CloneBoundTableRef(*src.from_ref) : nullptr;

  copy->select_list.reserve(src.select_list.size());
  for (const BoundSelectItem& item : src.select_list) {
    copy->select_list.push_back(BoundSelectItem{
        item.name,
        item.expr ? item.expr->Clone() : nullptr,
    });
  }

  copy->where_expr = src.where_expr ? src.where_expr->Clone() : nullptr;
  copy->is_distinct = src.is_distinct;

  copy->group_by.reserve(src.group_by.size());
  for (const auto& gb : src.group_by) {
    copy->group_by.push_back(gb ? gb->Clone() : nullptr);
  }

  copy->aggregates.reserve(src.aggregates.size());
  for (const auto& agg : src.aggregates) {
    copy->aggregates.push_back(agg ? agg->CloneAgg() : nullptr);
  }

  copy->having_expr = src.having_expr ? src.having_expr->Clone() : nullptr;

  copy->order_by.reserve(src.order_by.size());
  for (const BoundOrderByItem& ob : src.order_by) {
    copy->order_by.push_back(BoundOrderByItem{
        ob.expr ? ob.expr->Clone() : nullptr,
        ob.is_desc,
        ob.nulls_first,
    });
  }

  copy->limit = src.limit;
  copy->offset = src.offset;
  return copy;
}

// Tracks positional query parameter ($1..$n) types across binding passes.
//   - `param_types[i]` stores the current type for parameter `$(i + 1)` (with
//     `SQL_NULL` denoting an unspecified hint or unresolved slot).
//   - `hinted[i]` is true when the caller provided a concrete type hint so
//     contextual inference never silently overrides caller-specified types.
//   - `needs_rebind` becomes true whenever an unhinted parameter transitions
//     from `SQL_NULL` to a concrete type or widens along `CommonSuperType`,
//     triggering another binding pass so every occurrence of `$k` and its
//     enclosing operators/casts are built with the converged final type.
struct ParamBindState {
  std::vector<LogicalType> param_types;
  std::vector<bool> hinted;
  std::vector<bool> referenced;
  uint32_t max_referenced_idx = 0;
  bool needs_rebind = false;

  Status EnsureSlot(uint32_t param_idx) {
    if (param_idx == 0) {
      return Status::Error(SqlState::SYNTAX_ERROR, "there is no parameter $0");
    }
    if (param_idx > max_referenced_idx) {
      max_referenced_idx = param_idx;
    }
    if (param_idx > param_types.size()) {
      param_types.resize(param_idx, LogicalType{TypeId::SQL_NULL});
      hinted.resize(param_idx, false);
      referenced.resize(param_idx, false);
    }
    referenced[param_idx - 1] = true;
    return Status::Ok();
  }

  LogicalType CurrentType(uint32_t param_idx) const noexcept {
    if (param_idx == 0 || param_idx > param_types.size()) {
      return LogicalType{TypeId::SQL_NULL};
    }
    return param_types[param_idx - 1];
  }

  void InferOrWiden(uint32_t param_idx, LogicalType target,
                    bool allow_widen = true) {
    if (param_idx == 0 || target.id == TypeId::SQL_NULL ||
        target.id == TypeId::INVALID) {
      return;
    }
    if (!EnsureSlot(param_idx).ok()) {
      return;
    }

    const size_t slot = param_idx - 1;
    if (hinted[slot]) {
      return;
    }

    const LogicalType cur = param_types[slot];
    if (cur.id == TypeId::SQL_NULL) {
      param_types[slot] = target;
      needs_rebind = true;
      return;
    }

    if (!allow_widen || cur == target) {
      return;
    }

    const LogicalType merged = CommonSuperType(cur, target);
    if (merged.id != TypeId::INVALID && merged != cur) {
      param_types[slot] = merged;
      needs_rebind = true;
    }
  }
};

// Returns the number of user-visible columns in `table`.
// When a table was created without an explicit PRIMARY KEY, `Catalog` appends
// a hidden `_rowid` (`INT8 NOT NULL`) column at the end of `table.columns`.
// User-facing SQL operations (`SELECT *`, `INSERT` without column list, and
// direct column lookups) operate exclusively over `[0, UserColumnCount - 1]`.
uint32_t UserColumnCount(const TableCatalogEntry& table) noexcept {
  const size_t total = table.columns.size();
  if (table.has_hidden_rowid && total > 0) {
    return static_cast<uint32_t>(total - 1);
  }
  return static_cast<uint32_t>(total);
}

std::string NormalizeSchemaName(std::string_view schema) {
  return schema.empty() ? std::string(Catalog::kDefaultSchema)
                        : std::string(schema);
}

struct BoundRelationColumn {
  std::string name;
  LogicalType type;
};

// Single relation entry within a `FROM` / `UPDATE` / `DELETE` binding scope
// (either a catalog base table or a bound derived table / CTE).
// Its user-visible columns occupy flat indices `[col_offset, col_offset +
// columns.size() - 1]` in the combined `FROM` row schema.
struct TableBinding {
  std::string schema_name;
  std::string table_name;
  std::string alias;
  uint32_t col_offset = 0;
  std::vector<BoundRelationColumn> columns;
};

// Single unqualified-visible output column in a `FROM` scope.
// Base tables, subqueries, and `ON`/`CROSS` joins expose each underlying
// column directly, whereas `JOIN ... USING (c1, ...)` coalesces matched common
// columns once in PostgreSQL `USING` order while keeping all raw `TableBinding`s
// in `BindContext::tables` so qualified `t.col` and `t.*` still see each side.
struct OutputColumnBinding {
  std::string name;
  std::shared_ptr<const BoundExpr> expr;
};

struct CteScope;

// Active binding scope holding 0, 1, or N joined relation bindings plus
// aggregation rules for the current SQL clause:
//   - `allow_aggregates`: true only in `SELECT` target list, `HAVING`, and
//     `ORDER BY`; false in `JOIN ON`, `WHERE`, `GROUP BY`, `LIMIT`, `OFFSET`,
//     and DML clauses (`42803` on violation).
//   - `inside_aggregate`: prevents nested aggregates like `SUM(COUNT(*))` (`42803`).
//   - `collected_aggs`: optional sink deduplicating every `BoundAggExpr` seen
//     across `SELECT`, `HAVING`, and `ORDER BY` into `BoundSelect::aggregates`.
//   - `parent`: optional enclosing `BindContext` for correlated subqueries.
//   - `cte_scope` / `catalog`: lexical CTE and catalog context inherited by
//     expression subqueries (`EXISTS`, `IN`, scalar).
struct BindContext {
  std::vector<TableBinding> tables;
  std::vector<OutputColumnBinding> columns;
  uint32_t total_user_cols = 0;
  bool allow_aggregates = false;
  bool inside_aggregate = false;
  std::vector<std::unique_ptr<BoundAggExpr>>* collected_aggs = nullptr;
  ParamBindState* params = nullptr;
  const BindContext* parent = nullptr;
  const CteScope* cte_scope = nullptr;
  const Catalog* catalog = nullptr;
};

std::string_view EffectiveBindingName(const TableBinding& b) noexcept {
  return !b.alias.empty() ? std::string_view(b.alias)
                          : std::string_view(b.table_name);
}

std::vector<BoundRelationColumn> MakeBaseTableColumns(
    const TableCatalogEntry& table) {
  const uint32_t user_col_count = UserColumnCount(table);
  std::vector<BoundRelationColumn> cols;
  cols.reserve(user_col_count);
  for (uint32_t i = 0; i < user_col_count; ++i) {
    cols.push_back(
        BoundRelationColumn{table.columns[i].name, table.columns[i].type});
  }
  return cols;
}

std::vector<BoundRelationColumn> MakeVirtualTableColumns(
    VirtualTableKind kind) {
  const VirtualTableInfo& info = GetVirtualTableInfo(kind);
  std::vector<BoundRelationColumn> cols;
  cols.reserve(info.columns.size());
  for (const VirtualColumnDef& col : info.columns) {
    cols.push_back(BoundRelationColumn{std::string(col.name), col.type});
  }
  return cols;
}

// Rejects DML and DDL mutations targeting `pg_catalog.*` (or unqualified
// virtual system tables not shadowed by a user table in `public`).
Status RejectVirtualCatalogWrite(const Catalog& catalog,
                                   std::string_view schema,
                                   std::string_view table_name,
                                   std::string_view action) {
  if (schema == "pg_catalog") {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot " + std::string(action) + " system catalog relation \"pg_catalog." +
            std::string(table_name) + "\"");
  }
  if (schema.empty() && !catalog.GetTable("public", table_name).ok() &&
      LookupVirtualCatalogTable(table_name).has_value()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot " + std::string(action) + " system catalog relation \"" +
            std::string(table_name) + "\"");
  }
  return Status::Ok();
}

// Resolves a constant string literal in `'...'::regclass` to a PostgreSQL OID:
//   - Numeric text (`'16385'`) parses directly as `INT8`.
//   - Optional `schema.` prefix + relation name (table, secondary index, or
//     `<tbl>_pkey`) resolves against `Catalog`.
Result<int64_t> ResolveRegclassLiteral(std::string_view raw,
                                       const Catalog* catalog) {
  std::string_view trimmed = raw;
  while (!trimmed.empty() &&
         (trimmed.front() == ' ' || trimmed.front() == '\t')) {
    trimmed.remove_prefix(1);
  }
  while (!trimmed.empty() &&
         (trimmed.back() == ' ' || trimmed.back() == '\t')) {
    trimmed.remove_suffix(1);
  }

  auto numeric_res = Value::ParseFromText(LogicalType{TypeId::INT8}, trimmed);
  if (numeric_res.ok()) {
    return numeric_res.value().GetInt8();
  }

  if (catalog == nullptr) {
    return Status::Error(SqlState::UNDEFINED_TABLE,
                         "relation \"" + std::string(raw) + "\" does not exist");
  }

  // Split optional `schema.` qualifier outside double quotes and normalize
  // unquoted PostgreSQL identifiers to ASCII lowercase.
  auto parse_ident = [](std::string_view s) -> std::string {
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
      return std::string(s.substr(1, s.size() - 2));
    }
    std::string out;
    out.reserve(s.size());
    for (char ch : s) {
      out.push_back((ch >= 'A' && ch <= 'Z') ? static_cast<char>(ch - 'A' + 'a')
                                             : ch);
    }
    return out;
  };

  std::string schema;
  std::string rel;
  bool in_quotes = false;
  size_t dot_pos = std::string_view::npos;
  for (size_t i = 0; i < trimmed.size(); ++i) {
    if (trimmed[i] == '"') {
      in_quotes = !in_quotes;
    } else if (trimmed[i] == '.' && !in_quotes) {
      dot_pos = i;
      break;
    }
  }
  if (dot_pos != std::string_view::npos) {
    schema = parse_ident(trimmed.substr(0, dot_pos));
    rel = parse_ident(trimmed.substr(dot_pos + 1));
  } else {
    rel = parse_ident(trimmed);
  }

  if (auto tbl = catalog->GetTable(schema, rel); tbl.ok()) {
    return PgTableOid(tbl.value()->table_id);
  }
  if (auto idx = catalog->GetIndex(schema, rel); idx.ok()) {
    return PgIndexOid(idx.value().index_id);
  }
  constexpr std::string_view kPkeySuffix = "_pkey";
  if (rel.size() > kPkeySuffix.size() &&
      std::string_view(rel).ends_with(kPkeySuffix)) {
    std::string_view stem(rel.data(), rel.size() - kPkeySuffix.size());
    if (auto tbl = catalog->GetTable(schema, stem);
        tbl.ok() && HasExplicitPrimaryKey(*tbl.value())) {
      return PgPkIndexOid(tbl.value()->table_id);
    }
  }

  return Status::Error(SqlState::UNDEFINED_TABLE,
                       "relation \"" + std::string(raw) + "\" does not exist");
}

// Registers a table binding in `ctx`, rejecting duplicate effective table
// names or aliases in the same `FROM` scope with SQLSTATE `42712` (matching PG).
Status AddTableBinding(BindContext* ctx, TableBinding binding) {
  const std::string_view eff_name = EffectiveBindingName(binding);
  for (const TableBinding& existing : ctx->tables) {
    if (EffectiveBindingName(existing) == eff_name) {
      return Status::Error(
          SqlState::DUPLICATE_ALIAS,
          "table name \"" + std::string(eff_name) +
              "\" specified more than once");
    }
  }
  ctx->total_user_cols += static_cast<uint32_t>(binding.columns.size());
  ctx->tables.push_back(std::move(binding));
  return Status::Ok();
}

// Registers a base-table, CTE, or derived-table binding in `ctx` and populates
// its visible columns into `ctx->columns` for unqualified lookup and `*`.
Status AddRelationBinding(BindContext* ctx, TableBinding binding) {
  std::vector<OutputColumnBinding> out_cols;
  out_cols.reserve(binding.columns.size());
  for (uint32_t i = 0; i < static_cast<uint32_t>(binding.columns.size()); ++i) {
    const BoundRelationColumn& col = binding.columns[i];
    out_cols.push_back(OutputColumnBinding{
        col.name,
        std::make_shared<BoundColumnRefExpr>(binding.col_offset + i, col.type,
                                             col.name),
    });
  }

  Status st = AddTableBinding(ctx, std::move(binding));
  if (!st.ok()) {
    return st;
  }

  for (OutputColumnBinding& col : out_cols) {
    ctx->columns.push_back(std::move(col));
  }
  return Status::Ok();
}

// Checks whether a `[schema.][table.]` qualifier matches `binding` following
// PostgreSQL scoping:
//   - When `binding` has an alias `AS a`, ONLY `a.col` (with NO schema prefix)
//     matches; the underlying table name and `schema.a` are shadowed.
//   - Otherwise, `table_qual` must match `binding.table_name` and optional
//     `schema_qual` must match `binding.schema_name`.
bool MatchesTableQualifier(std::string_view schema_qual,
                           std::string_view table_qual,
                           const TableBinding& binding) noexcept {
  if (!binding.alias.empty()) {
    return schema_qual.empty() && table_qual == binding.alias;
  }
  if (table_qual != binding.table_name) {
    return false;
  }
  return schema_qual.empty() || schema_qual == binding.schema_name;
}

Result<const TableBinding*> ResolveTableBinding(std::string_view schema_qual,
                                                std::string_view table_qual,
                                                const BindContext& ctx) {
  const std::string ref_name =
      schema_qual.empty()
          ? std::string(table_qual)
          : std::string(schema_qual) + "." + std::string(table_qual);

  const TableBinding* match = nullptr;
  for (const TableBinding& b : ctx.tables) {
    if (MatchesTableQualifier(schema_qual, table_qual, b)) {
      if (match != nullptr) {
        return Status::Error(
            SqlState::DUPLICATE_ALIAS,
            "table reference \"" + ref_name + "\" is ambiguous");
      }
      match = &b;
    }
  }

  if (match == nullptr) {
    return Status::Error(
        SqlState::UNDEFINED_TABLE,
        "missing FROM-clause entry for table \"" + ref_name + "\"");
  }
  return match;
}

// Rewrites an unqualified outer `OutputColumnBinding::expr` (a direct
// `BoundColumnRefExpr`, or a `CAST`/`COALESCE` produced by `JOIN ... USING`)
// into `BoundOuterColRefExpr` at correlation depth `outer_depth`.
std::unique_ptr<BoundExpr> LiftExprForOuterDepth(const BoundExpr& expr,
                                                 uint32_t outer_depth) {
  switch (expr.kind) {
    case BoundExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(expr);
      return std::make_unique<BoundOuterColRefExpr>(
          outer_depth, ref.col_idx, ref.return_type, ref.col_name);
    }

    case BoundExprKind::CAST: {
      const auto& c = static_cast<const BoundCastExpr&>(expr);
      return std::make_unique<BoundCastExpr>(
          c.arg ? LiftExprForOuterDepth(*c.arg, outer_depth) : nullptr,
          c.return_type);
    }

    case BoundExprKind::COALESCE: {
      const auto& co = static_cast<const BoundCoalesceExpr&>(expr);
      std::vector<std::unique_ptr<BoundExpr>> args;
      args.reserve(co.args.size());
      for (const auto& a : co.args) {
        args.push_back(a ? LiftExprForOuterDepth(*a, outer_depth) : nullptr);
      }
      return std::make_unique<BoundCoalesceExpr>(co.return_type,
                                                 std::move(args));
    }

    default:
      return expr.Clone();
  }
}

// Resolves a qualified (`t.col` / `s.t.col`) or unqualified (`col`) column
// reference across `ctx`, walking `ctx.parent` outward when not found in the
// local scope (emitting `BoundOuterColRefExpr` for outer correlations).
// Returns `42P01` on unknown qualifier, `42702` on ambiguous column
// references, and `42703` on missing or hidden `_rowid`.
Result<std::unique_ptr<BoundExpr>> ResolveColumnRef(
    const ast::ColumnRefExpr& col_ref, const BindContext& ctx) {
  if (!col_ref.schema_name.empty() || !col_ref.table_name.empty()) {
    std::optional<Status> innermost_table_err;
    const BindContext* cur = &ctx;
    uint32_t depth = 0;

    while (cur != nullptr) {
      auto b_res =
          ResolveTableBinding(col_ref.schema_name, col_ref.table_name, *cur);
      if (!b_res.ok()) {
        if (!innermost_table_err.has_value()) {
          innermost_table_err = b_res.status();
        }
        // Only walk outward when no matching table existed in this scope;
        // duplicate/ambiguous table references fail immediately.
        if (b_res.status().sql_state() == SqlState::UNDEFINED_TABLE &&
            cur->parent != nullptr) {
          cur = cur->parent;
          ++depth;
          continue;
        }
        return *innermost_table_err;
      }

      // Matching table found in `cur`: column errors here MUST NOT fall back
      // to shadowed outer tables of the same alias.
      const TableBinding& b = *b_res.value();
      std::optional<uint32_t> matched_idx;
      for (uint32_t i = 0; i < static_cast<uint32_t>(b.columns.size()); ++i) {
        if (b.columns[i].name != col_ref.column_name) {
          continue;
        }
        if (matched_idx.has_value()) {
          return Status::Error(
              SqlState::AMBIGUOUS_COLUMN,
              "column reference \"" + col_ref.column_name + "\" is ambiguous");
        }
        matched_idx = i;
      }
      if (!matched_idx.has_value()) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column " + col_ref.table_name + "." + col_ref.column_name +
                " does not exist");
      }

      const BoundRelationColumn& col = b.columns[*matched_idx];
      if (depth == 0) {
        return std::make_unique<BoundColumnRefExpr>(b.col_offset + *matched_idx,
                                                    col.type, col.name);
      }
      return std::make_unique<BoundOuterColRefExpr>(
          depth, b.col_offset + *matched_idx, col.type, col.name);
    }

    return *innermost_table_err;
  }

  const BindContext* cur = &ctx;
  uint32_t depth = 0;
  while (cur != nullptr) {
    const OutputColumnBinding* matched_col = nullptr;
    for (const OutputColumnBinding& col : cur->columns) {
      if (col.name != col_ref.column_name) {
        continue;
      }
      if (matched_col != nullptr) {
        return Status::Error(
            SqlState::AMBIGUOUS_COLUMN,
            "column reference \"" + col_ref.column_name + "\" is ambiguous");
      }
      matched_col = &col;
    }

    if (matched_col != nullptr) {
      if (depth == 0) {
        return matched_col->expr->Clone();
      }
      return LiftExprForOuterDepth(*matched_col->expr, depth);
    }

    cur = cur->parent;
    ++depth;
  }

  return Status::Error(
      SqlState::UNDEFINED_COLUMN,
      "column \"" + col_ref.column_name + "\" does not exist");
}

// Checks whether an explicit `CAST(src AS dst)` / `src::dst` conversion is
// implemented by `Value::CastTo` in M1.
bool IsExplicitCastSupported(LogicalType src, LogicalType dst) noexcept {
  if (src.id == TypeId::INVALID || dst.id == TypeId::INVALID ||
      dst.id == TypeId::SQL_NULL) {
    return false;
  }

  if (src.id == TypeId::SQL_NULL || src.id == dst.id) {
    return true;
  }

  // Every concrete type formats to TEXT via PG text output, and TEXT parses
  // into any concrete M1 type via `Value::ParseFromText`.
  if (dst.id == TypeId::TEXT || src.id == TypeId::TEXT) {
    return true;
  }

  switch (src.id) {
    case TypeId::BOOLEAN:
      return dst.id == TypeId::INT4 || dst.id == TypeId::INT8;

    case TypeId::INT4:
    case TypeId::INT8:
      return dst.id == TypeId::INT4 || dst.id == TypeId::INT8 ||
             dst.id == TypeId::FLOAT8 || dst.id == TypeId::BOOLEAN ||
             dst.id == TypeId::NUMERIC;

    case TypeId::FLOAT8:
      return dst.id == TypeId::INT4 || dst.id == TypeId::INT8 ||
             dst.id == TypeId::NUMERIC;

    case TypeId::NUMERIC:
      return dst.id == TypeId::INT4 || dst.id == TypeId::INT8 ||
             dst.id == TypeId::FLOAT8 || dst.id == TypeId::NUMERIC;

    case TypeId::DATE:
      return dst.id == TypeId::TIMESTAMP;

    case TypeId::TIMESTAMP:
      return dst.id == TypeId::DATE;

    case TypeId::TEXT:
    case TypeId::SQL_NULL:
    case TypeId::INVALID:
      return false;
  }

  return false;
}

// True when `ast_expr` is an unbound SQL string literal (`'...'`).
// PostgreSQL treats bare string literals as `unknown` type so they can coerce
// implicitly to typed columns in `INSERT` values and binary comparisons.
bool IsStringLiteral(const ast::Expr& ast_expr) noexcept {
  if (ast_expr.kind != ast::ExprKind::LITERAL) {
    return false;
  }
  const auto& lit = static_cast<const ast::LiteralExpr&>(ast_expr);
  return !lit.value.IsNull() && lit.value.Type().id == TypeId::TEXT;
}

// Wraps `expr` in `BoundCastExpr` when its type differs from `target_type`.
std::unique_ptr<BoundExpr> EnsureCast(std::unique_ptr<BoundExpr> expr,
                                      LogicalType target_type) {
  if (expr->return_type == target_type ||
      target_type.id == TypeId::SQL_NULL) {
    return expr;
  }
  return std::make_unique<BoundCastExpr>(std::move(expr), target_type);
}

BinaryOp TranslateBinaryOp(ast::BinaryOp op) noexcept {
  switch (op) {
    case ast::BinaryOp::ADD:
      return BinaryOp::ADD;
    case ast::BinaryOp::SUB:
      return BinaryOp::SUB;
    case ast::BinaryOp::MUL:
      return BinaryOp::MUL;
    case ast::BinaryOp::DIV:
      return BinaryOp::DIV;
    case ast::BinaryOp::MOD:
      return BinaryOp::MOD;
    case ast::BinaryOp::EQ:
      return BinaryOp::EQ;
    case ast::BinaryOp::NEQ:
      return BinaryOp::NEQ;
    case ast::BinaryOp::LT:
      return BinaryOp::LT;
    case ast::BinaryOp::LE:
      return BinaryOp::LTE;
    case ast::BinaryOp::GT:
      return BinaryOp::GT;
    case ast::BinaryOp::GE:
      return BinaryOp::GTE;
    case ast::BinaryOp::CONCAT:
      return BinaryOp::CONCAT;
    case ast::BinaryOp::LIKE:
      return BinaryOp::LIKE;
    case ast::BinaryOp::ILIKE:
      return BinaryOp::ILIKE;
    case ast::BinaryOp::REGEX_MATCH:
      return BinaryOp::REGEX_MATCH;
    case ast::BinaryOp::REGEX_NOT_MATCH:
      return BinaryOp::REGEX_NOT_MATCH;
    case ast::BinaryOp::REGEX_IMATCH:
      return BinaryOp::REGEX_IMATCH;
    case ast::BinaryOp::REGEX_NOT_IMATCH:
      return BinaryOp::REGEX_NOT_IMATCH;
    case ast::BinaryOp::IS_DISTINCT_FROM:
      return BinaryOp::IS_DISTINCT_FROM;
    case ast::BinaryOp::IS_NOT_DISTINCT_FROM:
      return BinaryOp::IS_NOT_DISTINCT_FROM;
  }
  return BinaryOp::EQ;
}

bool IsComparisonOp(ast::BinaryOp op) noexcept {
  switch (op) {
    case ast::BinaryOp::EQ:
    case ast::BinaryOp::NEQ:
    case ast::BinaryOp::LT:
    case ast::BinaryOp::LE:
    case ast::BinaryOp::GT:
    case ast::BinaryOp::GE:
    case ast::BinaryOp::IS_DISTINCT_FROM:
    case ast::BinaryOp::IS_NOT_DISTINCT_FROM:
      return true;
    case ast::BinaryOp::ADD:
    case ast::BinaryOp::SUB:
    case ast::BinaryOp::MUL:
    case ast::BinaryOp::DIV:
    case ast::BinaryOp::MOD:
    case ast::BinaryOp::CONCAT:
    case ast::BinaryOp::LIKE:
    case ast::BinaryOp::ILIKE:
    case ast::BinaryOp::REGEX_MATCH:
    case ast::BinaryOp::REGEX_NOT_MATCH:
    case ast::BinaryOp::REGEX_IMATCH:
    case ast::BinaryOp::REGEX_NOT_IMATCH:
      return false;
  }
  return false;
}

std::string BinaryOpSymbol(ast::BinaryOp op) {
  switch (op) {
    case ast::BinaryOp::ADD:
      return "+";
    case ast::BinaryOp::SUB:
      return "-";
    case ast::BinaryOp::MUL:
      return "*";
    case ast::BinaryOp::DIV:
      return "/";
    case ast::BinaryOp::MOD:
      return "%";
    case ast::BinaryOp::EQ:
      return "=";
    case ast::BinaryOp::NEQ:
      return "<>";
    case ast::BinaryOp::LT:
      return "<";
    case ast::BinaryOp::LE:
      return "<=";
    case ast::BinaryOp::GT:
      return ">";
    case ast::BinaryOp::GE:
      return ">=";
    case ast::BinaryOp::CONCAT:
      return "||";
    case ast::BinaryOp::LIKE:
      return "~~";
    case ast::BinaryOp::ILIKE:
      return "~~*";
    case ast::BinaryOp::REGEX_MATCH:
      return "~";
    case ast::BinaryOp::REGEX_NOT_MATCH:
      return "!~";
    case ast::BinaryOp::REGEX_IMATCH:
      return "~*";
    case ast::BinaryOp::REGEX_NOT_IMATCH:
      return "!~*";
    case ast::BinaryOp::IS_DISTINCT_FROM:
      return "IS DISTINCT FROM";
    case ast::BinaryOp::IS_NOT_DISTINCT_FROM:
      return "IS NOT DISTINCT FROM";
  }
  return "?";
}

// Normalizes `INT4`, `INT8`, and `NUMERIC` to explicit `(precision, scale)`
// modifiers for fixed-point `*` and `/` result type computation.
std::pair<uint8_t, uint8_t> EffectiveNumericPrecisionScale(
    LogicalType t) noexcept {
  if (t.id == TypeId::INT4) {
    return {10, 0};
  }
  if (t.id == TypeId::INT8) {
    return {19, 0};
  }
  if (t.precision == 0 && t.scale == 0) {
    return {LogicalType::kDefaultNumericPrecision,
            LogicalType::kDefaultNumericScale};
  }
  return {t.precision, t.scale};
}

// Propagates a contextual or peer `target` type down into an unresolved
// (`SQL_NULL`) or unhinted `BoundParamExpr` (or unary +/- wrapping one).
void PropagateParamType(BoundExpr* expr, LogicalType target,
                        ParamBindState* params, bool allow_widen) {
  if (expr == nullptr || params == nullptr ||
      target.id == TypeId::SQL_NULL || target.id == TypeId::INVALID) {
    return;
  }

  if (expr->kind == BoundExprKind::PARAM) {
    const auto& p = static_cast<const BoundParamExpr&>(*expr);
    params->InferOrWiden(p.param_idx, target, allow_widen);
    expr->return_type = params->CurrentType(p.param_idx);
    return;
  }

  if (expr->kind == BoundExprKind::UNARY && target.IsNumeric()) {
    auto& u = static_cast<BoundUnaryExpr&>(*expr);
    PropagateParamType(u.arg.get(), target, params, allow_widen);
    if (u.arg != nullptr) {
      u.return_type = u.arg->return_type;
    }
  }
}

// Binds a comparison pair (`=`, `<>`, `<`, `<=`, `>`, `>=`, `IS [NOT] DISTINCT
// FROM`, simple `CASE x WHEN v`, or `NULLIF(a, b)`), applying contextual
// parameter type inference, PostgreSQL `unknown` string-literal coercion, and
// `CommonSuperType` promotion.
Result<std::unique_ptr<BoundExpr>> BindComparisonPair(
    BinaryOp bound_op, std::string_view op_symbol,
    std::unique_ptr<BoundExpr> lhs, std::unique_ptr<BoundExpr> rhs,
    const ast::Expr* ast_lhs, const ast::Expr* ast_rhs,
    ParamBindState* params) {
  if (lhs->return_type.id == TypeId::SQL_NULL &&
      rhs->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(lhs.get(), rhs->return_type, params,
                       /*allow_widen=*/true);
  } else if (rhs->return_type.id == TypeId::SQL_NULL &&
             lhs->return_type.id != TypeId::SQL_NULL) {
    PropagateParamType(rhs.get(), lhs->return_type, params,
                       /*allow_widen=*/true);
  } else if (lhs->return_type.id != TypeId::SQL_NULL &&
             rhs->return_type.id != TypeId::SQL_NULL) {
    if (ast_rhs == nullptr || !IsStringLiteral(*ast_rhs)) {
      PropagateParamType(lhs.get(), rhs->return_type, params,
                         /*allow_widen=*/true);
    }
    if (ast_lhs == nullptr || !IsStringLiteral(*ast_lhs)) {
      PropagateParamType(rhs.get(), lhs->return_type, params,
                         /*allow_widen=*/true);
    }
  }

  const LogicalType lhs_type = lhs->return_type;
  const LogicalType rhs_type = rhs->return_type;

  if (lhs_type.id != TypeId::TEXT && lhs_type.id != TypeId::SQL_NULL &&
      ast_rhs != nullptr && IsStringLiteral(*ast_rhs)) {
    rhs = EnsureCast(std::move(rhs), lhs_type);
  } else if (rhs_type.id != TypeId::TEXT && rhs_type.id != TypeId::SQL_NULL &&
             ast_lhs != nullptr && IsStringLiteral(*ast_lhs)) {
    lhs = EnsureCast(std::move(lhs), rhs_type);
  }

  const LogicalType common =
      CommonSuperType(lhs->return_type, rhs->return_type);
  if (common.id == TypeId::INVALID) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "operator does not exist: " + lhs->return_type.Name() + " " +
            std::string(op_symbol) + " " + rhs->return_type.Name());
  }

  if (common.id != TypeId::SQL_NULL) {
    lhs = EnsureCast(std::move(lhs), common);
    rhs = EnsureCast(std::move(rhs), common);
  }

  return std::make_unique<BoundBinaryExpr>(
      bound_op, LogicalType{TypeId::BOOLEAN}, std::move(lhs), std::move(rhs));
}

// Resolves the unified result `LogicalType` across a list of sibling branches
// (`CASE` `THEN`/`ELSE` arms or `COALESCE` arguments) and inserts implicit
// `BoundCastExpr`s to that common type:
//   - Bare string literals (`'foo'`) behave like PostgreSQL `unknown` constants
//     and adopt any concrete non-NULL, non-literal sibling type (`DATE`,
//     `NUMERIC`, etc.).
//   - If all branches are `SQL_NULL` or bare string literals, string literals
//     resolve the group to `TEXT`; otherwise unresolved parameter branches adopt
//     `fallback_expected` when available, or stay `SQL_NULL`.
Result<LogicalType> ResolveCommonBranchType(
    std::vector<std::unique_ptr<BoundExpr>>* bound_exprs,
    const std::vector<const ast::Expr*>& ast_exprs,
    std::string_view construct_name, ParamBindState* params,
    LogicalType fallback_expected) {
  LogicalType common{TypeId::SQL_NULL};
  bool saw_string_literal = false;

  for (size_t i = 0; i < bound_exprs->size(); ++i) {
    const LogicalType t = (*bound_exprs)[i]->return_type;
    if (t.id == TypeId::SQL_NULL) {
      continue;
    }
    if (i < ast_exprs.size() && ast_exprs[i] != nullptr &&
        IsStringLiteral(*ast_exprs[i])) {
      saw_string_literal = true;
      continue;
    }

    if (common.id == TypeId::SQL_NULL) {
      common = t;
    } else {
      const LogicalType merged = CommonSuperType(common, t);
      if (merged.id == TypeId::INVALID) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            std::string(construct_name) + " types " + common.Name() +
                " and " + t.Name() + " cannot be matched");
      }
      common = merged;
    }
  }

  if (common.id == TypeId::SQL_NULL && saw_string_literal) {
    common = LogicalType{TypeId::TEXT};
  }
  if (common.id == TypeId::SQL_NULL &&
      fallback_expected.id != TypeId::SQL_NULL &&
      fallback_expected.id != TypeId::INVALID) {
    common = fallback_expected;
  }

  if (common.id != TypeId::SQL_NULL) {
    for (size_t i = 0; i < bound_exprs->size(); ++i) {
      const bool is_str_lit =
          i < ast_exprs.size() && ast_exprs[i] != nullptr &&
          IsStringLiteral(*ast_exprs[i]);
      if (!is_str_lit) {
        PropagateParamType((*bound_exprs)[i].get(), common, params,
                           /*allow_widen=*/true);
      }
      (*bound_exprs)[i] = EnsureCast(std::move((*bound_exprs)[i]), common);
    }
  }

  return common;
}

// Infers PostgreSQL's default output column name when no explicit `AS alias`
// was provided on a `SELECT` target expression.
std::string InferOutputColumnName(const ast::TargetEntry& target) {
  if (!target.alias.empty()) {
    return target.alias;
  }

  const ast::Expr* cur = target.expr.get();
  while (cur != nullptr && cur->kind == ast::ExprKind::TYPE_CAST) {
    cur = static_cast<const ast::TypeCastExpr*>(cur)->arg.get();
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::COLUMN_REF) {
    return static_cast<const ast::ColumnRefExpr*>(cur)->column_name;
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::CASE) {
    return "case";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::COALESCE) {
    return "coalesce";
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::FUNC_CALL) {
    return static_cast<const ast::FuncCallExpr*>(cur)->func_name;
  }
  if (cur != nullptr && cur->kind == ast::ExprKind::SUBQUERY) {
    return (static_cast<const ast::SubqueryExpr*>(cur)->sub_kind ==
            ast::SubqueryKind::EXISTS)
               ? "exists"
               : "?column?";
  }
  return "?column?";
}

bool NullableBoundExprEquals(const BoundExpr* a, const BoundExpr* b) noexcept;
bool BoundSelectEquals(const BoundSelect& a, const BoundSelect& b) noexcept;

bool BoundTableRefEquals(const BoundTableRef* a,
                         const BoundTableRef* b) noexcept {
  if (a == nullptr || b == nullptr) {
    return a == b;
  }
  if (a->kind != b->kind) {
    return false;
  }
  switch (a->kind) {
    case BoundTableRefKind::BASE_TABLE: {
      const auto& ba = static_cast<const BoundBaseTableRef&>(*a);
      const auto& bb = static_cast<const BoundBaseTableRef&>(*b);
      return ba.table == bb.table && ba.alias == bb.alias &&
             ba.col_offset == bb.col_offset;
    }
    case BoundTableRefKind::VIRTUAL_TABLE: {
      const auto& va = static_cast<const BoundVirtualTableRef&>(*a);
      const auto& vb = static_cast<const BoundVirtualTableRef&>(*b);
      return va.virtual_kind == vb.virtual_kind &&
             va.table_name == vb.table_name && va.alias == vb.alias &&
             va.col_offset == vb.col_offset;
    }
    case BoundTableRefKind::SUBQUERY: {
      const auto& sa = static_cast<const BoundSubqueryTableRef&>(*a);
      const auto& sb = static_cast<const BoundSubqueryTableRef&>(*b);
      if (sa.alias != sb.alias || sa.col_offset != sb.col_offset ||
          sa.col_names != sb.col_names) {
        return false;
      }
      if (sa.subquery == nullptr || sb.subquery == nullptr) {
        return sa.subquery == sb.subquery;
      }
      return BoundSelectEquals(*sa.subquery, *sb.subquery);
    }
    case BoundTableRefKind::JOIN: {
      const auto& ja = static_cast<const BoundJoinRef&>(*a);
      const auto& jb = static_cast<const BoundJoinRef&>(*b);
      return ja.join_type == jb.join_type &&
             BoundTableRefEquals(ja.left.get(), jb.left.get()) &&
             BoundTableRefEquals(ja.right.get(), jb.right.get()) &&
             NullableBoundExprEquals(ja.condition.get(), jb.condition.get());
    }
    case BoundTableRefKind::TABLE_FUNC: {
      const auto& ta = static_cast<const BoundTableFuncRef&>(*a);
      const auto& tb = static_cast<const BoundTableFuncRef&>(*b);
      if (ta.func_name != tb.func_name || ta.alias != tb.alias ||
          ta.col_name != tb.col_name || ta.col_type != tb.col_type ||
          ta.col_offset != tb.col_offset || ta.args.size() != tb.args.size()) {
        return false;
      }
      for (size_t i = 0; i < ta.args.size(); ++i) {
        if (!NullableBoundExprEquals(ta.args[i].get(), tb.args[i].get())) {
          return false;
        }
      }
      return true;
    }
  }
  return false;
}

bool BoundSelectEquals(const BoundSelect& a, const BoundSelect& b) noexcept {
  if (a.set_op != b.set_op || a.table != b.table ||
      a.is_distinct != b.is_distinct ||
      a.limit != b.limit || a.offset != b.offset ||
      a.values_rows.size() != b.values_rows.size() ||
      a.select_list.size() != b.select_list.size() ||
      a.group_by.size() != b.group_by.size() ||
      a.aggregates.size() != b.aggregates.size() ||
      a.order_by.size() != b.order_by.size()) {
    return false;
  }
  if ((a.set_left == nullptr) != (b.set_left == nullptr) ||
      (a.set_left != nullptr && !BoundSelectEquals(*a.set_left, *b.set_left)) ||
      (a.set_right == nullptr) != (b.set_right == nullptr) ||
      (a.set_right != nullptr &&
       !BoundSelectEquals(*a.set_right, *b.set_right))) {
    return false;
  }
  for (size_t r = 0; r < a.values_rows.size(); ++r) {
    if (a.values_rows[r].size() != b.values_rows[r].size()) {
      return false;
    }
    for (size_t c = 0; c < a.values_rows[r].size(); ++c) {
      if (!NullableBoundExprEquals(a.values_rows[r][c].get(),
                                   b.values_rows[r][c].get())) {
        return false;
      }
    }
  }
  if (!BoundTableRefEquals(a.from_ref.get(), b.from_ref.get()) ||
      !NullableBoundExprEquals(a.where_expr.get(), b.where_expr.get()) ||
      !NullableBoundExprEquals(a.having_expr.get(), b.having_expr.get())) {
    return false;
  }
  for (size_t i = 0; i < a.select_list.size(); ++i) {
    if (a.select_list[i].name != b.select_list[i].name ||
        !NullableBoundExprEquals(a.select_list[i].expr.get(),
                                 b.select_list[i].expr.get())) {
      return false;
    }
  }
  for (size_t i = 0; i < a.group_by.size(); ++i) {
    if (!NullableBoundExprEquals(a.group_by[i].get(), b.group_by[i].get())) {
      return false;
    }
  }
  for (size_t i = 0; i < a.aggregates.size(); ++i) {
    if (!NullableBoundExprEquals(a.aggregates[i].get(),
                                 b.aggregates[i].get())) {
      return false;
    }
  }
  for (size_t i = 0; i < a.order_by.size(); ++i) {
    if (a.order_by[i].is_desc != b.order_by[i].is_desc ||
        a.order_by[i].nulls_first != b.order_by[i].nulls_first ||
        !NullableBoundExprEquals(a.order_by[i].expr.get(),
                                 b.order_by[i].expr.get())) {
      return false;
    }
  }
  return true;
}

// Structural equality over two bound expression trees.
// Used for `GROUP BY` sub-expression matching, deduplicating `BoundAggExpr`s
// across `SELECT`/`HAVING`/`ORDER BY`, and checking `ORDER BY` alias ambiguity.
bool BoundExprEquals(const BoundExpr& a, const BoundExpr& b) noexcept;

bool NullableBoundExprEquals(const BoundExpr* a, const BoundExpr* b) noexcept {
  if (a == nullptr || b == nullptr) {
    return a == b;
  }
  return BoundExprEquals(*a, *b);
}

bool BoundExprEquals(const BoundExpr& a, const BoundExpr& b) noexcept {
  if (a.kind != b.kind || a.return_type != b.return_type) {
    return false;
  }

  switch (a.kind) {
    case BoundExprKind::CONSTANT: {
      const Value& va = static_cast<const BoundConstantExpr&>(a).value;
      const Value& vb = static_cast<const BoundConstantExpr&>(b).value;
      if (va.IsNull() && vb.IsNull()) {
        return true;
      }
      if (va.IsNull() != vb.IsNull()) {
        return false;
      }
      if (va.Type().id == TypeId::FLOAT8 && vb.Type().id == TypeId::FLOAT8 &&
          std::isnan(va.GetFloat8()) && std::isnan(vb.GetFloat8())) {
        return true;
      }
      return va == vb;
    }

    case BoundExprKind::COLUMN_REF:
      return static_cast<const BoundColumnRefExpr&>(a).col_idx ==
             static_cast<const BoundColumnRefExpr&>(b).col_idx;

    case BoundExprKind::OUTER_COLUMN_REF: {
      const auto& oa = static_cast<const BoundOuterColRefExpr&>(a);
      const auto& ob = static_cast<const BoundOuterColRefExpr&>(b);
      return oa.outer_depth == ob.outer_depth &&
             oa.outer_col_idx == ob.outer_col_idx;
    }

    case BoundExprKind::PARAM:
      return static_cast<const BoundParamExpr&>(a).param_idx ==
             static_cast<const BoundParamExpr&>(b).param_idx;

    case BoundExprKind::UNARY: {
      const auto& ua = static_cast<const BoundUnaryExpr&>(a);
      const auto& ub = static_cast<const BoundUnaryExpr&>(b);
      return ua.op == ub.op &&
             NullableBoundExprEquals(ua.arg.get(), ub.arg.get());
    }

    case BoundExprKind::BINARY: {
      const auto& ba = static_cast<const BoundBinaryExpr&>(a);
      const auto& bb = static_cast<const BoundBinaryExpr&>(b);
      return ba.op == bb.op &&
             NullableBoundExprEquals(ba.left.get(), bb.left.get()) &&
             NullableBoundExprEquals(ba.right.get(), bb.right.get());
    }

    case BoundExprKind::BOOL: {
      const auto& ba = static_cast<const BoundBoolExpr&>(a);
      const auto& bb = static_cast<const BoundBoolExpr&>(b);
      if (ba.op != bb.op || ba.args.size() != bb.args.size()) {
        return false;
      }
      for (size_t i = 0; i < ba.args.size(); ++i) {
        if (!NullableBoundExprEquals(ba.args[i].get(), bb.args[i].get())) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::NULL_TEST: {
      const auto& na = static_cast<const BoundNullTestExpr&>(a);
      const auto& nb = static_cast<const BoundNullTestExpr&>(b);
      return na.op == nb.op &&
             NullableBoundExprEquals(na.arg.get(), nb.arg.get());
    }

    case BoundExprKind::CAST:
      return NullableBoundExprEquals(
          static_cast<const BoundCastExpr&>(a).arg.get(),
          static_cast<const BoundCastExpr&>(b).arg.get());

    case BoundExprKind::CASE: {
      const auto& ca = static_cast<const BoundCaseExpr&>(a);
      const auto& cb = static_cast<const BoundCaseExpr&>(b);
      if (ca.whens.size() != cb.whens.size() ||
          !NullableBoundExprEquals(ca.else_expr.get(), cb.else_expr.get())) {
        return false;
      }
      for (size_t i = 0; i < ca.whens.size(); ++i) {
        if (!NullableBoundExprEquals(ca.whens[i].cond.get(),
                                     cb.whens[i].cond.get()) ||
            !NullableBoundExprEquals(ca.whens[i].result.get(),
                                     cb.whens[i].result.get())) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::COALESCE: {
      const auto& ca = static_cast<const BoundCoalesceExpr&>(a);
      const auto& cb = static_cast<const BoundCoalesceExpr&>(b);
      if (ca.args.size() != cb.args.size()) {
        return false;
      }
      for (size_t i = 0; i < ca.args.size(); ++i) {
        if (!NullableBoundExprEquals(ca.args[i].get(), cb.args[i].get())) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::SCALAR_FUNC: {
      const auto& sa = static_cast<const BoundScalarFuncExpr&>(a);
      const auto& sb = static_cast<const BoundScalarFuncExpr&>(b);
      if (sa.func != sb.func || sa.args.size() != sb.args.size()) {
        return false;
      }
      for (size_t i = 0; i < sa.args.size(); ++i) {
        if (!NullableBoundExprEquals(sa.args[i].get(), sb.args[i].get())) {
          return false;
        }
      }
      return true;
    }

    case BoundExprKind::AGGREGATE: {
      const auto& aa = static_cast<const BoundAggExpr&>(a);
      const auto& ab = static_cast<const BoundAggExpr&>(b);
      return aa.func == ab.func &&
             NullableBoundExprEquals(aa.arg.get(), ab.arg.get()) &&
             NullableBoundExprEquals(aa.delim.get(), ab.delim.get());
    }

    case BoundExprKind::SUBQUERY: {
      const auto& sa = static_cast<const BoundSubqueryExpr&>(a);
      const auto& sb = static_cast<const BoundSubqueryExpr&>(b);
      if (sa.sub_kind != sb.sub_kind ||
          !NullableBoundExprEquals(sa.test_expr.get(), sb.test_expr.get())) {
        return false;
      }
      if (sa.subquery == nullptr || sb.subquery == nullptr) {
        return sa.subquery == sb.subquery;
      }
      return BoundSelectEquals(*sa.subquery, *sb.subquery);
    }
  }

  return false;
}

bool ContainsAggregate(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
    case BoundExprKind::OUTER_COLUMN_REF:
      return false;
    case BoundExprKind::AGGREGATE:
      return true;
    case BoundExprKind::SUBQUERY:
      return ContainsAggregate(
          static_cast<const BoundSubqueryExpr&>(*expr).test_expr.get());
    case BoundExprKind::UNARY:
      return ContainsAggregate(static_cast<const BoundUnaryExpr&>(*expr).arg.get());
    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      return ContainsAggregate(b.left.get()) || ContainsAggregate(b.right.get());
    }
    case BoundExprKind::BOOL:
      for (const auto& arg : static_cast<const BoundBoolExpr&>(*expr).args) {
        if (ContainsAggregate(arg.get())) return true;
      }
      return false;
    case BoundExprKind::NULL_TEST:
      return ContainsAggregate(
          static_cast<const BoundNullTestExpr&>(*expr).arg.get());
    case BoundExprKind::CAST:
      return ContainsAggregate(
          static_cast<const BoundCastExpr&>(*expr).arg.get());
    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      for (const auto& w : cs.whens) {
        if (ContainsAggregate(w.cond.get()) ||
            ContainsAggregate(w.result.get())) {
          return true;
        }
      }
      return ContainsAggregate(cs.else_expr.get());
    }
    case BoundExprKind::COALESCE:
      for (const auto& arg : static_cast<const BoundCoalesceExpr&>(*expr).args) {
        if (ContainsAggregate(arg.get())) return true;
      }
      return false;
    case BoundExprKind::SCALAR_FUNC:
      for (const auto& arg :
           static_cast<const BoundScalarFuncExpr&>(*expr).args) {
        if (ContainsAggregate(arg.get())) return true;
      }
      return false;
  }
  return false;
}

bool ContainsColumnRef(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
      return false;
    case BoundExprKind::COLUMN_REF:
    case BoundExprKind::OUTER_COLUMN_REF:
    case BoundExprKind::SUBQUERY:
      return true;
    case BoundExprKind::UNARY:
      return ContainsColumnRef(static_cast<const BoundUnaryExpr&>(*expr).arg.get());
    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      return ContainsColumnRef(b.left.get()) || ContainsColumnRef(b.right.get());
    }
    case BoundExprKind::BOOL:
      for (const auto& arg : static_cast<const BoundBoolExpr&>(*expr).args) {
        if (ContainsColumnRef(arg.get())) return true;
      }
      return false;
    case BoundExprKind::NULL_TEST:
      return ContainsColumnRef(
          static_cast<const BoundNullTestExpr&>(*expr).arg.get());
    case BoundExprKind::CAST:
      return ContainsColumnRef(
          static_cast<const BoundCastExpr&>(*expr).arg.get());
    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      for (const auto& w : cs.whens) {
        if (ContainsColumnRef(w.cond.get()) ||
            ContainsColumnRef(w.result.get())) {
          return true;
        }
      }
      return ContainsColumnRef(cs.else_expr.get());
    }
    case BoundExprKind::COALESCE:
      for (const auto& arg : static_cast<const BoundCoalesceExpr&>(*expr).args) {
        if (ContainsColumnRef(arg.get())) return true;
      }
      return false;
    case BoundExprKind::SCALAR_FUNC:
      for (const auto& arg :
           static_cast<const BoundScalarFuncExpr&>(*expr).args) {
        if (ContainsColumnRef(arg.get())) return true;
      }
      return false;
    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(*expr);
      return ContainsColumnRef(agg.arg.get()) ||
             ContainsColumnRef(agg.delim.get());
    }
  }
  return false;
}

bool ContainsParam(const BoundExpr* expr) noexcept {
  if (expr == nullptr) {
    return false;
  }
  switch (expr->kind) {
    case BoundExprKind::PARAM:
      return true;
    case BoundExprKind::CONSTANT:
    case BoundExprKind::COLUMN_REF:
    case BoundExprKind::OUTER_COLUMN_REF:
      return false;
    case BoundExprKind::SUBQUERY:
      return ContainsParam(
          static_cast<const BoundSubqueryExpr&>(*expr).test_expr.get());
    case BoundExprKind::UNARY:
      return ContainsParam(static_cast<const BoundUnaryExpr&>(*expr).arg.get());
    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      return ContainsParam(b.left.get()) || ContainsParam(b.right.get());
    }
    case BoundExprKind::BOOL:
      for (const auto& arg : static_cast<const BoundBoolExpr&>(*expr).args) {
        if (ContainsParam(arg.get())) return true;
      }
      return false;
    case BoundExprKind::NULL_TEST:
      return ContainsParam(
          static_cast<const BoundNullTestExpr&>(*expr).arg.get());
    case BoundExprKind::CAST:
      return ContainsParam(
          static_cast<const BoundCastExpr&>(*expr).arg.get());
    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      for (const auto& w : cs.whens) {
        if (ContainsParam(w.cond.get()) || ContainsParam(w.result.get())) {
          return true;
        }
      }
      return ContainsParam(cs.else_expr.get());
    }
    case BoundExprKind::COALESCE:
      for (const auto& arg : static_cast<const BoundCoalesceExpr&>(*expr).args) {
        if (ContainsParam(arg.get())) return true;
      }
      return false;
    case BoundExprKind::SCALAR_FUNC:
      for (const auto& arg :
           static_cast<const BoundScalarFuncExpr&>(*expr).args) {
        if (ContainsParam(arg.get())) return true;
      }
      return false;
    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(*expr);
      return ContainsParam(agg.arg.get()) || ContainsParam(agg.delim.get());
    }
  }
  return false;
}

void RecordUniqueAggregate(const BoundAggExpr& agg,
                           std::vector<std::unique_ptr<BoundAggExpr>>* out) {
  if (out == nullptr) {
    return;
  }
  for (const auto& existing : *out) {
    if (existing != nullptr && BoundExprEquals(*existing, agg)) {
      return;
    }
  }
  out->push_back(agg.CloneAgg());
}

// Forward declarations for recursive subquery expression binding and outer
// correlation collection.
Result<std::unique_ptr<BoundSelect>> BindSelectNode(
    const ast::SelectStmt& stmt, const Catalog& catalog,
    ParamBindState* params, const CteScope* outer_cte_scope,
    const BindContext* parent_ctx);

void CollectOuterRefsFromSelect(const BoundSelect& sel, uint32_t target_depth,
                                std::set<uint32_t>* out_cols,
                                bool* out_any_outer_ref);

void CollectOuterRefsFromExpr(const BoundExpr* expr, uint32_t target_depth,
                              std::set<uint32_t>* out_cols,
                              bool* out_any_outer_ref) {
  if (expr == nullptr) {
    return;
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
      return;

    case BoundExprKind::OUTER_COLUMN_REF: {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(*expr);
      if (oref.outer_depth == target_depth) {
        out_cols->insert(oref.outer_col_idx);
        *out_any_outer_ref = true;
      } else if (oref.outer_depth > target_depth) {
        *out_any_outer_ref = true;
      }
      return;
    }

    case BoundExprKind::UNARY:
      CollectOuterRefsFromExpr(
          static_cast<const BoundUnaryExpr&>(*expr).arg.get(), target_depth,
          out_cols, out_any_outer_ref);
      return;

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      CollectOuterRefsFromExpr(b.left.get(), target_depth, out_cols,
                               out_any_outer_ref);
      CollectOuterRefsFromExpr(b.right.get(), target_depth, out_cols,
                               out_any_outer_ref);
      return;
    }

    case BoundExprKind::BOOL:
      for (const auto& a : static_cast<const BoundBoolExpr&>(*expr).args) {
        CollectOuterRefsFromExpr(a.get(), target_depth, out_cols,
                                 out_any_outer_ref);
      }
      return;

    case BoundExprKind::NULL_TEST:
      CollectOuterRefsFromExpr(
          static_cast<const BoundNullTestExpr&>(*expr).arg.get(), target_depth,
          out_cols, out_any_outer_ref);
      return;

    case BoundExprKind::CAST:
      CollectOuterRefsFromExpr(
          static_cast<const BoundCastExpr&>(*expr).arg.get(), target_depth,
          out_cols, out_any_outer_ref);
      return;

    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      for (const auto& w : cs.whens) {
        CollectOuterRefsFromExpr(w.cond.get(), target_depth, out_cols,
                                 out_any_outer_ref);
        CollectOuterRefsFromExpr(w.result.get(), target_depth, out_cols,
                                 out_any_outer_ref);
      }
      CollectOuterRefsFromExpr(cs.else_expr.get(), target_depth, out_cols,
                               out_any_outer_ref);
      return;
    }

    case BoundExprKind::COALESCE:
      for (const auto& a :
           static_cast<const BoundCoalesceExpr&>(*expr).args) {
        CollectOuterRefsFromExpr(a.get(), target_depth, out_cols,
                                 out_any_outer_ref);
      }
      return;

    case BoundExprKind::SCALAR_FUNC:
      for (const auto& a :
           static_cast<const BoundScalarFuncExpr&>(*expr).args) {
        CollectOuterRefsFromExpr(a.get(), target_depth, out_cols,
                                 out_any_outer_ref);
      }
      return;

    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(*expr);
      CollectOuterRefsFromExpr(agg.arg.get(), target_depth, out_cols,
                               out_any_outer_ref);
      CollectOuterRefsFromExpr(agg.delim.get(), target_depth, out_cols,
                               out_any_outer_ref);
      return;
    }

    case BoundExprKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(*expr);
      CollectOuterRefsFromExpr(sub.test_expr.get(), target_depth, out_cols,
                               out_any_outer_ref);
      if (sub.subquery != nullptr) {
        CollectOuterRefsFromSelect(*sub.subquery, target_depth + 1, out_cols,
                                   out_any_outer_ref);
      }
      return;
    }
  }
}

void CollectOuterRefsFromTableRef(const BoundTableRef* ref,
                                  uint32_t target_depth,
                                  std::set<uint32_t>* out_cols,
                                  bool* out_any_outer_ref) {
  if (ref == nullptr) {
    return;
  }
  switch (ref->kind) {
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
      return;
    case BoundTableRefKind::SUBQUERY: {
      const auto& s = static_cast<const BoundSubqueryTableRef&>(*ref);
      if (s.subquery != nullptr) {
        CollectOuterRefsFromSelect(*s.subquery, target_depth, out_cols,
                                   out_any_outer_ref);
      }
      return;
    }
    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(*ref);
      CollectOuterRefsFromTableRef(j.left.get(), target_depth, out_cols,
                                   out_any_outer_ref);
      CollectOuterRefsFromTableRef(j.right.get(), target_depth, out_cols,
                                   out_any_outer_ref);
      CollectOuterRefsFromExpr(j.condition.get(), target_depth, out_cols,
                               out_any_outer_ref);
      return;
    }
    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(*ref);
      for (const auto& a : tf.args) {
        CollectOuterRefsFromExpr(a.get(), target_depth, out_cols,
                                 out_any_outer_ref);
      }
      return;
    }
  }
}

void CollectOuterRefsFromSelect(const BoundSelect& sel, uint32_t target_depth,
                                std::set<uint32_t>* out_cols,
                                bool* out_any_outer_ref) {
  if (sel.set_left != nullptr) {
    CollectOuterRefsFromSelect(*sel.set_left, target_depth, out_cols,
                               out_any_outer_ref);
  }
  if (sel.set_right != nullptr) {
    CollectOuterRefsFromSelect(*sel.set_right, target_depth, out_cols,
                               out_any_outer_ref);
  }
  for (const auto& row : sel.values_rows) {
    for (const auto& cell : row) {
      CollectOuterRefsFromExpr(cell.get(), target_depth, out_cols,
                               out_any_outer_ref);
    }
  }
  CollectOuterRefsFromTableRef(sel.from_ref.get(), target_depth, out_cols,
                               out_any_outer_ref);
  CollectOuterRefsFromExpr(sel.where_expr.get(), target_depth, out_cols,
                           out_any_outer_ref);
  for (const BoundSelectItem& item : sel.select_list) {
    CollectOuterRefsFromExpr(item.expr.get(), target_depth, out_cols,
                             out_any_outer_ref);
  }
  for (const auto& gb : sel.group_by) {
    CollectOuterRefsFromExpr(gb.get(), target_depth, out_cols,
                             out_any_outer_ref);
  }
  for (const auto& agg : sel.aggregates) {
    CollectOuterRefsFromExpr(agg.get(), target_depth, out_cols,
                             out_any_outer_ref);
  }
  CollectOuterRefsFromExpr(sel.having_expr.get(), target_depth, out_cols,
                           out_any_outer_ref);
  for (const BoundOrderByItem& ob : sel.order_by) {
    CollectOuterRefsFromExpr(ob.expr.get(), target_depth, out_cols,
                             out_any_outer_ref);
  }
}

// Recursively binds an unbound AST expression in `ctx`.
// `expected_type` provides immediate contextual type inference for bare
// `ast::ParamExpr` nodes (e.g. boolean clauses, `INSERT`/`UPDATE` targets,
// explicit casts, and numeric unary operators).
Result<std::unique_ptr<BoundExpr>> BindExpr(
    const ast::Expr& expr, const BindContext& ctx,
    LogicalType expected_type = LogicalType{TypeId::SQL_NULL}) {
  switch (expr.kind) {
    case ast::ExprKind::LITERAL: {
      const auto& lit = static_cast<const ast::LiteralExpr&>(expr);
      return std::make_unique<BoundConstantExpr>(lit.value);
    }

    case ast::ExprKind::PARAM: {
      const auto& param = static_cast<const ast::ParamExpr&>(expr);
      if (ctx.params == nullptr) {
        return Status::Error(
            SqlState::INDETERMINATE_DATATYPE,
            "there is no parameter $" + std::to_string(param.param_idx));
      }
      Status st = ctx.params->EnsureSlot(param.param_idx);
      if (!st.ok()) {
        return st;
      }
      if (expected_type.id != TypeId::SQL_NULL &&
          expected_type.id != TypeId::INVALID) {
        ctx.params->InferOrWiden(param.param_idx, expected_type,
                                 /*allow_widen=*/false);
      }
      return std::make_unique<BoundParamExpr>(
          param.param_idx, ctx.params->CurrentType(param.param_idx));
    }

    case ast::ExprKind::COLUMN_REF:
      return ResolveColumnRef(static_cast<const ast::ColumnRefExpr&>(expr),
                              ctx);

    case ast::ExprKind::UNARY_OP: {
      const auto& unary = static_cast<const ast::UnaryOpExpr&>(expr);
      const LogicalType arg_expected = expected_type.IsNumeric()
                                           ? expected_type
                                           : LogicalType{TypeId::SQL_NULL};
      auto bound_arg = BindExpr(*unary.arg, ctx, arg_expected);
      if (!bound_arg.ok()) {
        return bound_arg.status();
      }

      const LogicalType arg_type = bound_arg.value()->return_type;
      if (!arg_type.IsNumeric() && arg_type.id != TypeId::SQL_NULL) {
        const std::string op_sym =
            unary.op == ast::UnaryOp::PLUS ? "+" : "-";
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: " + op_sym + " " + arg_type.Name());
      }

      const UnaryOp bound_op = (unary.op == ast::UnaryOp::PLUS)
                                   ? UnaryOp::PLUS
                                   : UnaryOp::MINUS;
      return std::make_unique<BoundUnaryExpr>(bound_op, arg_type,
                                              std::move(bound_arg.value()));
    }

    case ast::ExprKind::BINARY_OP: {
      const auto& bin = static_cast<const ast::BinaryOpExpr&>(expr);
      auto is_subscript_call = [](const ast::Expr* e) {
        return e != nullptr && e->kind == ast::ExprKind::FUNC_CALL &&
               static_cast<const ast::FuncCallExpr&>(*e).func_name ==
                   "__array_subscript";
      };

      std::unique_ptr<BoundExpr> lhs;
      std::unique_ptr<BoundExpr> rhs;
      if (IsComparisonOp(bin.op) && is_subscript_call(bin.right.get()) &&
          !is_subscript_call(bin.left.get())) {
        auto bound_lhs = BindExpr(*bin.left, ctx);
        if (!bound_lhs.ok()) return bound_lhs.status();
        lhs = std::move(bound_lhs.value());
        auto bound_rhs = BindExpr(*bin.right, ctx, lhs->return_type);
        if (!bound_rhs.ok()) return bound_rhs.status();
        rhs = std::move(bound_rhs.value());
      } else if (IsComparisonOp(bin.op) && is_subscript_call(bin.left.get()) &&
                 !is_subscript_call(bin.right.get())) {
        auto bound_rhs = BindExpr(*bin.right, ctx);
        if (!bound_rhs.ok()) return bound_rhs.status();
        rhs = std::move(bound_rhs.value());
        auto bound_lhs = BindExpr(*bin.left, ctx, rhs->return_type);
        if (!bound_lhs.ok()) return bound_lhs.status();
        lhs = std::move(bound_lhs.value());
      } else {
        auto bound_lhs = BindExpr(*bin.left, ctx);
        if (!bound_lhs.ok()) return bound_lhs.status();
        auto bound_rhs = BindExpr(*bin.right, ctx);
        if (!bound_rhs.ok()) return bound_rhs.status();
        lhs = std::move(bound_lhs.value());
        rhs = std::move(bound_rhs.value());
      }

      if (IsComparisonOp(bin.op)) {
        return BindComparisonPair(
            TranslateBinaryOp(bin.op), BinaryOpSymbol(bin.op), std::move(lhs),
            std::move(rhs), bin.left.get(), bin.right.get(), ctx.params);
      }

      if (bin.op == ast::BinaryOp::CONCAT) {
        if (lhs->return_type.id == TypeId::SQL_NULL) {
          PropagateParamType(lhs.get(), LogicalType{TypeId::TEXT}, ctx.params,
                             /*allow_widen=*/false);
        }
        if (rhs->return_type.id == TypeId::SQL_NULL) {
          PropagateParamType(rhs.get(), LogicalType{TypeId::TEXT}, ctx.params,
                             /*allow_widen=*/false);
        }
        const LogicalType lhs_type = lhs->return_type;
        const LogicalType rhs_type = rhs->return_type;
        const bool lhs_ok =
            lhs_type.id == TypeId::TEXT || lhs_type.id == TypeId::SQL_NULL;
        const bool rhs_ok =
            rhs_type.id == TypeId::TEXT || rhs_type.id == TypeId::SQL_NULL;
        if (!lhs_ok || !rhs_ok) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "operator does not exist: " + lhs_type.Name() + " || " +
                  rhs_type.Name());
        }
        const LogicalType text_type{TypeId::TEXT};
        lhs = EnsureCast(std::move(lhs), text_type);
        rhs = EnsureCast(std::move(rhs), text_type);
        return std::make_unique<BoundBinaryExpr>(
            BinaryOp::CONCAT, text_type, std::move(lhs), std::move(rhs));
      }

      if (bin.op == ast::BinaryOp::LIKE || bin.op == ast::BinaryOp::ILIKE ||
          bin.op == ast::BinaryOp::REGEX_MATCH ||
          bin.op == ast::BinaryOp::REGEX_NOT_MATCH ||
          bin.op == ast::BinaryOp::REGEX_IMATCH ||
          bin.op == ast::BinaryOp::REGEX_NOT_IMATCH) {
        if (lhs->return_type.id == TypeId::SQL_NULL) {
          PropagateParamType(lhs.get(), LogicalType{TypeId::TEXT}, ctx.params,
                             /*allow_widen=*/false);
        }
        if (rhs->return_type.id == TypeId::SQL_NULL) {
          PropagateParamType(rhs.get(), LogicalType{TypeId::TEXT}, ctx.params,
                             /*allow_widen=*/false);
        }
        const LogicalType lhs_type = lhs->return_type;
        const LogicalType rhs_type = rhs->return_type;
        const bool lhs_ok =
            lhs_type.id == TypeId::TEXT || lhs_type.id == TypeId::SQL_NULL;
        const bool rhs_ok =
            rhs_type.id == TypeId::TEXT || rhs_type.id == TypeId::SQL_NULL;
        if (!lhs_ok || !rhs_ok) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "operator does not exist: " + lhs_type.Name() + " " +
                  BinaryOpSymbol(bin.op) + " " + rhs_type.Name());
        }
        const LogicalType text_type{TypeId::TEXT};
        lhs = EnsureCast(std::move(lhs), text_type);
        rhs = EnsureCast(std::move(rhs), text_type);
        return std::make_unique<BoundBinaryExpr>(
            TranslateBinaryOp(bin.op), LogicalType{TypeId::BOOLEAN},
            std::move(lhs), std::move(rhs));
      }

      // Temporal DATE arithmetic:
      //   DATE + INT4 -> DATE, INT4 + DATE -> DATE,
      //   DATE - INT4 -> DATE, DATE - DATE -> INT4.
      if (lhs->return_type.id == TypeId::DATE ||
          rhs->return_type.id == TypeId::DATE) {
        if (bin.op == ast::BinaryOp::ADD) {
          if (lhs->return_type.id == TypeId::DATE &&
              rhs->return_type.id == TypeId::SQL_NULL) {
            PropagateParamType(rhs.get(), LogicalType{TypeId::INT4},
                               ctx.params, /*allow_widen=*/false);
          } else if (rhs->return_type.id == TypeId::DATE &&
                     lhs->return_type.id == TypeId::SQL_NULL) {
            PropagateParamType(lhs.get(), LogicalType{TypeId::INT4},
                               ctx.params, /*allow_widen=*/false);
          }
        } else if (bin.op == ast::BinaryOp::SUB) {
          if (lhs->return_type.id == TypeId::DATE && IsStringLiteral(*bin.right)) {
            rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::DATE});
          } else if (rhs->return_type.id == TypeId::DATE &&
                     IsStringLiteral(*bin.left)) {
            lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::DATE});
          } else if (lhs->return_type.id == TypeId::DATE &&
                     rhs->return_type.id == TypeId::SQL_NULL) {
            PropagateParamType(rhs.get(), LogicalType{TypeId::INT4},
                               ctx.params, /*allow_widen=*/false);
          } else if (rhs->return_type.id == TypeId::DATE &&
                     lhs->return_type.id == TypeId::SQL_NULL) {
            PropagateParamType(lhs.get(), LogicalType{TypeId::DATE},
                               ctx.params, /*allow_widen=*/false);
          }
        }

        const LogicalType l_cur = lhs->return_type;
        const LogicalType r_cur = rhs->return_type;
        if (bin.op == ast::BinaryOp::ADD) {
          if (l_cur.id == TypeId::DATE &&
              (r_cur.id == TypeId::INT4 || r_cur.id == TypeId::SQL_NULL)) {
            rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::INT4});
            return std::make_unique<BoundBinaryExpr>(
                BinaryOp::ADD, LogicalType{TypeId::DATE}, std::move(lhs),
                std::move(rhs));
          }
          if ((l_cur.id == TypeId::INT4 || l_cur.id == TypeId::SQL_NULL) &&
              r_cur.id == TypeId::DATE) {
            lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::INT4});
            return std::make_unique<BoundBinaryExpr>(
                BinaryOp::ADD, LogicalType{TypeId::DATE}, std::move(lhs),
                std::move(rhs));
          }
        } else if (bin.op == ast::BinaryOp::SUB) {
          if (l_cur.id == TypeId::DATE && r_cur.id == TypeId::INT4) {
            return std::make_unique<BoundBinaryExpr>(
                BinaryOp::SUB, LogicalType{TypeId::DATE}, std::move(lhs),
                std::move(rhs));
          }
          if ((l_cur.id == TypeId::DATE || l_cur.id == TypeId::SQL_NULL) &&
              r_cur.id == TypeId::DATE) {
            lhs = EnsureCast(std::move(lhs), LogicalType{TypeId::DATE});
            return std::make_unique<BoundBinaryExpr>(
                BinaryOp::SUB, LogicalType{TypeId::INT4}, std::move(lhs),
                std::move(rhs));
          }
          if (l_cur.id == TypeId::DATE && r_cur.id == TypeId::SQL_NULL) {
            rhs = EnsureCast(std::move(rhs), LogicalType{TypeId::INT4});
            return std::make_unique<BoundBinaryExpr>(
                BinaryOp::SUB, LogicalType{TypeId::DATE}, std::move(lhs),
                std::move(rhs));
          }
        }

        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: " + l_cur.Name() + " " +
                BinaryOpSymbol(bin.op) + " " + r_cur.Name());
      }

      // Arithmetic binary operators (`+`, `-`, `*`, `/`, `%`):
      // Propagate numeric peer types into unresolved/widening parameters first,
      // then promote operands along `INT4 -> INT8 -> NUMERIC -> FLOAT8`.
      if (lhs->return_type.id == TypeId::SQL_NULL &&
          rhs->return_type.IsNumeric()) {
        PropagateParamType(lhs.get(), rhs->return_type, ctx.params,
                           /*allow_widen=*/false);
      } else if (rhs->return_type.id == TypeId::SQL_NULL &&
                 lhs->return_type.IsNumeric()) {
        PropagateParamType(rhs.get(), lhs->return_type, ctx.params,
                           /*allow_widen=*/false);
      } else if (lhs->return_type.IsNumeric() && rhs->return_type.IsNumeric()) {
        const bool preserve_num_int_mul_div =
            (bin.op == ast::BinaryOp::MUL || bin.op == ast::BinaryOp::DIV) &&
            (lhs->return_type.id == TypeId::NUMERIC ||
             rhs->return_type.id == TypeId::NUMERIC);
        if (!preserve_num_int_mul_div) {
          const LogicalType l_orig = lhs->return_type;
          const LogicalType r_orig = rhs->return_type;
          PropagateParamType(lhs.get(), r_orig, ctx.params,
                             /*allow_widen=*/true);
          PropagateParamType(rhs.get(), l_orig, ctx.params,
                             /*allow_widen=*/true);
        }
      }

      const LogicalType lhs_type = lhs->return_type;
      const LogicalType rhs_type = rhs->return_type;
      const bool lhs_ok =
          lhs_type.IsNumeric() || lhs_type.id == TypeId::SQL_NULL;
      const bool rhs_ok =
          rhs_type.IsNumeric() || rhs_type.id == TypeId::SQL_NULL;
      if (!lhs_ok || !rhs_ok) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: " + lhs_type.Name() + " " +
                BinaryOpSymbol(bin.op) + " " + rhs_type.Name());
      }

      const LogicalType common = CommonSuperType(lhs_type, rhs_type);
      if (common.id == TypeId::INVALID) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: " + lhs_type.Name() + " " +
                BinaryOpSymbol(bin.op) + " " + rhs_type.Name());
      }

      // PostgreSQL defines `%` (modulo) only on integral and numeric types,
      // not IEEE-754 `double precision` (`FLOAT8`).
      if (bin.op == ast::BinaryOp::MOD && common.id == TypeId::FLOAT8) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: FLOAT8 % FLOAT8");
      }

      // Exact fixed-point NUMERIC `*` and `/` rules:
      //   - Promote non-NUMERIC operands (INT4 -> NUMERIC(10,0),
      //     INT8 -> NUMERIC(19,0), SQL_NULL -> peer NUMERIC) without
      //     discarding input scales before multiplication/division.
      //   - `*`: NUMERIC(min(38, p1 + p2), min(38, s1 + s2))
      //   - `/`: out_s = max(6, max(s1, s2)),
      //          out_p = min(38, (p1 - s1) + s2 + out_s)
      if (common.id == TypeId::NUMERIC &&
          (bin.op == ast::BinaryOp::MUL || bin.op == ast::BinaryOp::DIV)) {
        auto to_numeric_operand = [](std::unique_ptr<BoundExpr> operand,
                                     LogicalType fallback) {
          const LogicalType t = operand->return_type;
          if (t.id == TypeId::NUMERIC) {
            if (t.precision == 0 && t.scale == 0) {
              return EnsureCast(std::move(operand), LogicalType::Numeric());
            }
            return operand;
          }
          if (t.id == TypeId::INT4) {
            return EnsureCast(std::move(operand), LogicalType::Numeric(10, 0));
          }
          if (t.id == TypeId::INT8) {
            return EnsureCast(std::move(operand), LogicalType::Numeric(19, 0));
          }
          return EnsureCast(std::move(operand), fallback);
        };

        const LogicalType peer_num =
            (lhs_type.id == TypeId::NUMERIC)
                ? ((lhs_type.precision == 0) ? LogicalType::Numeric() : lhs_type)
                : ((rhs_type.id == TypeId::NUMERIC)
                       ? ((rhs_type.precision == 0) ? LogicalType::Numeric()
                                                    : rhs_type)
                       : LogicalType::Numeric());

        lhs = to_numeric_operand(std::move(lhs), peer_num);
        rhs = to_numeric_operand(std::move(rhs), peer_num);

        const auto [p1, s1] =
            EffectiveNumericPrecisionScale(lhs->return_type);
        const auto [p2, s2] =
            EffectiveNumericPrecisionScale(rhs->return_type);

        LogicalType out_type;
        if (bin.op == ast::BinaryOp::MUL) {
          const uint8_t out_p = static_cast<uint8_t>(std::min<int>(
              LogicalType::kMaxNumericPrecision,
              static_cast<int>(p1) + static_cast<int>(p2)));
          const uint8_t out_s = static_cast<uint8_t>(std::min<int>(
              LogicalType::kMaxNumericPrecision,
              static_cast<int>(s1) + static_cast<int>(s2)));
          out_type = LogicalType::Numeric(out_p, out_s);
        } else {
          const uint8_t out_s =
              std::max<uint8_t>(LogicalType::kDefaultNumericScale,
                                std::max(s1, s2));
          const int int_digits = static_cast<int>(p1 - s1) + static_cast<int>(s2);
          const uint8_t out_p = static_cast<uint8_t>(std::min<int>(
              LogicalType::kMaxNumericPrecision,
              int_digits + static_cast<int>(out_s)));
          out_type = LogicalType::Numeric(out_p, out_s);
        }

        return std::make_unique<BoundBinaryExpr>(
            TranslateBinaryOp(bin.op), out_type, std::move(lhs),
            std::move(rhs));
      }

      if (common.id != TypeId::SQL_NULL) {
        lhs = EnsureCast(std::move(lhs), common);
        rhs = EnsureCast(std::move(rhs), common);
      }

      return std::make_unique<BoundBinaryExpr>(
          TranslateBinaryOp(bin.op), common, std::move(lhs), std::move(rhs));
    }

    case ast::ExprKind::BOOL_OP: {
      const auto& bool_expr = static_cast<const ast::BoolOpExpr&>(expr);

      BoolOp bound_op = BoolOp::AND;
      std::string op_name = "AND";
      if (bool_expr.op == ast::BoolOp::OR) {
        bound_op = BoolOp::OR;
        op_name = "OR";
      } else if (bool_expr.op == ast::BoolOp::NOT) {
        bound_op = BoolOp::NOT;
        op_name = "NOT";
      }

      std::vector<std::unique_ptr<BoundExpr>> bound_args;
      bound_args.reserve(bool_expr.args.size());
      for (const auto& ast_arg : bool_expr.args) {
        auto arg_res =
            BindExpr(*ast_arg, ctx, LogicalType{TypeId::BOOLEAN});
        if (!arg_res.ok()) {
          return arg_res.status();
        }
        std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
        const TypeId tid = arg->return_type.id;
        if (tid != TypeId::BOOLEAN && tid != TypeId::SQL_NULL) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "argument of " + op_name + " must be type BOOLEAN, not type " +
                  arg->return_type.Name());
        }
        if (tid == TypeId::SQL_NULL) {
          arg = EnsureCast(std::move(arg), LogicalType{TypeId::BOOLEAN});
        }
        bound_args.push_back(std::move(arg));
      }

      return std::make_unique<BoundBoolExpr>(bound_op, std::move(bound_args));
    }

    case ast::ExprKind::NULL_TEST: {
      const auto& nt = static_cast<const ast::NullTestExpr&>(expr);
      auto bound_arg = BindExpr(*nt.arg, ctx);
      if (!bound_arg.ok()) {
        return bound_arg.status();
      }
      const NullTestOp op = (nt.test_kind == ast::NullTestKind::IS_NULL)
                                ? NullTestOp::IS_NULL
                                : NullTestOp::IS_NOT_NULL;
      return std::make_unique<BoundNullTestExpr>(op,
                                                 std::move(bound_arg.value()));
    }

    case ast::ExprKind::TYPE_CAST: {
      const auto& tc = static_cast<const ast::TypeCastExpr&>(expr);
      if ((tc.is_regclass || tc.is_regtype) &&
          tc.arg->kind == ast::ExprKind::LITERAL) {
        const auto& lit = static_cast<const ast::LiteralExpr&>(*tc.arg);
        if (!lit.value.IsNull() && lit.value.Type().id == TypeId::TEXT) {
          if (tc.is_regclass) {
            auto oid_res =
                ResolveRegclassLiteral(lit.value.GetText(), ctx.catalog);
            if (!oid_res.ok()) {
              return oid_res.status();
            }
            return std::make_unique<BoundConstantExpr>(
                Value::MakeInt8(oid_res.value()));
          }
          auto num_res = Value::ParseFromText(LogicalType{TypeId::INT8},
                                              lit.value.GetText());
          if (num_res.ok()) {
            return std::make_unique<BoundConstantExpr>(num_res.value());
          }
          auto type_oid = LookupPgTypeOidByName(lit.value.GetText());
          if (!type_oid.has_value()) {
            return Status::Error(
                SqlState::UNDEFINED_OBJECT,
                "type \"" + lit.value.GetText() + "\" does not exist");
          }
          return std::make_unique<BoundConstantExpr>(
              Value::MakeInt8(*type_oid));
        }
      }

      const bool direct_param_target =
          (tc.arg->kind == ast::ExprKind::PARAM) ||
          (tc.arg->kind == ast::ExprKind::UNARY_OP &&
           tc.target_type.IsNumeric());
      const LogicalType arg_expected =
          direct_param_target ? tc.target_type : LogicalType{TypeId::SQL_NULL};
      auto bound_arg = BindExpr(*tc.arg, ctx, arg_expected);
      if (!bound_arg.ok()) {
        return bound_arg.status();
      }
      if (!IsExplicitCastSupported(bound_arg.value()->return_type,
                                   tc.target_type)) {
        return Status::Error(
            SqlState::FEATURE_NOT_SUPPORTED,
            "cannot cast type " + bound_arg.value()->return_type.Name() +
                " to " + tc.target_type.Name());
      }
      return std::make_unique<BoundCastExpr>(std::move(bound_arg.value()),
                                             tc.target_type);
    }

    case ast::ExprKind::STAR:
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "'*' is only valid in a top-level SELECT target list");

    case ast::ExprKind::CASE: {
      const auto& cs = static_cast<const ast::CaseExpr&>(expr);

      std::unique_ptr<BoundExpr> simple_arg;
      if (cs.arg != nullptr) {
        auto arg_res = BindExpr(*cs.arg, ctx);
        if (!arg_res.ok()) {
          return arg_res.status();
        }
        simple_arg = std::move(arg_res.value());
      }

      std::vector<std::unique_ptr<BoundExpr>> conds;
      std::vector<std::unique_ptr<BoundExpr>> branches;
      std::vector<const ast::Expr*> branch_asts;
      conds.reserve(cs.whens.size());
      branches.reserve(cs.whens.size() + (cs.else_expr ? 1u : 0u));
      branch_asts.reserve(cs.whens.size() + (cs.else_expr ? 1u : 0u));

      for (const ast::CaseWhen& w : cs.whens) {
        if (simple_arg != nullptr) {
          // Desugar simple `CASE x WHEN v_i THEN ...` into searched
          // `CASE WHEN x = v_i THEN ...`, applying standard PG `=` promotion.
          auto val_res = BindExpr(*w.cond, ctx);
          if (!val_res.ok()) {
            return val_res.status();
          }
          auto cmp_res = BindComparisonPair(
              BinaryOp::EQ, "=", simple_arg->Clone(), std::move(val_res.value()),
              cs.arg.get(), w.cond.get(), ctx.params);
          if (!cmp_res.ok()) {
            return cmp_res.status();
          }
          conds.push_back(std::move(cmp_res.value()));
        } else {
          auto cond_res =
              BindExpr(*w.cond, ctx, LogicalType{TypeId::BOOLEAN});
          if (!cond_res.ok()) {
            return cond_res.status();
          }
          std::unique_ptr<BoundExpr> cond = std::move(cond_res.value());
          if (cond->return_type.id != TypeId::BOOLEAN &&
              cond->return_type.id != TypeId::SQL_NULL) {
            return Status::Error(
                SqlState::UNDEFINED_FUNCTION,
                "argument of CASE/WHEN must be type BOOLEAN, not type " +
                    cond->return_type.Name());
          }
          if (cond->return_type.id == TypeId::SQL_NULL) {
            cond = EnsureCast(std::move(cond), LogicalType{TypeId::BOOLEAN});
          }
          conds.push_back(std::move(cond));
        }

        auto res_bound = BindExpr(*w.result, ctx);
        if (!res_bound.ok()) {
          return res_bound.status();
        }
        branches.push_back(std::move(res_bound.value()));
        branch_asts.push_back(w.result.get());
      }

      if (cs.else_expr != nullptr) {
        auto else_bound = BindExpr(*cs.else_expr, ctx);
        if (!else_bound.ok()) {
          return else_bound.status();
        }
        branches.push_back(std::move(else_bound.value()));
        branch_asts.push_back(cs.else_expr.get());
      }

      auto common_res = ResolveCommonBranchType(
          &branches, branch_asts, "CASE", ctx.params, expected_type);
      if (!common_res.ok()) {
        return common_res.status();
      }
      const LogicalType common = common_res.value();

      std::vector<BoundCaseWhen> bound_whens;
      bound_whens.reserve(cs.whens.size());
      for (size_t i = 0; i < cs.whens.size(); ++i) {
        bound_whens.push_back(BoundCaseWhen{
            std::move(conds[i]),
            std::move(branches[i]),
        });
      }

      std::unique_ptr<BoundExpr> bound_else;
      if (cs.else_expr != nullptr) {
        bound_else = std::move(branches.back());
      }

      return std::make_unique<BoundCaseExpr>(common, std::move(bound_whens),
                                             std::move(bound_else));
    }

    case ast::ExprKind::COALESCE: {
      const auto& co = static_cast<const ast::CoalesceExpr&>(expr);
      if (co.args.empty()) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "COALESCE requires at least one argument");
      }

      std::vector<std::unique_ptr<BoundExpr>> bound_args;
      std::vector<const ast::Expr*> arg_asts;
      bound_args.reserve(co.args.size());
      arg_asts.reserve(co.args.size());

      for (const auto& ast_arg : co.args) {
        auto arg_res = BindExpr(*ast_arg, ctx);
        if (!arg_res.ok()) {
          return arg_res.status();
        }
        bound_args.push_back(std::move(arg_res.value()));
        arg_asts.push_back(ast_arg.get());
      }

      auto common_res = ResolveCommonBranchType(
          &bound_args, arg_asts, "COALESCE", ctx.params, expected_type);
      if (!common_res.ok()) {
        return common_res.status();
      }

      return std::make_unique<BoundCoalesceExpr>(common_res.value(),
                                                 std::move(bound_args));
    }

    case ast::ExprKind::FUNC_CALL: {
      const auto& fc = static_cast<const ast::FuncCallExpr&>(expr);

      const bool is_agg_name =
          (fc.func_name == "count" || fc.func_name == "sum" ||
           fc.func_name == "avg" || fc.func_name == "min" ||
           fc.func_name == "max" || fc.func_name == "string_agg");

      if (is_agg_name) {
        if (!ctx.allow_aggregates) {
          return Status::Error(
              SqlState::GROUPING_ERROR,
              "aggregate functions are not allowed in this clause");
        }
        if (ctx.inside_aggregate) {
          return Status::Error(SqlState::GROUPING_ERROR,
                               "aggregate function calls cannot be nested");
        }

        if (fc.agg_star) {
          if (fc.func_name != "count" || !fc.args.empty()) {
            return Status::Error(
                SqlState::UNDEFINED_FUNCTION,
                "function " + fc.func_name + "(*) does not exist");
          }
          auto agg = std::make_unique<BoundAggExpr>(
              AggFuncKind::COUNT_STAR, LogicalType{TypeId::INT8}, nullptr);
          RecordUniqueAggregate(*agg, ctx.collected_aggs);
          return agg;
        }

        if (fc.func_name == "string_agg") {
          if (fc.args.size() != 2) {
            return Status::Error(
                SqlState::UNDEFINED_FUNCTION,
                "function string_agg expects 2 arguments, got " +
                    std::to_string(fc.args.size()));
          }
          BindContext arg_ctx = ctx;
          arg_ctx.inside_aggregate = true;
          arg_ctx.collected_aggs = nullptr;
          auto val_res =
              BindExpr(*fc.args[0], arg_ctx, LogicalType{TypeId::TEXT});
          if (!val_res.ok()) return val_res.status();
          auto sep_res =
              BindExpr(*fc.args[1], arg_ctx, LogicalType{TypeId::TEXT});
          if (!sep_res.ok()) return sep_res.status();

          std::unique_ptr<BoundExpr> val_expr =
              EnsureCast(std::move(val_res.value()), LogicalType{TypeId::TEXT});
          std::unique_ptr<BoundExpr> sep_expr =
              EnsureCast(std::move(sep_res.value()), LogicalType{TypeId::TEXT});
          auto agg = std::make_unique<BoundAggExpr>(
              AggFuncKind::STRING_AGG, LogicalType{TypeId::TEXT},
              std::move(val_expr), std::move(sep_expr));
          RecordUniqueAggregate(*agg, ctx.collected_aggs);
          return agg;
        }

        if (fc.args.size() != 1) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function " + fc.func_name + " expects 1 argument, got " +
                  std::to_string(fc.args.size()));
        }

        // Disallow nested aggregates inside the aggregate argument while
        // preserving the active FROM table bindings.
        BindContext arg_ctx = ctx;
        arg_ctx.inside_aggregate = true;
        arg_ctx.collected_aggs = nullptr;
        auto arg_res = BindExpr(*fc.args[0], arg_ctx);
        if (!arg_res.ok()) {
          return arg_res.status();
        }
        std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
        const LogicalType arg_type = arg->return_type;

        AggFuncKind kind = AggFuncKind::COUNT;
        LogicalType ret_type{TypeId::INVALID};

        if (fc.func_name == "count") {
          kind = AggFuncKind::COUNT;
          ret_type = LogicalType{TypeId::INT8};
        } else if (fc.func_name == "sum") {
          kind = AggFuncKind::SUM;
          if (arg->kind == BoundExprKind::PARAM &&
              arg_type.id == TypeId::SQL_NULL) {
            return std::make_unique<BoundAggExpr>(
                kind, LogicalType{TypeId::SQL_NULL}, std::move(arg));
          }
          if (arg_type.id == TypeId::INT4 || arg_type.id == TypeId::INT8) {
            ret_type = LogicalType{TypeId::INT8};
          } else if (arg_type.id == TypeId::FLOAT8) {
            ret_type = LogicalType{TypeId::FLOAT8};
          } else if (arg_type.id == TypeId::NUMERIC) {
            const uint8_t s = (arg_type.precision == 0)
                                  ? LogicalType::kDefaultNumericScale
                                  : arg_type.scale;
            ret_type = LogicalType::Numeric(LogicalType::kMaxNumericPrecision,
                                            s);
          } else {
            return Status::Error(
                SqlState::UNDEFINED_FUNCTION,
                "function sum(" + arg_type.Name() + ") does not exist");
          }
        } else if (fc.func_name == "avg") {
          kind = AggFuncKind::AVG;
          if (arg->kind == BoundExprKind::PARAM &&
              arg_type.id == TypeId::SQL_NULL) {
            return std::make_unique<BoundAggExpr>(
                kind, LogicalType{TypeId::SQL_NULL}, std::move(arg));
          }
          if (arg_type.id == TypeId::INT4 || arg_type.id == TypeId::INT8 ||
              arg_type.id == TypeId::FLOAT8) {
            ret_type = LogicalType{TypeId::FLOAT8};
          } else if (arg_type.id == TypeId::NUMERIC) {
            const uint8_t in_s = (arg_type.precision == 0)
                                     ? LogicalType::kDefaultNumericScale
                                     : arg_type.scale;
            const uint8_t out_s =
                std::max<uint8_t>(LogicalType::kDefaultNumericScale, in_s);
            ret_type = LogicalType::Numeric(LogicalType::kMaxNumericPrecision,
                                            out_s);
          } else {
            return Status::Error(
                SqlState::UNDEFINED_FUNCTION,
                "function avg(" + arg_type.Name() + ") does not exist");
          }
        } else {
          kind = (fc.func_name == "min") ? AggFuncKind::MIN : AggFuncKind::MAX;
          if (arg_type.id == TypeId::INVALID) {
            return Status::Error(
                SqlState::UNDEFINED_FUNCTION,
                "function " + fc.func_name + "(" + arg_type.Name() +
                    ") does not exist");
          }
          ret_type = arg_type;
        }

        auto agg = std::make_unique<BoundAggExpr>(kind, ret_type,
                                                  std::move(arg));
        RecordUniqueAggregate(*agg, ctx.collected_aggs);
        return agg;
      }

      if (fc.agg_star) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "function " + fc.func_name + "(*) does not exist");
      }

      if (fc.func_name == "nullif") {
        if (fc.args.size() != 2) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function nullif requires exactly 2 arguments");
        }

        auto a_res = BindExpr(*fc.args[0], ctx);
        if (!a_res.ok()) {
          return a_res.status();
        }
        auto b_res = BindExpr(*fc.args[1], ctx);
        if (!b_res.ok()) {
          return b_res.status();
        }

        std::unique_ptr<BoundExpr> a_expr = std::move(a_res.value());
        std::unique_ptr<BoundExpr> b_expr = std::move(b_res.value());

        // Resolve NULLIF(a, b) result type: normally `a`'s type, except when
        // `a` is untyped NULL or a bare string literal paired with a concrete
        // non-TEXT peer `b`.
        LogicalType result_type = a_expr->return_type;
        if (result_type.id == TypeId::SQL_NULL &&
            b_expr->return_type.id != TypeId::SQL_NULL) {
          result_type = b_expr->return_type;
        } else if (b_expr->return_type.id != TypeId::TEXT &&
                   b_expr->return_type.id != TypeId::SQL_NULL &&
                   IsStringLiteral(*fc.args[0])) {
          result_type = b_expr->return_type;
          a_expr = EnsureCast(std::move(a_expr), result_type);
        }

        auto cmp_res = BindComparisonPair(
            BinaryOp::EQ, "=", a_expr->Clone(), std::move(b_expr),
            fc.args[0].get(), fc.args[1].get(), ctx.params);
        if (!cmp_res.ok()) {
          return cmp_res.status();
        }

        a_expr = EnsureCast(std::move(a_expr), result_type);

        // Desugar NULLIF(a, b) cleanly to `CASE WHEN a = b THEN NULL ELSE a END`.
        std::vector<BoundCaseWhen> whens;
        whens.push_back(BoundCaseWhen{
            std::move(cmp_res.value()),
            std::make_unique<BoundConstantExpr>(Value::Null(result_type)),
        });
        return std::make_unique<BoundCaseExpr>(
            result_type, std::move(whens), std::move(a_expr));
      }

      auto bind_text_arg =
          [&](const ast::Expr& ast_arg) -> Result<std::unique_ptr<BoundExpr>> {
        auto r = BindExpr(ast_arg, ctx, LogicalType{TypeId::TEXT});
        if (!r.ok()) return r.status();
        std::unique_ptr<BoundExpr> b = std::move(r.value());
        if (b->return_type.id != TypeId::TEXT &&
            b->return_type.id != TypeId::SQL_NULL) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function " + fc.func_name + " argument has incompatible type " +
                  b->return_type.Name());
        }
        return EnsureCast(std::move(b), LogicalType{TypeId::TEXT});
      };

      auto bind_int_arg =
          [&](const ast::Expr& ast_arg,
              LogicalType target) -> Result<std::unique_ptr<BoundExpr>> {
        auto r = BindExpr(ast_arg, ctx, target);
        if (!r.ok()) return r.status();
        std::unique_ptr<BoundExpr> b = std::move(r.value());
        if (b->return_type.id == TypeId::TEXT && IsStringLiteral(ast_arg)) {
          return EnsureCast(std::move(b), target);
        }
        if (b->return_type.id != TypeId::INT4 &&
            b->return_type.id != TypeId::INT8 &&
            b->return_type.id != TypeId::SQL_NULL) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function " + fc.func_name + " argument has incompatible type " +
                  b->return_type.Name());
        }
        return EnsureCast(std::move(b), target);
      };

      auto bind_bool_arg =
          [&](const ast::Expr& ast_arg) -> Result<std::unique_ptr<BoundExpr>> {
        const LogicalType target{TypeId::BOOLEAN};
        auto r = BindExpr(ast_arg, ctx, target);
        if (!r.ok()) return r.status();
        std::unique_ptr<BoundExpr> b = std::move(r.value());
        if (b->return_type.id == TypeId::TEXT && IsStringLiteral(ast_arg)) {
          return EnsureCast(std::move(b), target);
        }
        if (b->return_type.id != TypeId::BOOLEAN &&
            b->return_type.id != TypeId::SQL_NULL) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function " + fc.func_name + " argument has incompatible type " +
                  b->return_type.Name());
        }
        return EnsureCast(std::move(b), target);
      };

      if (fc.func_name == "current_schema" ||
          fc.func_name == "current_database" || fc.func_name == "version") {
        if (!fc.args.empty()) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function " + fc.func_name + "() expects 0 arguments, got " +
                  std::to_string(fc.args.size()));
        }
        const ScalarFuncKind kind =
            (fc.func_name == "current_schema")
                ? ScalarFuncKind::CURRENT_SCHEMA
                : ((fc.func_name == "current_database")
                       ? ScalarFuncKind::CURRENT_DATABASE
                       : ScalarFuncKind::VERSION);
        return std::make_unique<BoundScalarFuncExpr>(
            kind, LogicalType{TypeId::TEXT},
            std::vector<std::unique_ptr<BoundExpr>>{});
      }

      if (fc.func_name == "pg_get_userbyid" ||
          fc.func_name == "pg_table_is_visible") {
        if (fc.args.size() != 1) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function " + fc.func_name + " expects 1 argument, got " +
                  std::to_string(fc.args.size()));
        }
        auto arg_res = bind_int_arg(*fc.args[0], LogicalType{TypeId::INT8});
        if (!arg_res.ok()) return arg_res.status();
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(arg_res.value()));
        const bool is_vis = (fc.func_name == "pg_table_is_visible");
        return std::make_unique<BoundScalarFuncExpr>(
            is_vis ? ScalarFuncKind::PG_TABLE_IS_VISIBLE
                   : ScalarFuncKind::PG_GET_USERBYID,
            LogicalType{is_vis ? TypeId::BOOLEAN : TypeId::TEXT},
            std::move(args));
      }

      if (fc.func_name == "format_type") {
        if (fc.args.size() != 2) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function format_type expects 2 arguments, got " +
                  std::to_string(fc.args.size()));
        }
        auto oid_res = bind_int_arg(*fc.args[0], LogicalType{TypeId::INT8});
        if (!oid_res.ok()) return oid_res.status();
        auto mod_res = bind_int_arg(*fc.args[1], LogicalType{TypeId::INT4});
        if (!mod_res.ok()) return mod_res.status();
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(oid_res.value()));
        args.push_back(std::move(mod_res.value()));
        return std::make_unique<BoundScalarFuncExpr>(
            ScalarFuncKind::FORMAT_TYPE, LogicalType{TypeId::TEXT},
            std::move(args));
      }

      if (fc.func_name == "pg_get_expr") {
        if (fc.args.size() < 2 || fc.args.size() > 3) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function pg_get_expr expects 2 or 3 arguments, got " +
                  std::to_string(fc.args.size()));
        }
        auto expr_res = bind_text_arg(*fc.args[0]);
        if (!expr_res.ok()) return expr_res.status();
        auto rel_res = bind_int_arg(*fc.args[1], LogicalType{TypeId::INT8});
        if (!rel_res.ok()) return rel_res.status();
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(expr_res.value()));
        args.push_back(std::move(rel_res.value()));
        if (fc.args.size() == 3) {
          auto pretty_res = bind_bool_arg(*fc.args[2]);
          if (!pretty_res.ok()) return pretty_res.status();
          args.push_back(std::move(pretty_res.value()));
        }
        return std::make_unique<BoundScalarFuncExpr>(
            ScalarFuncKind::PG_GET_EXPR, LogicalType{TypeId::TEXT},
            std::move(args));
      }

      if (fc.func_name == "pg_get_indexdef") {
        if (fc.args.empty() || fc.args.size() > 3) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function pg_get_indexdef expects 1 to 3 arguments, got " +
                  std::to_string(fc.args.size()));
        }
        auto oid_res = bind_int_arg(*fc.args[0], LogicalType{TypeId::INT8});
        if (!oid_res.ok()) return oid_res.status();
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(oid_res.value()));
        if (fc.args.size() >= 2) {
          auto col_res = bind_int_arg(*fc.args[1], LogicalType{TypeId::INT4});
          if (!col_res.ok()) return col_res.status();
          args.push_back(std::move(col_res.value()));
        }
        if (fc.args.size() == 3) {
          auto pretty_res = bind_bool_arg(*fc.args[2]);
          if (!pretty_res.ok()) return pretty_res.status();
          args.push_back(std::move(pretty_res.value()));
        }
        return std::make_unique<BoundScalarFuncExpr>(
            ScalarFuncKind::PG_GET_INDEXDEF, LogicalType{TypeId::TEXT},
            std::move(args));
      }

      if (fc.func_name == "pg_get_constraintdef") {
        if (fc.args.empty() || fc.args.size() > 2) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function pg_get_constraintdef expects 1 or 2 arguments, got " +
                  std::to_string(fc.args.size()));
        }
        auto oid_res = bind_int_arg(*fc.args[0], LogicalType{TypeId::INT8});
        if (!oid_res.ok()) return oid_res.status();
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(oid_res.value()));
        if (fc.args.size() == 2) {
          auto pretty_res = bind_bool_arg(*fc.args[1]);
          if (!pretty_res.ok()) return pretty_res.status();
          args.push_back(std::move(pretty_res.value()));
        }
        return std::make_unique<BoundScalarFuncExpr>(
            ScalarFuncKind::PG_GET_CONSTRAINTDEF, LogicalType{TypeId::TEXT},
            std::move(args));
      }

      if (fc.func_name == "pg_partition_ancestors") {
        if (fc.args.size() != 1) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function pg_partition_ancestors expects 1 argument, got " +
                  std::to_string(fc.args.size()));
        }
        auto oid_res = bind_int_arg(*fc.args[0], LogicalType{TypeId::INT8});
        if (!oid_res.ok()) return oid_res.status();
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(oid_res.value()));
        return std::make_unique<BoundScalarFuncExpr>(
            ScalarFuncKind::PG_PARTITION_ANCESTORS, LogicalType{TypeId::INT8},
            std::move(args));
      }

      if (fc.func_name == "pg_get_statisticsobjdef_columns") {
        if (fc.args.size() != 1) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function pg_get_statisticsobjdef_columns expects 1 argument, "
              "got " +
                  std::to_string(fc.args.size()));
        }
        auto oid_res = bind_int_arg(*fc.args[0], LogicalType{TypeId::INT8});
        if (!oid_res.ok()) return oid_res.status();
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(oid_res.value()));
        return std::make_unique<BoundScalarFuncExpr>(
            ScalarFuncKind::PG_GET_STATISTICSOBJDEF_COLUMNS,
            LogicalType{TypeId::TEXT}, std::move(args));
      }

      if (fc.func_name == "pg_relation_is_publishable") {
        if (fc.args.size() != 1) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function pg_relation_is_publishable expects 1 argument, got " +
                  std::to_string(fc.args.size()));
        }
        auto oid_res = bind_int_arg(*fc.args[0], LogicalType{TypeId::INT8});
        if (!oid_res.ok()) return oid_res.status();
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(oid_res.value()));
        return std::make_unique<BoundScalarFuncExpr>(
            ScalarFuncKind::PG_RELATION_IS_PUBLISHABLE,
            LogicalType{TypeId::BOOLEAN}, std::move(args));
      }

      if (fc.func_name == "array_upper") {
        if (fc.args.size() != 2) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function array_upper expects 2 arguments, got " +
                  std::to_string(fc.args.size()));
        }
        auto arr_res = bind_text_arg(*fc.args[0]);
        if (!arr_res.ok()) return arr_res.status();
        auto dim_res = bind_int_arg(*fc.args[1], LogicalType{TypeId::INT4});
        if (!dim_res.ok()) return dim_res.status();
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(arr_res.value()));
        args.push_back(std::move(dim_res.value()));
        return std::make_unique<BoundScalarFuncExpr>(
            ScalarFuncKind::ARRAY_UPPER, LogicalType{TypeId::INT4},
            std::move(args));
      }

      if (fc.func_name == "__array_subscript") {
        if (fc.args.size() != 2) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "__array_subscript expects 2 arguments");
        }
        auto arr_res = bind_text_arg(*fc.args[0]);
        if (!arr_res.ok()) return arr_res.status();
        auto idx_res = bind_int_arg(*fc.args[1], LogicalType{TypeId::INT4});
        if (!idx_res.ok()) return idx_res.status();
        const LogicalType elem_type =
            (expected_type.id != TypeId::SQL_NULL &&
             expected_type.id != TypeId::INVALID)
                ? expected_type
                : LogicalType{TypeId::TEXT};
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(arr_res.value()));
        args.push_back(std::move(idx_res.value()));
        return std::make_unique<BoundScalarFuncExpr>(
            ScalarFuncKind::ARRAY_SUBSCRIPT, elem_type, std::move(args));
      }

      if (fc.func_name == "__array_op_any" ||
          fc.func_name == "__array_op_all") {
        if (fc.args.size() != 3) {
          return Status::Error(
              SqlState::INTERNAL_ERROR,
              "__array_op_any/all expects 3 arguments");
        }
        auto op_res = bind_text_arg(*fc.args[0]);
        if (!op_res.ok()) return op_res.status();
        auto lhs_res = BindExpr(*fc.args[1], ctx);
        if (!lhs_res.ok()) return lhs_res.status();
        auto rhs_res = bind_text_arg(*fc.args[2]);
        if (!rhs_res.ok()) return rhs_res.status();
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(op_res.value()));
        args.push_back(std::move(lhs_res.value()));
        args.push_back(std::move(rhs_res.value()));
        const ScalarFuncKind kind = (fc.func_name == "__array_op_all")
                                        ? ScalarFuncKind::ARRAY_OP_ALL
                                        : ScalarFuncKind::ARRAY_OP_ANY;
        return std::make_unique<BoundScalarFuncExpr>(
            kind, LogicalType{TypeId::BOOLEAN}, std::move(args));
      }

      if (fc.func_name == "array_to_string") {
        if (fc.args.size() < 2 || fc.args.size() > 3) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function array_to_string expects 2 or 3 arguments, got " +
                  std::to_string(fc.args.size()));
        }
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.reserve(fc.args.size());
        for (const auto& a : fc.args) {
          auto res = bind_text_arg(*a);
          if (!res.ok()) return res.status();
          args.push_back(std::move(res.value()));
        }
        return std::make_unique<BoundScalarFuncExpr>(
            ScalarFuncKind::ARRAY_TO_STRING, LogicalType{TypeId::TEXT},
            std::move(args));
      }

      if (fc.args.size() != 1) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "function " + fc.func_name + " expects 1 argument, got " +
                std::to_string(fc.args.size()));
      }

      LogicalType arg_expected{TypeId::SQL_NULL};
      if (fc.func_name == "lower" || fc.func_name == "upper" ||
          fc.func_name == "length" || fc.func_name == "char_length" ||
          fc.func_name == "character_length") {
        arg_expected = LogicalType{TypeId::TEXT};
      } else if (fc.func_name == "abs" && expected_type.IsNumeric()) {
        arg_expected = expected_type;
      }

      auto arg_res = BindExpr(*fc.args[0], ctx, arg_expected);
      if (!arg_res.ok()) {
        return arg_res.status();
      }
      std::unique_ptr<BoundExpr> arg = std::move(arg_res.value());
      const LogicalType arg_type = arg->return_type;

      if (fc.func_name == "abs") {
        if (!arg_type.IsNumeric() && arg_type.id != TypeId::SQL_NULL) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function abs(" + arg_type.Name() + ") does not exist");
        }
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(arg));
        return std::make_unique<BoundScalarFuncExpr>(
            ScalarFuncKind::ABS, arg_type, std::move(args));
      }

      if (fc.func_name == "lower" || fc.func_name == "upper") {
        if (arg_type.id != TypeId::TEXT && arg_type.id != TypeId::SQL_NULL) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function " + fc.func_name + "(" + arg_type.Name() +
                  ") does not exist");
        }
        arg = EnsureCast(std::move(arg), LogicalType{TypeId::TEXT});
        const ScalarFuncKind kind = (fc.func_name == "lower")
                                        ? ScalarFuncKind::LOWER
                                        : ScalarFuncKind::UPPER;
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(arg));
        return std::make_unique<BoundScalarFuncExpr>(
            kind, LogicalType{TypeId::TEXT}, std::move(args));
      }

      if (fc.func_name == "length" || fc.func_name == "char_length" ||
          fc.func_name == "character_length") {
        if (arg_type.id != TypeId::TEXT && arg_type.id != TypeId::SQL_NULL) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "function " + fc.func_name + "(" + arg_type.Name() +
                  ") does not exist");
        }
        arg = EnsureCast(std::move(arg), LogicalType{TypeId::TEXT});
        std::vector<std::unique_ptr<BoundExpr>> args;
        args.push_back(std::move(arg));
        return std::make_unique<BoundScalarFuncExpr>(
            ScalarFuncKind::LENGTH, LogicalType{TypeId::INT4}, std::move(args));
      }

      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "function " + fc.func_name + "() does not exist");
    }

    case ast::ExprKind::SUBQUERY: {
      const auto& sub_ast = static_cast<const ast::SubqueryExpr&>(expr);
      if (ctx.catalog == nullptr || sub_ast.subquery == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Binder: SubqueryExpr missing catalog or subquery");
      }

      auto sub_res = BindSelectNode(*sub_ast.subquery, *ctx.catalog, ctx.params,
                                    ctx.cte_scope, &ctx);
      if (!sub_res.ok()) {
        return sub_res.status();
      }
      std::unique_ptr<BoundSelect> bound_sub = std::move(sub_res.value());

      std::set<uint32_t> outer_cols_set;
      bool is_correlated = false;
      CollectOuterRefsFromSelect(*bound_sub, /*target_depth=*/1,
                                 &outer_cols_set, &is_correlated);
      std::vector<uint32_t> outer_cols(outer_cols_set.begin(),
                                       outer_cols_set.end());

      if (sub_ast.sub_kind == ast::SubqueryKind::EXISTS) {
        return std::make_unique<BoundSubqueryExpr>(
            SubqueryKind::EXISTS, LogicalType{TypeId::BOOLEAN}, nullptr,
            std::move(bound_sub), std::move(outer_cols), is_correlated);
      }

      if (bound_sub->select_list.size() != 1) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "subquery must return only one column");
      }

      if (sub_ast.sub_kind == ast::SubqueryKind::SCALAR) {
        const LogicalType ret_type = bound_sub->select_list[0].expr->return_type;
        return std::make_unique<BoundSubqueryExpr>(
            SubqueryKind::SCALAR, ret_type, nullptr, std::move(bound_sub),
            std::move(outer_cols), is_correlated);
      }

      if (sub_ast.sub_kind == ast::SubqueryKind::ARRAY) {
        return std::make_unique<BoundSubqueryExpr>(
            SubqueryKind::ARRAY, LogicalType{TypeId::TEXT}, nullptr,
            std::move(bound_sub), std::move(outer_cols), is_correlated);
      }

      // SubqueryKind::IN_SUBQUERY: bind `test_expr` in `ctx`, propagate `$n`
      // parameter types, coerce bare string literals, and unify both sides to
      // `CommonSuperType` so runtime KeyCodec equality sees identical types.
      if (sub_ast.test_expr == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Binder: IN subquery missing test_expr");
      }

      auto test_res = BindExpr(*sub_ast.test_expr, ctx);
      if (!test_res.ok()) {
        return test_res.status();
      }
      std::unique_ptr<BoundExpr> bound_test = std::move(test_res.value());
      std::unique_ptr<BoundExpr>& inner_expr = bound_sub->select_list[0].expr;

      const LogicalType test_t = bound_test->return_type;
      const LogicalType inner_t = inner_expr->return_type;
      if (test_t.id == TypeId::SQL_NULL && inner_t.id != TypeId::SQL_NULL) {
        PropagateParamType(bound_test.get(), inner_t, ctx.params,
                           /*allow_widen=*/true);
      } else if (inner_t.id == TypeId::SQL_NULL &&
                 test_t.id != TypeId::SQL_NULL) {
        PropagateParamType(inner_expr.get(), test_t, ctx.params,
                           /*allow_widen=*/true);
      } else if (test_t.id != TypeId::SQL_NULL &&
                 inner_t.id != TypeId::SQL_NULL) {
        PropagateParamType(bound_test.get(), inner_t, ctx.params,
                           /*allow_widen=*/true);
        if (!IsStringLiteral(*sub_ast.test_expr)) {
          PropagateParamType(inner_expr.get(), test_t, ctx.params,
                             /*allow_widen=*/true);
        }
      }

      if (inner_expr->return_type.id != TypeId::TEXT &&
          inner_expr->return_type.id != TypeId::SQL_NULL &&
          IsStringLiteral(*sub_ast.test_expr)) {
        bound_test = EnsureCast(std::move(bound_test), inner_expr->return_type);
      }

      const LogicalType common =
          CommonSuperType(bound_test->return_type, inner_expr->return_type);
      if (common.id == TypeId::INVALID) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "operator does not exist: " + bound_test->return_type.Name() +
                " = " + inner_expr->return_type.Name());
      }

      if (common.id != TypeId::SQL_NULL) {
        bound_test = EnsureCast(std::move(bound_test), common);
        inner_expr = EnsureCast(std::move(inner_expr), common);
      }

      return std::make_unique<BoundSubqueryExpr>(
          SubqueryKind::IN_SUBQUERY, LogicalType{TypeId::BOOLEAN},
          std::move(bound_test), std::move(bound_sub), std::move(outer_cols),
          is_correlated);
    }
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Binder: unknown ast::ExprKind");
}

// Applies PostgreSQL assignment coercion when storing `expr` (parsed from
// `ast_expr`) into a target column of type `target_type`.
Result<std::unique_ptr<BoundExpr>> CoerceForAssignment(
    std::unique_ptr<BoundExpr> expr, const ast::Expr& ast_expr,
    LogicalType target_type) {
  const LogicalType src_type = expr->return_type;
  if (src_type == target_type) {
    return expr;
  }

  // Untyped SQL NULL adapts to any concrete column type.
  if (src_type.id == TypeId::SQL_NULL) {
    return EnsureCast(std::move(expr), target_type);
  }

  // Numeric types assign across INT4 <-> INT8 <-> NUMERIC <-> FLOAT8 (checked
  // at runtime / constant-folding time for narrowing range violations -> 22003).
  if (src_type.IsNumeric() && target_type.IsNumeric()) {
    return EnsureCast(std::move(expr), target_type);
  }

  // DATE <-> TIMESTAMP assignment coercion (matches PostgreSQL assignment rules).
  if ((src_type.id == TypeId::DATE && target_type.id == TypeId::TIMESTAMP) ||
      (src_type.id == TypeId::TIMESTAMP && target_type.id == TypeId::DATE)) {
    return EnsureCast(std::move(expr), target_type);
  }

  // Every concrete type can be formatted to TEXT on assignment in PostgreSQL.
  if (target_type.id == TypeId::TEXT) {
    return EnsureCast(std::move(expr), target_type);
  }

  // Bare string literals behave like PostgreSQL `unknown` constants and coerce
  // to BOOLEAN / INT4 / INT8 / FLOAT8 via PG text input parsing (`22P02` /
  // `22003` if invalid).
  if (src_type.id == TypeId::TEXT && IsStringLiteral(ast_expr)) {
    return EnsureCast(std::move(expr), target_type);
  }

  return Status::Error(
      SqlState::UNDEFINED_FUNCTION,
      "column is of type " + target_type.Name() +
          " but expression is of type " + src_type.Name());
}

Result<std::unique_ptr<BoundStatement>> BindCreateTable(
    const ast::CreateTableStmt& stmt) {
  if (stmt.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
  }
  if (stmt.columns.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "table \"" + stmt.table_name +
                             "\" must have at least one column");
  }

  CreateTableRequest req;
  req.schema_name = NormalizeSchemaName(stmt.schema_name);
  if (req.schema_name == "pg_catalog") {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "permission denied to create system catalog table \"pg_catalog." +
            stmt.table_name + "\"");
  }
  req.table_name = stmt.table_name;
  req.if_not_exists = stmt.if_not_exists;
  req.columns.reserve(stmt.columns.size());

  std::unordered_map<std::string_view, uint32_t> col_indices;
  col_indices.reserve(stmt.columns.size());

  for (size_t i = 0; i < stmt.columns.size(); ++i) {
    const ast::ColumnSpec& spec = stmt.columns[i];
    if (spec.name.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "column name cannot be empty");
    }

    const uint32_t idx = static_cast<uint32_t>(i);
    req.columns.push_back(ColumnDef{
        idx,
        spec.name,
        spec.type,
        spec.nullable,
    });

    if (!col_indices.emplace(req.columns.back().name, idx).second) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "column \"" + spec.name + "\" specified more than once");
    }

    if (spec.is_primary_key) {
      req.columns.back().nullable = false;
      req.pk_column_names.push_back(spec.name);
    }
  }

  if (!stmt.table_pk_cols.empty()) {
    std::unordered_set<uint32_t> seen_pk;
    for (const std::string& pk_name : stmt.table_pk_cols) {
      const auto it = col_indices.find(pk_name);
      if (it == col_indices.end()) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + pk_name + "\" named in key does not exist");
      }
      if (!seen_pk.insert(it->second).second) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "column \"" + pk_name +
                "\" appears twice in primary key constraint");
      }
      req.columns[it->second].nullable = false;
      req.pk_column_names.push_back(pk_name);
    }
  }

  if (req.pk_column_names.empty() &&
      col_indices.find(Catalog::kHiddenRowIdColumnName) != col_indices.end()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "column name \"_rowid\" conflicts with internal row identifier");
  }

  return std::make_unique<BoundCreateTable>(std::move(req));
}

Result<std::unique_ptr<BoundStatement>> BindDropTable(
    const ast::DropTableStmt& stmt) {
  if (stmt.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
  }
  std::string schema = NormalizeSchemaName(stmt.schema_name);
  if (schema == "pg_catalog") {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot drop system catalog relation \"pg_catalog." + stmt.table_name +
            "\"");
  }
  return std::make_unique<BoundDropTable>(
      std::move(schema), stmt.table_name, stmt.if_exists);
}

Result<std::unique_ptr<BoundStatement>> BindInsert(
    const ast::InsertStmt& stmt, const Catalog& catalog,
    ParamBindState* params) {
  if (Status st = RejectVirtualCatalogWrite(catalog, stmt.schema_name,
                                            stmt.table_name, "insert into");
      !st.ok()) {
    return st;
  }

  auto table_res = catalog.GetTable(stmt.schema_name, stmt.table_name);
  if (!table_res.ok()) {
    return table_res.status();
  }
  std::shared_ptr<const TableCatalogEntry> table = std::move(table_res.value());

  const uint32_t user_col_count = UserColumnCount(*table);
  std::vector<uint32_t> target_col_indices;

  if (stmt.columns.empty()) {
    target_col_indices.reserve(user_col_count);
    for (uint32_t i = 0; i < user_col_count; ++i) {
      target_col_indices.push_back(i);
    }
  } else {
    target_col_indices.reserve(stmt.columns.size());
    std::unordered_set<uint32_t> seen_cols;
    for (const std::string& col_name : stmt.columns) {
      const std::optional<uint32_t> col_idx = table->FindColumnIndex(col_name);
      if (!col_idx.has_value() || *col_idx >= user_col_count) {
        return Status::Error(
            SqlState::UNDEFINED_COLUMN,
            "column \"" + col_name + "\" of relation \"" + table->table_name +
                "\" does not exist");
      }
      if (!seen_cols.insert(*col_idx).second) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "column \"" + col_name + "\" specified more than once");
      }
      target_col_indices.push_back(*col_idx);
    }
  }

  if (stmt.values_rows.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "INSERT VALUES must contain at least one row");
  }

  auto bound = std::make_unique<BoundInsert>();
  bound->table = table;
  bound->column_indices = target_col_indices;
  bound->rows.reserve(stmt.values_rows.size());

  // VALUES rows have no FROM table in scope; any ColumnRef fails with 42703.
  BindContext empty_ctx{};
  empty_ctx.params = params;
  empty_ctx.catalog = &catalog;

  for (const auto& ast_row : stmt.values_rows) {
    if (ast_row.size() != target_col_indices.size()) {
      const std::string msg =
          ast_row.size() > target_col_indices.size()
              ? "INSERT has more expressions than target columns"
              : "INSERT has more target columns than expressions";
      return Status::Error(SqlState::SYNTAX_ERROR, msg);
    }

    std::vector<std::unique_ptr<BoundExpr>> aligned_row(user_col_count);
    for (size_t i = 0; i < target_col_indices.size(); ++i) {
      const uint32_t col_idx = target_col_indices[i];
      auto expr_res =
          BindExpr(*ast_row[i], empty_ctx, table->columns[col_idx].type);
      if (!expr_res.ok()) {
        return expr_res.status();
      }

      auto coerced_res = CoerceForAssignment(
          std::move(expr_res.value()), *ast_row[i], table->columns[col_idx].type);
      if (!coerced_res.ok()) {
        return coerced_res.status();
      }
      aligned_row[col_idx] = std::move(coerced_res.value());
    }

    // Fill any omitted columns with typed NULLs so PhysicalInsert validates
    // NOT NULL constraints uniformly with SQLSTATE 23502.
    for (uint32_t c = 0; c < user_col_count; ++c) {
      if (aligned_row[c] == nullptr) {
        aligned_row[c] = std::make_unique<BoundConstantExpr>(
            Value::Null(table->columns[c].type));
      }
    }

    bound->rows.push_back(std::move(aligned_row));
  }

  return bound;
}

// Binds an optional boolean predicate (`WHERE`, `JOIN ON`, or `HAVING`) in
// `ctx`, enforcing `BOOLEAN` or untyped `SQL_NULL` (cast to `BOOLEAN`).
Result<std::unique_ptr<BoundExpr>> BindBooleanPredicate(
    const ast::Expr* pred_ast, const BindContext& ctx,
    std::string_view clause_name) {
  if (pred_ast == nullptr) {
    return std::unique_ptr<BoundExpr>{nullptr};
  }

  auto pred_res = BindExpr(*pred_ast, ctx, LogicalType{TypeId::BOOLEAN});
  if (!pred_res.ok()) {
    return pred_res.status();
  }

  std::unique_ptr<BoundExpr> pred = std::move(pred_res.value());
  const TypeId tid = pred->return_type.id;
  if (tid != TypeId::BOOLEAN && tid != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "argument of " + std::string(clause_name) +
            " must be type BOOLEAN, not type " + pred->return_type.Name());
  }
  if (tid == TypeId::SQL_NULL) {
    pred = EnsureCast(std::move(pred), LogicalType{TypeId::BOOLEAN});
  }
  return pred;
}

// Lexical CTE scope carried across `SelectStmt`, nested derived tables,
// and chained CTEs. Each entry snapshots `visible_scope` (the scope active
// before that CTE was introduced) so re-binding a CTE referenced inside a
// shadowing inner `WITH` still sees its lexical definition environment.
struct CteScope;

struct CteBindingEntry {
  const ast::CteDef* def = nullptr;
  std::shared_ptr<const CteScope> visible_scope;
};

struct CteScope {
  std::unordered_map<std::string, CteBindingEntry> entries;
};

// Resolves effective `(name, type)` output columns for a bound derived table or
// CTE, applying optional `col_aliases` overrides and rejecting excess aliases
// with SQLSTATE `42601`.
Result<std::pair<std::vector<BoundRelationColumn>, std::vector<std::string>>>
BuildSubqueryOutputColumns(const BoundSelect& sub,
                           const std::vector<std::string>& col_aliases,
                           std::string_view rel_label, bool is_cte) {
  if (col_aliases.size() > sub.select_list.size()) {
    const std::string kind = is_cte ? "WITH query" : "table";
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        kind + " \"" + std::string(rel_label) + "\" has " +
            std::to_string(sub.select_list.size()) +
            " columns available but " + std::to_string(col_aliases.size()) +
            " columns specified");
  }

  std::vector<BoundRelationColumn> rel_cols;
  std::vector<std::string> col_names;
  rel_cols.reserve(sub.select_list.size());
  col_names.reserve(sub.select_list.size());

  for (size_t i = 0; i < sub.select_list.size(); ++i) {
    std::string name =
        (i < col_aliases.size()) ? col_aliases[i] : sub.select_list[i].name;
    rel_cols.push_back(
        BoundRelationColumn{name, sub.select_list[i].expr->return_type});
    col_names.push_back(std::move(name));
  }

  return std::pair{std::move(rel_cols), std::move(col_names)};
}

// Binds an unqualified CTE reference or derived table into a fresh
// `BoundSubqueryTableRef` at `out_ctx->total_user_cols` and registers its
// columns into `out_ctx`.
Result<std::unique_ptr<BoundSubqueryTableRef>> BindSubqueryRelation(
    const ast::SelectStmt& query, const std::vector<std::string>& col_aliases,
    std::string alias, std::string_view err_label, bool is_cte,
    const Catalog& catalog, ParamBindState* params, const CteScope* scope,
    const BindContext* parent_ctx, BindContext* out_ctx) {
  auto sub_res = BindSelectNode(query, catalog, params, scope, parent_ctx);
  if (!sub_res.ok()) {
    return sub_res.status();
  }
  std::unique_ptr<BoundSelect> sub = std::move(sub_res.value());

  auto cols_res =
      BuildSubqueryOutputColumns(*sub, col_aliases, err_label, is_cte);
  if (!cols_res.ok()) {
    return cols_res.status();
  }
  auto [rel_cols, col_names] = std::move(cols_res.value());

  const uint32_t offset = out_ctx->total_user_cols;
  Status st = AddRelationBinding(
      out_ctx, TableBinding{"", "", alias, offset, std::move(rel_cols)});
  if (!st.ok()) {
    return st;
  }

  return std::make_unique<BoundSubqueryTableRef>(
      std::move(sub), std::move(alias), std::move(col_names), offset);
}

// Resolves a FROM relation reference to either a persistent `Catalog` user table
// or a virtual `pg_catalog` metadata relation (with `public` tables shadowing
// unqualified virtual names).
Result<std::unique_ptr<BoundTableRef>> BindCatalogOrVirtualTable(
    const ast::TableRef& tr, const Catalog& catalog, BindContext* out_ctx,
    std::shared_ptr<const TableCatalogEntry>* out_base_tbl) {
  const uint32_t offset = out_ctx->total_user_cols;

  auto bind_virtual =
      [&](VirtualTableKind vkind) -> Result<std::unique_ptr<BoundTableRef>> {
    const VirtualTableInfo& info = GetVirtualTableInfo(vkind);
    Status st = AddRelationBinding(
        out_ctx,
        TableBinding{"pg_catalog", std::string(info.name), tr.alias, offset,
                     MakeVirtualTableColumns(vkind)});
    if (!st.ok()) {
      return st;
    }
    if (out_base_tbl != nullptr) {
      *out_base_tbl = nullptr;
    }
    return std::make_unique<BoundVirtualTableRef>(
        vkind, std::string(info.name), tr.alias, offset);
  };

  if (tr.schema_name == "pg_catalog") {
    const auto vkind = LookupVirtualCatalogTable(tr.table_name);
    if (!vkind.has_value()) {
      return Status::Error(
          SqlState::UNDEFINED_TABLE,
          "relation \"pg_catalog." + tr.table_name + "\" does not exist");
    }
    return bind_virtual(*vkind);
  }

  auto table_res = catalog.GetTable(tr.schema_name, tr.table_name);
  if (table_res.ok()) {
    std::shared_ptr<const TableCatalogEntry> table =
        std::move(table_res.value());
    Status st = AddRelationBinding(
        out_ctx, TableBinding{table->schema_name, table->table_name, tr.alias,
                              offset, MakeBaseTableColumns(*table)});
    if (!st.ok()) {
      return st;
    }
    if (out_base_tbl != nullptr) {
      *out_base_tbl = table;
    }
    return std::make_unique<BoundBaseTableRef>(std::move(table), tr.alias,
                                               offset);
  }

  if (tr.schema_name.empty()) {
    const auto vkind = LookupVirtualCatalogTable(tr.table_name);
    if (vkind.has_value()) {
      return bind_virtual(*vkind);
    }
  }

  return table_res.status();
}

// Recursively binds a `FROM`-clause `ast::TableExpr` tree into a `BoundTableRef`
// tree, tracking flat 0-based `col_offset`s across joined relations and
// validating `ON` / `USING` join conditions inside the join's own subtree scope.
Result<std::unique_ptr<BoundTableRef>> BindTableExpr(
    const ast::TableExpr& node, const Catalog& catalog, ParamBindState* params,
    const CteScope* cte_scope, const BindContext* parent_ctx,
    BindContext* out_ctx) {
  out_ctx->params = params;
  out_ctx->parent = parent_ctx;
  out_ctx->cte_scope = cte_scope;
  out_ctx->catalog = &catalog;
  if (node.kind == ast::TableExprKind::TABLE_REF) {
    const auto& tr = static_cast<const ast::TableRefExpr&>(node).ref;

    // Unqualified table references check lexical CTE scope first so CTEs
    // shadow base and virtual tables while explicit `schema.tbl` bypasses
    // CTE scope and targets catalog tables directly (matching PostgreSQL).
    if (tr.schema_name.empty() && cte_scope != nullptr) {
      const auto it = cte_scope->entries.find(tr.table_name);
      if (it != cte_scope->entries.end()) {
        const CteBindingEntry& entry = it->second;
        std::string eff_alias = !tr.alias.empty() ? tr.alias : tr.table_name;
        auto sub_res = BindSubqueryRelation(
            *entry.def->query, entry.def->col_aliases, std::move(eff_alias),
            entry.def->name, /*is_cte=*/true, catalog, params,
            entry.visible_scope.get(), parent_ctx, out_ctx);
        if (!sub_res.ok()) return sub_res.status();
        return std::move(sub_res.value());
      }
    }

    return BindCatalogOrVirtualTable(tr, catalog, out_ctx, nullptr);
  }

  if (node.kind == ast::TableExprKind::SUBQUERY) {
    const auto& sub_ast = static_cast<const ast::SubqueryTableExpr&>(node);
    if (sub_ast.alias.empty()) {
      return Status::Error(SqlState::SYNTAX_ERROR,
                           "subquery in FROM must have an alias");
    }
    if (sub_ast.query == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Binder: SubqueryTableExpr missing query");
    }

    auto sub_res = BindSubqueryRelation(*sub_ast.query, sub_ast.col_aliases,
                                        sub_ast.alias, sub_ast.alias,
                                        /*is_cte=*/false, catalog, params,
                                        cte_scope, parent_ctx, out_ctx);
    if (!sub_res.ok()) return sub_res.status();
    return std::move(sub_res.value());
  }

  if (node.kind == ast::TableExprKind::TABLE_FUNC) {
    const auto& tf = static_cast<const ast::TableFuncExpr&>(node);
    if (tf.func_name != "generate_series") {
      return Status::Error(SqlState::FEATURE_NOT_SUPPORTED,
                           "feature not supported: table function '" +
                               tf.func_name + "'");
    }
    if (tf.args.size() < 2 || tf.args.size() > 3) {
      return Status::Error(
          SqlState::UNDEFINED_FUNCTION,
          "function generate_series expects 2 or 3 arguments, got " +
              std::to_string(tf.args.size()));
    }

    BindContext arg_ctx;
    arg_ctx.params = params;
    arg_ctx.parent = parent_ctx;
    arg_ctx.cte_scope = cte_scope;
    arg_ctx.catalog = &catalog;

    std::vector<std::unique_ptr<BoundExpr>> bound_args;
    bound_args.reserve(tf.args.size());
    bool any_int8 = false;
    for (const auto& a : tf.args) {
      auto arg_res = BindExpr(*a, arg_ctx, LogicalType{TypeId::INT4});
      if (!arg_res.ok()) return arg_res.status();
      const LogicalType t = arg_res.value()->return_type;
      if (t.id == TypeId::INT8) {
        any_int8 = true;
      } else if (t.id != TypeId::INT4 && t.id != TypeId::SQL_NULL) {
        return Status::Error(
            SqlState::UNDEFINED_FUNCTION,
            "function generate_series expects integer arguments, got " +
                t.Name());
      }
      bound_args.push_back(std::move(arg_res.value()));
    }

    const LogicalType col_type =
        any_int8 ? LogicalType{TypeId::INT8} : LogicalType{TypeId::INT4};
    for (auto& ba : bound_args) {
      ba = EnsureCast(std::move(ba), col_type);
    }

    const std::string eff_alias = !tf.alias.empty() ? tf.alias : tf.func_name;
    const std::string col_name =
        !tf.col_alias.empty() ? tf.col_alias : eff_alias;
    const uint32_t offset = out_ctx->total_user_cols;
    TableBinding binding{
        "pg_catalog",
        tf.func_name,
        eff_alias,
        offset,
        {BoundRelationColumn{col_name, col_type}},
    };
    Status st = AddRelationBinding(out_ctx, std::move(binding));
    if (!st.ok()) return st;

    return std::make_unique<BoundTableFuncRef>(
        tf.func_name, std::move(bound_args), eff_alias, col_name, col_type,
        offset);
  }

  const auto& join = static_cast<const ast::JoinTableExpr&>(node);
  if (join.left == nullptr || join.right == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Binder: JoinTableExpr missing left or right child");
  }

  // Bind left and right subtrees with contiguous offsets starting at
  // `out_ctx->total_user_cols`.
  BindContext left_ctx;
  left_ctx.total_user_cols = out_ctx->total_user_cols;
  left_ctx.params = params;
  left_ctx.parent = parent_ctx;
  left_ctx.cte_scope = cte_scope;
  left_ctx.catalog = &catalog;
  auto left_res = BindTableExpr(*join.left, catalog, params, cte_scope,
                                parent_ctx, &left_ctx);
  if (!left_res.ok()) {
    return left_res.status();
  }

  BindContext right_ctx;
  right_ctx.total_user_cols = left_ctx.total_user_cols;
  right_ctx.params = params;
  right_ctx.parent = parent_ctx;
  right_ctx.cte_scope = cte_scope;
  right_ctx.catalog = &catalog;
  auto right_res = BindTableExpr(*join.right, catalog, params, cte_scope,
                                 parent_ctx, &right_ctx);
  if (!right_res.ok()) {
    return right_res.status();
  }

  // Build the local join scope containing only `left_ctx` + `right_ctx` so
  // `ON` predicates cannot reference sibling tables outside this join subtree
  // (matching PostgreSQL scoping) and duplicate table/alias names fail (42712).
  BindContext join_ctx;
  join_ctx.total_user_cols = out_ctx->total_user_cols;
  join_ctx.allow_aggregates = false;
  join_ctx.params = params;
  join_ctx.parent = parent_ctx;
  join_ctx.cte_scope = cte_scope;
  join_ctx.catalog = &catalog;
  for (const TableBinding& b : left_ctx.tables) {
    Status st = AddTableBinding(&join_ctx, b);
    if (!st.ok()) return st;
  }
  for (const TableBinding& b : right_ctx.tables) {
    Status st = AddTableBinding(&join_ctx, b);
    if (!st.ok()) return st;
  }

  // Default visible column list for `ON` / `CROSS` joins (and during `ON`
  // predicate binding): left output columns followed by right output columns.
  join_ctx.columns.reserve(left_ctx.columns.size() + right_ctx.columns.size());
  for (const OutputColumnBinding& c : left_ctx.columns) {
    join_ctx.columns.push_back(c);
  }
  for (const OutputColumnBinding& c : right_ctx.columns) {
    join_ctx.columns.push_back(c);
  }

  std::unique_ptr<BoundExpr> bound_cond;
  if (join.condition != nullptr) {
    auto cond_res =
        BindBooleanPredicate(join.condition.get(), join_ctx, "JOIN/ON");
    if (!cond_res.ok()) {
      return cond_res.status();
    }
    bound_cond = std::move(cond_res.value());
  } else if (!join.using_cols.empty()) {
    // Desugar `JOIN ... USING (c1, c2, ...)` into `left.c1 = right.c1 AND ...`
    // and coalesce common columns in `join_ctx.columns` per PostgreSQL rules:
    //   1. `c1, c2, ...` in listed `USING` order (`left` for INNER/LEFT,
    //      `right` for RIGHT, `COALESCE(left, right)` for FULL, cast to the
    //      common supertype when operand types differ)
    //   2. Remaining non-USING columns from `left_ctx.columns`
    //   3. Remaining non-USING columns from `right_ctx.columns`
    std::vector<std::unique_ptr<BoundExpr>> eqs;
    eqs.reserve(join.using_cols.size());
    std::vector<OutputColumnBinding> coalesced_cols;
    coalesced_cols.reserve(join.using_cols.size());
    std::unordered_set<std::string_view> using_set;
    using_set.reserve(join.using_cols.size());

    for (const std::string& col_name : join.using_cols) {
      if (!using_set.insert(col_name).second) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "column name \"" + col_name +
                "\" appears more than once in USING clause");
      }

      const ast::ColumnRefExpr ref(col_name);
      auto l_col = ResolveColumnRef(ref, left_ctx);
      if (!l_col.ok()) {
        return l_col.status();
      }
      auto r_col = ResolveColumnRef(ref, right_ctx);
      if (!r_col.ok()) {
        return r_col.status();
      }

      std::unique_ptr<BoundExpr> l_expr = std::move(l_col.value());
      std::unique_ptr<BoundExpr> r_expr = std::move(r_col.value());

      const LogicalType common_type =
          CommonSuperType(l_expr->return_type, r_expr->return_type);
      std::unique_ptr<BoundExpr> merged_expr;
      if (common_type.id != TypeId::INVALID) {
        if (join.join_type == JoinType::FULL) {
          std::vector<std::unique_ptr<BoundExpr>> coalesce_args;
          coalesce_args.reserve(2);
          coalesce_args.push_back(EnsureCast(l_expr->Clone(), common_type));
          coalesce_args.push_back(EnsureCast(r_expr->Clone(), common_type));
          merged_expr = std::make_unique<BoundCoalesceExpr>(
              common_type, std::move(coalesce_args));
        } else if (join.join_type == JoinType::RIGHT) {
          merged_expr = EnsureCast(r_expr->Clone(), common_type);
        } else {
          merged_expr = EnsureCast(l_expr->Clone(), common_type);
        }
      }

      auto eq_res = BindComparisonPair(
          BinaryOp::EQ, "=", std::move(l_expr), std::move(r_expr),
          nullptr, nullptr, nullptr);
      if (!eq_res.ok()) {
        return eq_res.status();
      }
      eqs.push_back(std::move(eq_res.value()));
      coalesced_cols.push_back(OutputColumnBinding{
          col_name, std::shared_ptr<const BoundExpr>(std::move(merged_expr))});
    }

    if (eqs.size() == 1) {
      bound_cond = std::move(eqs[0]);
    } else {
      bound_cond =
          std::make_unique<BoundBoolExpr>(BoolOp::AND, std::move(eqs));
    }

    join_ctx.columns.clear();
    for (OutputColumnBinding& c : coalesced_cols) {
      join_ctx.columns.push_back(std::move(c));
    }
    for (const OutputColumnBinding& c : left_ctx.columns) {
      if (!using_set.contains(c.name)) {
        join_ctx.columns.push_back(c);
      }
    }
    for (const OutputColumnBinding& c : right_ctx.columns) {
      if (!using_set.contains(c.name)) {
        join_ctx.columns.push_back(c);
      }
    }
  }

  // Merge all validated bindings and visible output columns into `out_ctx`.
  for (const TableBinding& b : join_ctx.tables) {
    Status st = AddTableBinding(out_ctx, b);
    if (!st.ok()) return st;
  }
  for (OutputColumnBinding& c : join_ctx.columns) {
    out_ctx->columns.push_back(std::move(c));
  }

  return std::make_unique<BoundJoinRef>(
      join.join_type, std::move(left_res.value()),
      std::move(right_res.value()), std::move(bound_cond));
}

// Validates that every non-aggregated sub-expression in `expr` appears
// structurally in `group_by` (checked via `BoundExprEquals`) rather than
// referencing an ungrouped `BoundColumnRefExpr`. For nested `BoundSubqueryExpr`,
// validates `test_expr` normally and checks any `BoundOuterColRefExpr` whose
// `outer_depth == target_depth` against `group_by`.
Status ValidateGroupedExpr(const BoundExpr* expr,
                           const std::vector<std::unique_ptr<BoundExpr>>& group_by);

Status ValidateGroupedSubquerySelect(
    const BoundSelect& sel, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by);

Status ValidateGroupedSubqueryExprTree(
    const BoundExpr* expr, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by) {
  if (expr == nullptr) {
    return Status::Ok();
  }
  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::COLUMN_REF:
      return Status::Ok();

    case BoundExprKind::OUTER_COLUMN_REF: {
      const auto& oref = static_cast<const BoundOuterColRefExpr&>(*expr);
      if (oref.outer_depth == target_depth) {
        const BoundColumnRefExpr as_local(oref.outer_col_idx, oref.return_type,
                                          oref.col_name);
        return ValidateGroupedExpr(&as_local, group_by);
      }
      return Status::Ok();
    }

    case BoundExprKind::UNARY:
      return ValidateGroupedSubqueryExprTree(
          static_cast<const BoundUnaryExpr&>(*expr).arg.get(), target_depth,
          group_by);

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      Status st = ValidateGroupedSubqueryExprTree(b.left.get(), target_depth,
                                                  group_by);
      if (!st.ok()) return st;
      return ValidateGroupedSubqueryExprTree(b.right.get(), target_depth,
                                             group_by);
    }

    case BoundExprKind::BOOL:
      for (const auto& a : static_cast<const BoundBoolExpr&>(*expr).args) {
        Status st =
            ValidateGroupedSubqueryExprTree(a.get(), target_depth, group_by);
        if (!st.ok()) return st;
      }
      return Status::Ok();

    case BoundExprKind::NULL_TEST:
      return ValidateGroupedSubqueryExprTree(
          static_cast<const BoundNullTestExpr&>(*expr).arg.get(), target_depth,
          group_by);

    case BoundExprKind::CAST:
      return ValidateGroupedSubqueryExprTree(
          static_cast<const BoundCastExpr&>(*expr).arg.get(), target_depth,
          group_by);

    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      for (const auto& w : cs.whens) {
        Status st = ValidateGroupedSubqueryExprTree(w.cond.get(), target_depth,
                                                    group_by);
        if (!st.ok()) return st;
        st = ValidateGroupedSubqueryExprTree(w.result.get(), target_depth,
                                             group_by);
        if (!st.ok()) return st;
      }
      return ValidateGroupedSubqueryExprTree(cs.else_expr.get(), target_depth,
                                             group_by);
    }

    case BoundExprKind::COALESCE:
      for (const auto& a :
           static_cast<const BoundCoalesceExpr&>(*expr).args) {
        Status st =
            ValidateGroupedSubqueryExprTree(a.get(), target_depth, group_by);
        if (!st.ok()) return st;
      }
      return Status::Ok();

    case BoundExprKind::SCALAR_FUNC:
      for (const auto& a :
           static_cast<const BoundScalarFuncExpr&>(*expr).args) {
        Status st =
            ValidateGroupedSubqueryExprTree(a.get(), target_depth, group_by);
        if (!st.ok()) return st;
      }
      return Status::Ok();

    case BoundExprKind::AGGREGATE: {
      const auto& agg = static_cast<const BoundAggExpr&>(*expr);
      Status st = ValidateGroupedSubqueryExprTree(agg.arg.get(), target_depth,
                                                  group_by);
      if (!st.ok()) return st;
      return ValidateGroupedSubqueryExprTree(agg.delim.get(), target_depth,
                                             group_by);
    }

    case BoundExprKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(*expr);
      Status st = ValidateGroupedSubqueryExprTree(sub.test_expr.get(),
                                                  target_depth, group_by);
      if (!st.ok()) return st;
      if (sub.subquery != nullptr) {
        return ValidateGroupedSubquerySelect(*sub.subquery, target_depth + 1,
                                             group_by);
      }
      return Status::Ok();
    }
  }
  return Status::Ok();
}

Status ValidateGroupedSubqueryTableRef(
    const BoundTableRef* ref, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by) {
  if (ref == nullptr) {
    return Status::Ok();
  }
  switch (ref->kind) {
    case BoundTableRefKind::BASE_TABLE:
    case BoundTableRefKind::VIRTUAL_TABLE:
      return Status::Ok();
    case BoundTableRefKind::SUBQUERY: {
      const auto& s = static_cast<const BoundSubqueryTableRef&>(*ref);
      return s.subquery ? ValidateGroupedSubquerySelect(*s.subquery,
                                                      target_depth, group_by)
                        : Status::Ok();
    }
    case BoundTableRefKind::JOIN: {
      const auto& j = static_cast<const BoundJoinRef&>(*ref);
      Status st = ValidateGroupedSubqueryTableRef(j.left.get(), target_depth,
                                                  group_by);
      if (!st.ok()) return st;
      st = ValidateGroupedSubqueryTableRef(j.right.get(), target_depth,
                                           group_by);
      if (!st.ok()) return st;
      return ValidateGroupedSubqueryExprTree(j.condition.get(), target_depth,
                                             group_by);
    }
    case BoundTableRefKind::TABLE_FUNC: {
      const auto& tf = static_cast<const BoundTableFuncRef&>(*ref);
      for (const auto& a : tf.args) {
        Status st = ValidateGroupedSubqueryExprTree(a.get(), target_depth,
                                                    group_by);
        if (!st.ok()) return st;
      }
      return Status::Ok();
    }
  }
  return Status::Ok();
}

Status ValidateGroupedSubquerySelect(
    const BoundSelect& sel, uint32_t target_depth,
    const std::vector<std::unique_ptr<BoundExpr>>& group_by) {
  if (sel.set_left != nullptr) {
    Status st = ValidateGroupedSubquerySelect(*sel.set_left, target_depth,
                                              group_by);
    if (!st.ok()) return st;
  }
  if (sel.set_right != nullptr) {
    Status st = ValidateGroupedSubquerySelect(*sel.set_right, target_depth,
                                              group_by);
    if (!st.ok()) return st;
  }
  for (const auto& row : sel.values_rows) {
    for (const auto& cell : row) {
      Status st = ValidateGroupedSubqueryExprTree(cell.get(), target_depth,
                                                  group_by);
      if (!st.ok()) return st;
    }
  }
  Status st = ValidateGroupedSubqueryTableRef(sel.from_ref.get(), target_depth,
                                              group_by);
  if (!st.ok()) return st;
  st = ValidateGroupedSubqueryExprTree(sel.where_expr.get(), target_depth,
                                       group_by);
  if (!st.ok()) return st;
  for (const BoundSelectItem& item : sel.select_list) {
    st = ValidateGroupedSubqueryExprTree(item.expr.get(), target_depth,
                                         group_by);
    if (!st.ok()) return st;
  }
  for (const auto& gb : sel.group_by) {
    st = ValidateGroupedSubqueryExprTree(gb.get(), target_depth, group_by);
    if (!st.ok()) return st;
  }
  for (const auto& agg : sel.aggregates) {
    st = ValidateGroupedSubqueryExprTree(agg.get(), target_depth, group_by);
    if (!st.ok()) return st;
  }
  st = ValidateGroupedSubqueryExprTree(sel.having_expr.get(), target_depth,
                                       group_by);
  if (!st.ok()) return st;
  for (const BoundOrderByItem& ob : sel.order_by) {
    st = ValidateGroupedSubqueryExprTree(ob.expr.get(), target_depth, group_by);
    if (!st.ok()) return st;
  }
  return Status::Ok();
}

Status ValidateGroupedExpr(const BoundExpr* expr,
                           const std::vector<std::unique_ptr<BoundExpr>>& group_by) {
  if (expr == nullptr) {
    return Status::Ok();
  }
  if (expr->kind == BoundExprKind::AGGREGATE) {
    return Status::Ok();
  }
  for (const auto& gb : group_by) {
    if (gb != nullptr && BoundExprEquals(*expr, *gb)) {
      return Status::Ok();
    }
  }

  switch (expr->kind) {
    case BoundExprKind::CONSTANT:
    case BoundExprKind::PARAM:
    case BoundExprKind::OUTER_COLUMN_REF:
      return Status::Ok();

    case BoundExprKind::COLUMN_REF: {
      const auto& ref = static_cast<const BoundColumnRefExpr&>(*expr);
      return Status::Error(
          SqlState::GROUPING_ERROR,
          "column \"" + ref.col_name +
              "\" must appear in the GROUP BY clause or be used in an "
              "aggregate function");
    }

    case BoundExprKind::UNARY:
      return ValidateGroupedExpr(
          static_cast<const BoundUnaryExpr&>(*expr).arg.get(), group_by);

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(*expr);
      Status st = ValidateGroupedExpr(b.left.get(), group_by);
      if (!st.ok()) return st;
      return ValidateGroupedExpr(b.right.get(), group_by);
    }

    case BoundExprKind::BOOL:
      for (const auto& arg : static_cast<const BoundBoolExpr&>(*expr).args) {
        Status st = ValidateGroupedExpr(arg.get(), group_by);
        if (!st.ok()) return st;
      }
      return Status::Ok();

    case BoundExprKind::NULL_TEST:
      return ValidateGroupedExpr(
          static_cast<const BoundNullTestExpr&>(*expr).arg.get(), group_by);

    case BoundExprKind::CAST:
      return ValidateGroupedExpr(
          static_cast<const BoundCastExpr&>(*expr).arg.get(), group_by);

    case BoundExprKind::CASE: {
      const auto& cs = static_cast<const BoundCaseExpr&>(*expr);
      for (const auto& w : cs.whens) {
        Status st = ValidateGroupedExpr(w.cond.get(), group_by);
        if (!st.ok()) return st;
        st = ValidateGroupedExpr(w.result.get(), group_by);
        if (!st.ok()) return st;
      }
      return ValidateGroupedExpr(cs.else_expr.get(), group_by);
    }

    case BoundExprKind::COALESCE:
      for (const auto& arg :
           static_cast<const BoundCoalesceExpr&>(*expr).args) {
        Status st = ValidateGroupedExpr(arg.get(), group_by);
        if (!st.ok()) return st;
      }
      return Status::Ok();

    case BoundExprKind::SCALAR_FUNC:
      for (const auto& arg :
           static_cast<const BoundScalarFuncExpr&>(*expr).args) {
        Status st = ValidateGroupedExpr(arg.get(), group_by);
        if (!st.ok()) return st;
      }
      return Status::Ok();

    case BoundExprKind::AGGREGATE:
      return Status::Ok();

    case BoundExprKind::SUBQUERY: {
      const auto& sub = static_cast<const BoundSubqueryExpr&>(*expr);
      Status st = ValidateGroupedExpr(sub.test_expr.get(), group_by);
      if (!st.ok()) return st;
      if (sub.subquery != nullptr) {
        return ValidateGroupedSubquerySelect(*sub.subquery, /*target_depth=*/1,
                                             group_by);
      }
      return Status::Ok();
    }
  }

  return Status::Ok();
}

// Evaluates a constant integer `BoundExpr` for `LIMIT` / `OFFSET`, returning
// `std::nullopt` for SQL `NULL` (`LIMIT ALL` / `LIMIT NULL` / `OFFSET NULL`).
Result<std::optional<Value>> EvalConstantLimitExpr(const BoundExpr& expr) {
  switch (expr.kind) {
    case BoundExprKind::CONSTANT:
      return static_cast<const BoundConstantExpr&>(expr).value;

    case BoundExprKind::UNARY: {
      const auto& u = static_cast<const BoundUnaryExpr&>(expr);
      auto v_res = EvalConstantLimitExpr(*u.arg);
      if (!v_res.ok()) return v_res.status();
      if (!v_res.value().has_value()) return std::optional<Value>{std::nullopt};
      const Value& v = *v_res.value();
      if (v.IsNull()) return Value::Null(u.return_type);
      if (u.op == UnaryOp::PLUS) return v;
      if (v.Type().id == TypeId::INT4) {
        const int32_t x = v.GetInt4();
        if (x == std::numeric_limits<int32_t>::min()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        return Value::MakeInt4(-x);
      }
      if (v.Type().id == TypeId::INT8) {
        const int64_t x = v.GetInt8();
        if (x == std::numeric_limits<int64_t>::min()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "bigint out of range");
        }
        return Value::MakeInt8(-x);
      }
      return std::optional<Value>{std::nullopt};
    }

    case BoundExprKind::BINARY: {
      const auto& b = static_cast<const BoundBinaryExpr&>(expr);
      auto l_res = EvalConstantLimitExpr(*b.left);
      if (!l_res.ok()) return l_res.status();
      auto r_res = EvalConstantLimitExpr(*b.right);
      if (!r_res.ok()) return r_res.status();
      if (!l_res.value().has_value() || !r_res.value().has_value()) {
        return std::optional<Value>{std::nullopt};
      }
      const Value& lv = *l_res.value();
      const Value& rv = *r_res.value();
      if (lv.IsNull() || rv.IsNull()) {
        return Value::Null(b.return_type);
      }
      if (b.return_type.id != TypeId::INT4 &&
          b.return_type.id != TypeId::INT8) {
        return std::optional<Value>{std::nullopt};
      }
      const int64_t l = (lv.Type().id == TypeId::INT4) ? lv.GetInt4()
                                                       : lv.GetInt8();
      const int64_t r = (rv.Type().id == TypeId::INT4) ? rv.GetInt4()
                                                       : rv.GetInt8();
      int64_t res = 0;
      switch (b.op) {
        case BinaryOp::ADD:
          if (__builtin_add_overflow(l, r, &res)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          break;
        case BinaryOp::SUB:
          if (__builtin_sub_overflow(l, r, &res)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          break;
        case BinaryOp::MUL:
          if (__builtin_mul_overflow(l, r, &res)) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          break;
        case BinaryOp::DIV:
          if (r == 0) {
            return Status::Error(SqlState::DIVISION_BY_ZERO,
                                 "division by zero");
          }
          if (l == std::numeric_limits<int64_t>::min() && r == -1) {
            return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                                 "bigint out of range");
          }
          res = l / r;
          break;
        case BinaryOp::MOD:
          if (r == 0) {
            return Status::Error(SqlState::DIVISION_BY_ZERO,
                                 "division by zero");
          }
          res = (l == std::numeric_limits<int64_t>::min() && r == -1) ? 0
                                                                       : (l % r);
          break;
        default:
          return std::optional<Value>{std::nullopt};
      }
      if (b.return_type.id == TypeId::INT4) {
        if (res < std::numeric_limits<int32_t>::min() ||
            res > std::numeric_limits<int32_t>::max()) {
          return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                               "integer out of range");
        }
        return Value::MakeInt4(static_cast<int32_t>(res));
      }
      return Value::MakeInt8(res);
    }

    case BoundExprKind::CAST: {
      const auto& c = static_cast<const BoundCastExpr&>(expr);
      auto v_res = EvalConstantLimitExpr(*c.arg);
      if (!v_res.ok()) return v_res.status();
      if (!v_res.value().has_value()) return std::optional<Value>{std::nullopt};
      auto cast_res = v_res.value()->CastTo(c.return_type);
      if (!cast_res.ok()) return cast_res.status();
      return cast_res.value();
    }

    default:
      return std::optional<Value>{std::nullopt};
  }
}

Result<std::optional<int64_t>> BindLimitOrOffset(const ast::Expr* expr,
                                                 const BindContext& base_ctx,
                                                 std::string_view clause_name) {
  if (expr == nullptr) {
    return std::optional<int64_t>{std::nullopt};
  }

  BindContext lim_ctx = base_ctx;
  lim_ctx.allow_aggregates = false;
  lim_ctx.inside_aggregate = false;
  lim_ctx.collected_aggs = nullptr;

  auto bound_res = BindExpr(*expr, lim_ctx);
  if (!bound_res.ok()) {
    return bound_res.status();
  }
  const BoundExpr& b = *bound_res.value();

  if (ContainsColumnRef(&b) || ContainsParam(&b)) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "feature not supported: non-constant " + std::string(clause_name));
  }

  const TypeId tid = b.return_type.id;
  if (tid != TypeId::INT4 && tid != TypeId::INT8 && tid != TypeId::SQL_NULL) {
    return Status::Error(
        SqlState::UNDEFINED_FUNCTION,
        "argument of " + std::string(clause_name) +
            " must be type bigint, not type " + b.return_type.Name());
  }

  auto val_res = EvalConstantLimitExpr(b);
  if (!val_res.ok()) {
    return val_res.status();
  }
  if (!val_res.value().has_value()) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "feature not supported: non-constant " + std::string(clause_name));
  }

  const Value& v = *val_res.value();
  if (v.IsNull()) {
    return std::optional<int64_t>{std::nullopt};
  }

  const int64_t n =
      (v.Type().id == TypeId::INT4) ? static_cast<int64_t>(v.GetInt4())
                                    : v.GetInt8();
  if (n < 0) {
    return Status::Error(SqlState::NUMERIC_OUT_OF_RANGE,
                         std::string(clause_name) + " must not be negative");
  }
  return std::optional<int64_t>{n};
}

// Looks up a unique `select_list` expression matching `alias_name` (excluding
// synthetic `"?column?"` names). Returns `nullptr` if absent, or `42702`
// (`AMBIGUOUS_COLUMN`) if multiple distinct expressions share the same name.
Result<const BoundExpr*> FindUniqueSelectAliasExpr(
    const std::vector<BoundSelectItem>& select_list,
    std::string_view alias_name, std::string_view clause_name) {
  std::optional<size_t> alias_match;
  for (size_t i = 0; i < select_list.size(); ++i) {
    if (select_list[i].name != "?column?" &&
        select_list[i].name == alias_name) {
      if (alias_match.has_value() &&
          !BoundExprEquals(*select_list[*alias_match].expr,
                           *select_list[i].expr)) {
        return Status::Error(
            SqlState::AMBIGUOUS_COLUMN,
            std::string(clause_name) + " \"" + std::string(alias_name) +
                "\" is ambiguous");
      }
      alias_match = i;
    }
  }
  return alias_match.has_value() ? select_list[*alias_match].expr.get()
                                 : nullptr;
}

Result<std::unique_ptr<BoundSelect>> BindSelectNode(
    const ast::SelectStmt& stmt, const Catalog& catalog,
    ParamBindState* params, const CteScope* outer_cte_scope,
    const BindContext* parent_ctx) {
  // Build lexical CTE scope in definition order:
  //   - Duplicate CTE names in the same `WITH` fail with `42712`.
  //   - Each CTE body is validated immediately against `cte_visible_scope`
  //     (outer CTEs + strictly earlier CTEs in this `WITH`, never itself or
  //     later CTEs) so unreferenced invalid CTEs and forward refs fail cleanly.
  CteScope local_cte_scope;
  if (outer_cte_scope != nullptr) {
    local_cte_scope = *outer_cte_scope;
  }

  if (!stmt.ctes.empty()) {
    std::unordered_set<std::string_view> seen_in_with;
    seen_in_with.reserve(stmt.ctes.size());

    for (const ast::CteDef& cte : stmt.ctes) {
      if (!seen_in_with.insert(cte.name).second) {
        return Status::Error(
            SqlState::DUPLICATE_ALIAS,
            "WITH query name \"" + cte.name + "\" specified more than once");
      }
      if (cte.query == nullptr) {
        return Status::Error(SqlState::INTERNAL_ERROR,
                             "Binder: CteDef missing query");
      }

      auto cte_visible_scope = std::make_shared<CteScope>(local_cte_scope);
      auto cte_bound_res = BindSelectNode(*cte.query, catalog, params,
                                          cte_visible_scope.get(), parent_ctx);
      if (!cte_bound_res.ok()) {
        return cte_bound_res.status();
      }

      if (cte.col_aliases.size() > cte_bound_res.value()->select_list.size()) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "WITH query \"" + cte.name + "\" has " +
                std::to_string(cte_bound_res.value()->select_list.size()) +
                " columns available but " +
                std::to_string(cte.col_aliases.size()) + " columns specified");
      }

      local_cte_scope.entries[cte.name] =
          CteBindingEntry{&cte, std::move(cte_visible_scope)};
    }
  }

  auto bound = std::make_unique<BoundSelect>();
  bound->is_distinct = stmt.distinct;

  BindContext ctx;
  ctx.params = params;
  ctx.parent = parent_ctx;
  ctx.cte_scope = &local_cte_scope;
  ctx.catalog = &catalog;

  auto bind_set_order_and_limit = [&]() -> Status {
    bound->order_by.reserve(stmt.order_by.size());
    for (const ast::OrderByItem& ob : stmt.order_by) {
      const bool nulls_first =
          ob.nulls_first.has_value() ? *ob.nulls_first : ob.is_desc;

      if (ob.expr->kind == ast::ExprKind::LITERAL) {
        const Value& lit_val =
            static_cast<const ast::LiteralExpr&>(*ob.expr).value;
        if (!lit_val.IsNull() && (lit_val.Type().id == TypeId::INT4 ||
                                  lit_val.Type().id == TypeId::INT8)) {
          const int64_t pos = (lit_val.Type().id == TypeId::INT4)
                                  ? static_cast<int64_t>(lit_val.GetInt4())
                                  : lit_val.GetInt8();
          if (pos < 1 || static_cast<size_t>(pos) > bound->select_list.size()) {
            return Status::Error(
                SqlState::SYNTAX_ERROR,
                "ORDER BY position " + std::to_string(pos) +
                    " is not in select list");
          }
          const auto& col = bound->select_list[static_cast<size_t>(pos - 1)];
          bound->order_by.push_back(BoundOrderByItem{
              std::make_unique<BoundColumnRefExpr>(
                  static_cast<uint32_t>(pos - 1), col.expr->return_type,
                  col.name),
              ob.is_desc,
              nulls_first,
          });
          continue;
        }
      }

      if (ob.expr->kind == ast::ExprKind::COLUMN_REF) {
        const auto& cr = static_cast<const ast::ColumnRefExpr&>(*ob.expr);
        if (cr.schema_name.empty() && cr.table_name.empty()) {
          std::optional<uint32_t> matched;
          for (uint32_t i = 0; i < bound->select_list.size(); ++i) {
            if (bound->select_list[i].name == cr.column_name) {
              if (matched.has_value()) {
                return Status::Error(
                    SqlState::AMBIGUOUS_COLUMN,
                    "ORDER BY \"" + cr.column_name + "\" is ambiguous");
              }
              matched = i;
            }
          }
          if (!matched.has_value()) {
            return Status::Error(
                SqlState::UNDEFINED_COLUMN,
                "column \"" + cr.column_name + "\" does not exist");
          }
          const auto& col = bound->select_list[*matched];
          bound->order_by.push_back(BoundOrderByItem{
              std::make_unique<BoundColumnRefExpr>(*matched,
                                                   col.expr->return_type,
                                                   col.name),
              ob.is_desc,
              nulls_first,
          });
          continue;
        }
      }

      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "ORDER BY in UNION / VALUES must reference output columns");
    }

    auto lim_res = BindLimitOrOffset(stmt.limit.get(), ctx, "LIMIT");
    if (!lim_res.ok()) return lim_res.status();
    bound->limit = lim_res.value();

    auto off_res = BindLimitOrOffset(stmt.offset.get(), ctx, "OFFSET");
    if (!off_res.ok()) return off_res.status();
    bound->offset = off_res.value();
    return Status::Ok();
  };

  if (stmt.set_op != ast::SetOpKind::NONE) {
    if (stmt.set_left == nullptr || stmt.set_right == nullptr) {
      return Status::Error(SqlState::INTERNAL_ERROR,
                           "Binder: UNION SelectStmt missing left or right");
    }
    auto left_res = BindSelectNode(*stmt.set_left, catalog, params,
                                   &local_cte_scope, parent_ctx);
    if (!left_res.ok()) return left_res.status();
    auto right_res = BindSelectNode(*stmt.set_right, catalog, params,
                                    &local_cte_scope, parent_ctx);
    if (!right_res.ok()) return right_res.status();

    bound->set_op = stmt.set_op;
    bound->set_left = std::move(left_res.value());
    bound->set_right = std::move(right_res.value());

    const size_t ncols = bound->set_left->select_list.size();
    if (bound->set_right->select_list.size() != ncols) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "each UNION query must have the same number of columns");
    }

    bound->select_list.reserve(ncols);
    for (size_t i = 0; i < ncols; ++i) {
      const LogicalType lt = bound->set_left->select_list[i].expr->return_type;
      const LogicalType rt =
          bound->set_right->select_list[i].expr->return_type;
      LogicalType common{TypeId::SQL_NULL};
      if (lt.id == TypeId::SQL_NULL && rt.id == TypeId::SQL_NULL) {
        common = LogicalType{TypeId::TEXT};
      } else if (lt.id == TypeId::SQL_NULL) {
        common = rt;
      } else if (rt.id == TypeId::SQL_NULL) {
        common = lt;
      } else if (lt == rt) {
        common = lt;
      } else {
        common = CommonSuperType(lt, rt);
        if (common.id == TypeId::INVALID) {
          return Status::Error(
              SqlState::UNDEFINED_FUNCTION,
              "UNION types " + lt.Name() + " and " + rt.Name() +
                  " cannot be matched");
        }
      }

      // Propagate the resolved UNION column type down into uncast/unhinted
      // `$1..$n` parameter expressions on either side so fixed-point binding
      // converges without leaving `SQL_NULL` parameters (`42P18`).
      if (common.id != TypeId::SQL_NULL) {
        PropagateParamType(bound->set_left->select_list[i].expr.get(), common,
                           params, /*allow_widen=*/true);
        PropagateParamType(bound->set_right->select_list[i].expr.get(), common,
                           params, /*allow_widen=*/true);
      }

      const std::string& col_name = bound->set_left->select_list[i].name;
      bound->select_list.push_back(BoundSelectItem{
          col_name,
          std::make_unique<BoundColumnRefExpr>(static_cast<uint32_t>(i),
                                               common, col_name),
      });
    }

    if (Status st = bind_set_order_and_limit(); !st.ok()) {
      return st;
    }
    return bound;
  }

  if (!stmt.values_rows.empty()) {
    const size_t ncols = stmt.values_rows[0].size();
    std::vector<std::vector<std::unique_ptr<BoundExpr>>> bound_rows;
    std::vector<std::vector<const ast::Expr*>> ast_cols(ncols);
    std::vector<std::vector<std::unique_ptr<BoundExpr>>> col_exprs(ncols);

    for (const auto& row : stmt.values_rows) {
      if (row.size() != ncols) {
        return Status::Error(SqlState::SYNTAX_ERROR,
                             "VALUES lists must all be the same length");
      }
      for (size_t c = 0; c < ncols; ++c) {
        auto cell_res = BindExpr(*row[c], ctx);
        if (!cell_res.ok()) return cell_res.status();
        col_exprs[c].push_back(std::move(cell_res.value()));
        ast_cols[c].push_back(row[c].get());
      }
    }

    std::vector<LogicalType> col_types(ncols, LogicalType{TypeId::TEXT});
    for (size_t c = 0; c < ncols; ++c) {
      auto common_res = ResolveCommonBranchType(
          &col_exprs[c], ast_cols[c], "VALUES", params,
          LogicalType{TypeId::SQL_NULL});
      if (!common_res.ok()) return common_res.status();
      col_types[c] = (common_res.value().id == TypeId::SQL_NULL)
                         ? LogicalType{TypeId::TEXT}
                         : common_res.value();
      for (auto& ce : col_exprs[c]) {
        ce = EnsureCast(std::move(ce), col_types[c]);
      }
    }

    bound_rows.resize(stmt.values_rows.size());
    for (size_t r = 0; r < stmt.values_rows.size(); ++r) {
      bound_rows[r].reserve(ncols);
      for (size_t c = 0; c < ncols; ++c) {
        bound_rows[r].push_back(std::move(col_exprs[c][r]));
      }
    }
    bound->values_rows = std::move(bound_rows);

    bound->select_list.reserve(ncols);
    for (size_t c = 0; c < ncols; ++c) {
      const std::string col_name = "column" + std::to_string(c + 1);
      bound->select_list.push_back(BoundSelectItem{
          col_name,
          std::make_unique<BoundColumnRefExpr>(static_cast<uint32_t>(c),
                                               col_types[c], col_name),
      });
    }

    if (Status st = bind_set_order_and_limit(); !st.ok()) {
      return st;
    }
    return bound;
  }
  if (stmt.from_expr != nullptr) {
    auto from_res = BindTableExpr(*stmt.from_expr, catalog, params,
                                  &local_cte_scope, parent_ctx, &ctx);
    if (!from_res.ok()) {
      return from_res.status();
    }
    bound->from_ref = std::move(from_res.value());
    if (bound->from_ref->kind == BoundTableRefKind::BASE_TABLE) {
      bound->table =
          static_cast<const BoundBaseTableRef&>(*bound->from_ref).table;
    }
  } else if (stmt.from_table.has_value()) {
    // Fallback for any AST constructed programmatically with `from_table` only.
    if (stmt.from_table->schema_name.empty()) {
      const auto it = local_cte_scope.entries.find(stmt.from_table->table_name);
      if (it != local_cte_scope.entries.end()) {
        const CteBindingEntry& entry = it->second;
        std::string eff_alias = !stmt.from_table->alias.empty()
                                    ? stmt.from_table->alias
                                    : stmt.from_table->table_name;
        auto sub_res = BindSubqueryRelation(
            *entry.def->query, entry.def->col_aliases, std::move(eff_alias),
            entry.def->name, /*is_cte=*/true, catalog, params,
            entry.visible_scope.get(), parent_ctx, &ctx);
        if (!sub_res.ok()) {
          return sub_res.status();
        }
        bound->from_ref = std::move(sub_res.value());
      }
    }

    if (bound->from_ref == nullptr) {
      std::shared_ptr<const TableCatalogEntry> tbl;
      auto tbl_ref_res = BindCatalogOrVirtualTable(*stmt.from_table, catalog,
                                                   &ctx, &tbl);
      if (!tbl_ref_res.ok()) {
        return tbl_ref_res.status();
      }
      bound->table = std::move(tbl);
      bound->from_ref = std::move(tbl_ref_res.value());
    }
  }

  // 1. Bind `WHERE` before target expressions, disallowing aggregates (42803).
  ctx.allow_aggregates = false;
  ctx.collected_aggs = nullptr;
  auto where_res = BindBooleanPredicate(stmt.where_clause.get(), ctx, "WHERE");
  if (!where_res.ok()) {
    return where_res.status();
  }
  bound->where_expr = std::move(where_res.value());

  // 2. Bind `SELECT` target list and expand `*` / `t.*` / `s.t.*` in FROM
  //    order (excluding hidden `_rowid`, and coalescing `USING` columns in
  //    unqualified `*`), collecting aggregates.
  ctx.allow_aggregates = true;
  ctx.collected_aggs = &bound->aggregates;
  std::vector<bool> select_has_explicit_alias;

  for (const ast::TargetEntry& target : stmt.targets) {
    if (target.expr->kind == ast::ExprKind::STAR) {
      if (ctx.tables.empty()) {
        return Status::Error(
            SqlState::SYNTAX_ERROR,
            "SELECT * with no tables specified is not valid");
      }

      const auto& star = static_cast<const ast::StarExpr&>(*target.expr);
      if (!star.schema_name.empty() || !star.table_name.empty()) {
        auto b_res =
            ResolveTableBinding(star.schema_name, star.table_name, ctx);
        if (!b_res.ok()) {
          return b_res.status();
        }
        const TableBinding& b = *b_res.value();
        for (uint32_t i = 0; i < static_cast<uint32_t>(b.columns.size());
             ++i) {
          const BoundRelationColumn& col = b.columns[i];
          bound->select_list.push_back(BoundSelectItem{
              col.name,
              std::make_unique<BoundColumnRefExpr>(b.col_offset + i, col.type,
                                                   col.name),
          });
          select_has_explicit_alias.push_back(false);
        }
      } else {
        for (const OutputColumnBinding& col : ctx.columns) {
          bound->select_list.push_back(BoundSelectItem{
              col.name,
              col.expr->Clone(),
          });
          select_has_explicit_alias.push_back(false);
        }
      }
      continue;
    }

    auto bound_expr = BindExpr(*target.expr, ctx);
    if (!bound_expr.ok()) {
      return bound_expr.status();
    }

    bound->select_list.push_back(BoundSelectItem{
        InferOutputColumnName(target),
        std::move(bound_expr.value()),
    });
    select_has_explicit_alias.push_back(!target.alias.empty());
  }

  // 3. Bind `GROUP BY` (disallowing aggregates; resolving integer ordinals
  //    `1..select_list.size()` and fallback output aliases cleanly).
  ctx.allow_aggregates = false;
  ctx.collected_aggs = nullptr;
  bound->group_by.reserve(stmt.group_by.size());
  for (const auto& gb_ast : stmt.group_by) {
    if (gb_ast->kind == ast::ExprKind::LITERAL) {
      const Value& lit_val = static_cast<const ast::LiteralExpr&>(*gb_ast).value;
      if (!lit_val.IsNull() && (lit_val.Type().id == TypeId::INT4 ||
                                lit_val.Type().id == TypeId::INT8)) {
        const int64_t pos = (lit_val.Type().id == TypeId::INT4)
                                ? static_cast<int64_t>(lit_val.GetInt4())
                                : lit_val.GetInt8();
        if (pos < 1 || static_cast<size_t>(pos) > bound->select_list.size()) {
          return Status::Error(
              SqlState::SYNTAX_ERROR,
              "GROUP BY position " + std::to_string(pos) +
                  " is not in select list");
        }
        const BoundExpr* target_expr =
            bound->select_list[static_cast<size_t>(pos - 1)].expr.get();
        if (ContainsAggregate(target_expr)) {
          return Status::Error(
              SqlState::GROUPING_ERROR,
              "aggregate functions are not allowed in GROUP BY");
        }
        bound->group_by.push_back(target_expr->Clone());
        continue;
      }
    }

    auto gb_res = BindExpr(*gb_ast, ctx);
    if (!gb_res.ok() &&
        gb_res.status().sql_state() == SqlState::UNDEFINED_COLUMN &&
        gb_ast->kind == ast::ExprKind::COLUMN_REF) {
      const auto& cr = static_cast<const ast::ColumnRefExpr&>(*gb_ast);
      if (cr.schema_name.empty() && cr.table_name.empty()) {
        auto alias_res = FindUniqueSelectAliasExpr(
            bound->select_list, cr.column_name, "GROUP BY");
        if (!alias_res.ok()) {
          return alias_res.status();
        }
        if (alias_res.value() != nullptr) {
          if (ContainsAggregate(alias_res.value())) {
            return Status::Error(
                SqlState::GROUPING_ERROR,
                "aggregate functions are not allowed in GROUP BY");
          }
          bound->group_by.push_back(alias_res.value()->Clone());
          continue;
        }
      }
    }
    if (!gb_res.ok()) {
      return gb_res.status();
    }
    bound->group_by.push_back(std::move(gb_res.value()));
  }

  // 4. Bind `HAVING` (aggregates allowed and collected).
  ctx.allow_aggregates = true;
  ctx.collected_aggs = &bound->aggregates;
  auto having_res = BindBooleanPredicate(stmt.having.get(), ctx, "HAVING");
  if (!having_res.ok()) {
    return having_res.status();
  }
  bound->having_expr = std::move(having_res.value());

  // 5. Bind `ORDER BY`:
  //    - Integer constant literal `1..select_list.size()` -> ordinal clone.
  //    - Bare unqualified identifier matching `select_list` output name ->
  //      alias clone (`42702` if multiple distinct expressions share the alias).
  //    - Otherwise bind in `FROM` scope (allowing aggregates).
  //    - Resolve PostgreSQL default `nulls_first`: `is_desc ? true : false`.
  bound->order_by.reserve(stmt.order_by.size());
  for (const ast::OrderByItem& ob : stmt.order_by) {
    const bool nulls_first =
        ob.nulls_first.has_value() ? *ob.nulls_first : ob.is_desc;

    if (ob.expr->kind == ast::ExprKind::LITERAL) {
      const Value& lit_val =
          static_cast<const ast::LiteralExpr&>(*ob.expr).value;
      if (!lit_val.IsNull() && (lit_val.Type().id == TypeId::INT4 ||
                                lit_val.Type().id == TypeId::INT8)) {
        const int64_t pos = (lit_val.Type().id == TypeId::INT4)
                                ? static_cast<int64_t>(lit_val.GetInt4())
                                : lit_val.GetInt8();
        if (pos < 1 || static_cast<size_t>(pos) > bound->select_list.size()) {
          return Status::Error(
              SqlState::SYNTAX_ERROR,
              "ORDER BY position " + std::to_string(pos) +
                  " is not in select list");
        }
        bound->order_by.push_back(BoundOrderByItem{
            bound->select_list[static_cast<size_t>(pos - 1)].expr->Clone(),
            ob.is_desc,
            nulls_first,
        });
        continue;
      }
    }

    if (ob.expr->kind == ast::ExprKind::COLUMN_REF) {
      const auto& cr = static_cast<const ast::ColumnRefExpr&>(*ob.expr);
      if (cr.schema_name.empty() && cr.table_name.empty()) {
        auto alias_res = FindUniqueSelectAliasExpr(
            bound->select_list, cr.column_name, "ORDER BY");
        if (alias_res.ok()) {
          if (alias_res.value() != nullptr) {
            bound->order_by.push_back(BoundOrderByItem{
                alias_res.value()->Clone(),
                ob.is_desc,
                nulls_first,
            });
            continue;
          }
        } else {
          // If inferred target names collide without explicit `AS` aliases
          // (e.g. `SELECT id, a.id, b.id FROM a FULL JOIN b USING (id) ORDER BY id`),
          // allow unambiguous `FROM`-scope column resolution to disambiguate.
          bool any_explicit_alias = false;
          for (size_t i = 0; i < bound->select_list.size(); ++i) {
            if (bound->select_list[i].name == cr.column_name &&
                select_has_explicit_alias[i]) {
              any_explicit_alias = true;
              break;
            }
          }
          if (any_explicit_alias) {
            return alias_res.status();
          }
          auto from_col = BindExpr(*ob.expr, ctx);
          if (!from_col.ok()) {
            return alias_res.status();
          }
          bound->order_by.push_back(BoundOrderByItem{
              std::move(from_col.value()),
              ob.is_desc,
              nulls_first,
          });
          continue;
        }
      }
    }

    auto ob_res = BindExpr(*ob.expr, ctx);
    if (!ob_res.ok()) {
      return ob_res.status();
    }
    bound->order_by.push_back(BoundOrderByItem{
        std::move(ob_res.value()),
        ob.is_desc,
        nulls_first,
    });
  }

  // 6. Validate grouping completeness whenever the query uses `GROUP BY`,
  //    aggregates, or `HAVING`.
  const bool is_agg_query = !bound->group_by.empty() ||
                            !bound->aggregates.empty() ||
                            bound->having_expr != nullptr;
  if (is_agg_query) {
    for (const BoundSelectItem& item : bound->select_list) {
      Status st = ValidateGroupedExpr(item.expr.get(), bound->group_by);
      if (!st.ok()) return st;
    }
    Status hst =
        ValidateGroupedExpr(bound->having_expr.get(), bound->group_by);
    if (!hst.ok()) return hst;
    for (const BoundOrderByItem& ob : bound->order_by) {
      Status ost = ValidateGroupedExpr(ob.expr.get(), bound->group_by);
      if (!ost.ok()) return ost;
    }
  }

  // 7. Bind & validate `LIMIT` and `OFFSET` as non-negative constant integers.
  auto lim_res = BindLimitOrOffset(stmt.limit.get(), ctx, "LIMIT");
  if (!lim_res.ok()) return lim_res.status();
  bound->limit = lim_res.value();

  auto off_res = BindLimitOrOffset(stmt.offset.get(), ctx, "OFFSET");
  if (!off_res.ok()) return off_res.status();
  bound->offset = off_res.value();

  return bound;
}

Result<std::unique_ptr<BoundStatement>> BindSelect(
    const ast::SelectStmt& stmt, const Catalog& catalog,
    ParamBindState* params) {
  auto res = BindSelectNode(stmt, catalog, params, /*outer_cte_scope=*/nullptr,
                            /*parent_ctx=*/nullptr);
  if (!res.ok()) return res.status();
  return std::move(res.value());
}

// Binds `CREATE [UNIQUE] INDEX` against `catalog`:
//   - Resolves target table (`42P01` if absent).
//   - Resolves every index column name to a 0-based user column index,
//     rejecting unknown columns and hidden `_rowid` (`42703`).
//   - Rejects duplicate column names within a single index definition (`42601`).
Result<std::unique_ptr<BoundStatement>> BindCreateIndex(
    const ast::CreateIndexStmt& stmt, const Catalog& catalog) {
  if (stmt.index_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "index name cannot be empty");
  }
  if (stmt.table_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "table name cannot be empty");
  }
  if (stmt.columns.empty()) {
    return Status::Error(
        SqlState::SYNTAX_ERROR,
        "index \"" + stmt.index_name + "\" must specify at least one column");
  }

  if (Status st = RejectVirtualCatalogWrite(catalog, stmt.schema_name,
                                            stmt.table_name, "create index on");
      !st.ok()) {
    return st;
  }

  auto table_res = catalog.GetTable(stmt.schema_name, stmt.table_name);
  if (!table_res.ok()) {
    return table_res.status();
  }
  const std::shared_ptr<const TableCatalogEntry>& table = table_res.value();
  const uint32_t user_col_count = UserColumnCount(*table);

  CreateIndexRequest req;
  req.schema_name = table->schema_name;
  req.index_name = stmt.index_name;
  req.table_name = table->table_name;
  req.is_unique = stmt.is_unique;
  req.if_not_exists = stmt.if_not_exists;
  req.key_columns.reserve(stmt.columns.size());

  std::unordered_set<uint32_t> seen_cols;
  seen_cols.reserve(stmt.columns.size());

  for (const ast::IndexColumnSpec& col : stmt.columns) {
    const std::optional<uint32_t> col_idx = table->FindColumnIndex(col.col_name);
    if (!col_idx.has_value() || *col_idx >= user_col_count) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "column \"" + col.col_name + "\" does not exist");
    }
    if (!seen_cols.insert(*col_idx).second) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "index \"" + stmt.index_name + "\" contains duplicate column \"" +
              col.col_name + "\"");
    }
    req.key_columns.push_back(IndexColumnDef{*col_idx, col.is_desc});
  }

  return std::make_unique<BoundCreateIndex>(std::move(req));
}

Result<std::unique_ptr<BoundStatement>> BindDropIndex(
    const ast::DropIndexStmt& stmt) {
  if (stmt.index_name.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR, "index name cannot be empty");
  }
  std::string schema = NormalizeSchemaName(stmt.schema_name);
  if (schema == "pg_catalog") {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "cannot drop system catalog index \"pg_catalog." + stmt.index_name +
            "\"");
  }
  return std::make_unique<BoundDropIndex>(
      std::move(schema), stmt.index_name, stmt.if_exists);
}

// Binds `UPDATE [schema.]table [AS alias] SET ... [WHERE ...]`:
//   - Resolves target table (`42P01`) and establishes `BindContext` with alias
//     so both `SET` RHS expressions and `WHERE` follow PostgreSQL scoping.
//   - Rejects unknown target columns and hidden `_rowid` (`42703`).
//   - Rejects duplicate assignments to the same column (`42601`).
//   - Coerces each RHS expression to the target column's `LogicalType` using
//     `CoerceForAssignment` (numeric widening/narrowing, `unknown` string
//     literal coercion, `NULL` adaptation).
Result<std::unique_ptr<BoundStatement>> BindUpdate(
    const ast::UpdateStmt& stmt, const Catalog& catalog,
    ParamBindState* params) {
  if (stmt.assignments.empty()) {
    return Status::Error(SqlState::SYNTAX_ERROR,
                         "UPDATE must specify at least one assignment");
  }
  if (Status st = RejectVirtualCatalogWrite(catalog, stmt.target.schema_name,
                                            stmt.target.table_name, "update");
      !st.ok()) {
    return st;
  }

  auto table_res =
      catalog.GetTable(stmt.target.schema_name, stmt.target.table_name);
  if (!table_res.ok()) {
    return table_res.status();
  }
  std::shared_ptr<const TableCatalogEntry> table = std::move(table_res.value());
  const uint32_t user_col_count = UserColumnCount(*table);

  BindContext ctx;
  ctx.params = params;
  ctx.catalog = &catalog;
  Status ctx_st = AddRelationBinding(
      &ctx, TableBinding{table->schema_name, table->table_name,
                         stmt.target.alias, 0, MakeBaseTableColumns(*table)});
  if (!ctx_st.ok()) {
    return ctx_st;
  }

  auto bound = std::make_unique<BoundUpdate>();
  bound->table = table;
  bound->assignments.reserve(stmt.assignments.size());

  std::unordered_set<uint32_t> seen_cols;
  seen_cols.reserve(stmt.assignments.size());

  for (const ast::UpdateAssignment& assign : stmt.assignments) {
    const std::optional<uint32_t> col_idx =
        table->FindColumnIndex(assign.col_name);
    if (!col_idx.has_value() || *col_idx >= user_col_count) {
      return Status::Error(
          SqlState::UNDEFINED_COLUMN,
          "column \"" + assign.col_name + "\" of relation \"" +
              table->table_name + "\" does not exist");
    }
    if (!seen_cols.insert(*col_idx).second) {
      return Status::Error(
          SqlState::SYNTAX_ERROR,
          "multiple assignments to same column \"" + assign.col_name + "\"");
    }

    auto rhs_res =
        BindExpr(*assign.value, ctx, table->columns[*col_idx].type);
    if (!rhs_res.ok()) {
      return rhs_res.status();
    }

    auto coerced_res = CoerceForAssignment(std::move(rhs_res.value()),
                                           *assign.value,
                                           table->columns[*col_idx].type);
    if (!coerced_res.ok()) {
      return coerced_res.status();
    }

    bound->assignments.push_back(
        BoundUpdateAssignment{*col_idx, std::move(coerced_res.value())});
  }

  auto where_res = BindBooleanPredicate(stmt.where_clause.get(), ctx, "WHERE");
  if (!where_res.ok()) {
    return where_res.status();
  }
  bound->where_expr = std::move(where_res.value());

  return bound;
}

// Binds `DELETE FROM [schema.]table [AS alias] [WHERE ...]`.
Result<std::unique_ptr<BoundStatement>> BindDelete(
    const ast::DeleteStmt& stmt, const Catalog& catalog,
    ParamBindState* params) {
  if (Status st = RejectVirtualCatalogWrite(catalog, stmt.target.schema_name,
                                            stmt.target.table_name,
                                            "delete from");
      !st.ok()) {
    return st;
  }
  auto table_res =
      catalog.GetTable(stmt.target.schema_name, stmt.target.table_name);
  if (!table_res.ok()) {
    return table_res.status();
  }
  std::shared_ptr<const TableCatalogEntry> table = std::move(table_res.value());

  BindContext ctx;
  ctx.params = params;
  ctx.catalog = &catalog;
  Status ctx_st = AddRelationBinding(
      &ctx, TableBinding{table->schema_name, table->table_name,
                         stmt.target.alias, 0, MakeBaseTableColumns(*table)});
  if (!ctx_st.ok()) {
    return ctx_st;
  }

  auto bound = std::make_unique<BoundDelete>();
  bound->table = table;

  auto where_res = BindBooleanPredicate(stmt.where_clause.get(), ctx, "WHERE");
  if (!where_res.ok()) {
    return where_res.status();
  }
  bound->where_expr = std::move(where_res.value());

  return bound;
}

// Binds `ANALYZE [table]`, validating the target table if specified (`42P01`).
Result<std::unique_ptr<BoundStatement>> BindAnalyze(
    const ast::AnalyzeStmt& stmt, const Catalog& catalog) {
  if (!stmt.table.has_value()) {
    return std::make_unique<BoundAnalyze>();
  }
  if (Status st = RejectVirtualCatalogWrite(catalog, stmt.table->schema_name,
                                            stmt.table->table_name, "analyze");
      !st.ok()) {
    return st;
  }
  auto table_res =
      catalog.GetTable(stmt.table->schema_name, stmt.table->table_name);
  if (!table_res.ok()) {
    return table_res.status();
  }
  return std::make_unique<BoundAnalyze>(std::move(table_res.value()));
}

Result<std::unique_ptr<BoundStatement>> BindStatement(
    const ast::Statement& stmt, const Catalog& catalog, ParamBindState* params);

// Binds `EXPLAIN [ANALYZE] <inner>` and verifies `inner` is one of `SELECT`,
// `INSERT`, `UPDATE`, or `DELETE`.
Result<std::unique_ptr<BoundStatement>> BindExplain(
    const ast::ExplainStmt& stmt, const Catalog& catalog,
    ParamBindState* params) {
  if (stmt.inner == nullptr) {
    return Status::Error(SqlState::INTERNAL_ERROR,
                         "Binder: ExplainStmt missing inner statement");
  }

  auto inner_res = BindStatement(*stmt.inner, catalog, params);
  if (!inner_res.ok()) {
    return inner_res.status();
  }

  const BoundStmtKind k = inner_res.value()->kind;
  if (k != BoundStmtKind::SELECT && k != BoundStmtKind::INSERT &&
      k != BoundStmtKind::UPDATE && k != BoundStmtKind::DELETE) {
    return Status::Error(
        SqlState::FEATURE_NOT_SUPPORTED,
        "feature not supported: EXPLAIN for non-query/non-DML statement");
  }

  return std::make_unique<BoundExplain>(std::move(inner_res.value()),
                                        stmt.analyze);
}

Result<std::unique_ptr<BoundStatement>> BindStatement(
    const ast::Statement& stmt, const Catalog& catalog,
    ParamBindState* params) {
  switch (stmt.kind) {
    case ast::StmtKind::CREATE_TABLE:
      return BindCreateTable(static_cast<const ast::CreateTableStmt&>(stmt));

    case ast::StmtKind::DROP_TABLE:
      return BindDropTable(static_cast<const ast::DropTableStmt&>(stmt));

    case ast::StmtKind::INSERT:
      return BindInsert(static_cast<const ast::InsertStmt&>(stmt), catalog,
                        params);

    case ast::StmtKind::SELECT:
      return BindSelect(static_cast<const ast::SelectStmt&>(stmt), catalog,
                        params);

    case ast::StmtKind::BEGIN:
      return std::make_unique<BoundBegin>(
          static_cast<const ast::BeginStmt&>(stmt).isolation_level);

    case ast::StmtKind::COMMIT:
      return std::make_unique<BoundCommit>();

    case ast::StmtKind::ROLLBACK:
      return std::make_unique<BoundRollback>();

    case ast::StmtKind::CREATE_INDEX:
      return BindCreateIndex(
          static_cast<const ast::CreateIndexStmt&>(stmt), catalog);

    case ast::StmtKind::DROP_INDEX:
      return BindDropIndex(static_cast<const ast::DropIndexStmt&>(stmt));

    case ast::StmtKind::UPDATE:
      return BindUpdate(static_cast<const ast::UpdateStmt&>(stmt), catalog,
                        params);

    case ast::StmtKind::DELETE:
      return BindDelete(static_cast<const ast::DeleteStmt&>(stmt), catalog,
                        params);

    case ast::StmtKind::EXPLAIN:
      return BindExplain(static_cast<const ast::ExplainStmt&>(stmt), catalog,
                         params);

    case ast::StmtKind::VACUUM:
      return std::make_unique<BoundVacuum>();

    case ast::StmtKind::ANALYZE:
      return BindAnalyze(static_cast<const ast::AnalyzeStmt&>(stmt), catalog);
  }

  return Status::Error(SqlState::INTERNAL_ERROR,
                       "Binder: unknown ast::StmtKind");
}

}  // namespace

BoundSubqueryExpr::BoundSubqueryExpr(SubqueryKind kind_in, LogicalType ret_type,
                                     std::unique_ptr<BoundExpr> test,
                                     std::unique_ptr<BoundSelect> sub,
                                     std::vector<uint32_t> outer_cols,
                                     bool correlated, uint64_t id)
    : BoundExpr(BoundExprKind::SUBQUERY, ret_type),
      sub_kind(kind_in),
      test_expr(std::move(test)),
      subquery(std::move(sub)),
      outer_col_indices(std::move(outer_cols)),
      is_correlated(correlated),
      subquery_id(id != 0 ? id : NextBoundSubqueryId()) {}

BoundSubqueryExpr::~BoundSubqueryExpr() = default;

void BoundSubqueryExpr::ReassignSubqueryId() noexcept {
  subquery_id = NextBoundSubqueryId();
}

std::unique_ptr<BoundExpr> BoundSubqueryExpr::Clone() const {
  return std::make_unique<BoundSubqueryExpr>(
      sub_kind, return_type, test_expr ? test_expr->Clone() : nullptr,
      subquery ? CloneBoundSelect(*subquery) : nullptr, outer_col_indices,
      is_correlated, subquery_id);
}

Result<std::unique_ptr<BoundStatement>> Binder::Bind(const ast::Statement& stmt,
                                                     const Catalog& catalog) {
  std::vector<LogicalType> inferred_params;
  auto res = BindWithParams(stmt, catalog, {}, &inferred_params);
  if (!res.ok()) {
    return res.status();
  }
  if (!inferred_params.empty()) {
    return Status::Error(SqlState::INDETERMINATE_DATATYPE,
                         "there is no parameter $1");
  }
  return res;
}

Result<std::unique_ptr<BoundStatement>> Binder::BindWithParams(
    const ast::Statement& stmt, const Catalog& catalog,
    const std::vector<LogicalType>& param_type_hints,
    std::vector<LogicalType>* out_param_types) {
  ParamBindState state;
  state.param_types.reserve(param_type_hints.size());
  state.hinted.reserve(param_type_hints.size());

  for (size_t i = 0; i < param_type_hints.size(); ++i) {
    const LogicalType hint = param_type_hints[i];
    if (hint.id == TypeId::INVALID) {
      return Status::Error(
          SqlState::FEATURE_NOT_SUPPORTED,
          "unsupported parameter data type for parameter $" +
              std::to_string(i + 1));
    }
    state.param_types.push_back(hint);
    state.hinted.push_back(hint.id != TypeId::SQL_NULL);
  }

  // Fixed-point binding loop: whenever an unhinted parameter adopts a context
  // type or widens via CommonSuperType, re-bind so every site (and any parent
  // casts/schemas) reflects the converged final parameter types.
  constexpr int kMaxBindPasses = 8;
  std::unique_ptr<BoundStatement> bound;

  for (int pass = 0; pass < kMaxBindPasses; ++pass) {
    state.needs_rebind = false;
    state.referenced.assign(state.param_types.size(), false);

    auto bound_res = BindStatement(stmt, catalog, &state);
    if (!bound_res.ok()) {
      return bound_res.status();
    }
    bound = std::move(bound_res).value();

    if (!state.needs_rebind) {
      break;
    }
  }

  if (state.needs_rebind) {
    return Status::Error(SqlState::INDETERMINATE_DATATYPE,
                         "could not resolve parameter data types");
  }

  const size_t total_params =
      std::max(param_type_hints.size(),
               static_cast<size_t>(state.max_referenced_idx));
  for (size_t i = 0; i < total_params; ++i) {
    const LogicalType t = (i < state.param_types.size())
                              ? state.param_types[i]
                              : LogicalType{TypeId::SQL_NULL};
    if (t.id == TypeId::SQL_NULL || t.id == TypeId::INVALID) {
      return Status::Error(
          SqlState::INDETERMINATE_DATATYPE,
          "could not determine data type of parameter $" +
              std::to_string(i + 1));
    }
  }

  if (out_param_types != nullptr) {
    out_param_types->assign(state.param_types.begin(),
                            state.param_types.begin() +
                                static_cast<ptrdiff_t>(total_params));
  }

  return bound;
}

}  // namespace rocksql
