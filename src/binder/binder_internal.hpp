#pragma once

// =============================================================================
// binder/binder_internal.hpp — Private Binder Types & Cross-Module Helpers
// =============================================================================
//
// Declares internal state structures and cross-translation-unit entry points
// shared strictly among the binder implementation files in `src/binder/`:
//   - `binder.cpp`         (utility statements, `BindContext` scope,
//                           `Binder::Bind` / `Binder::BindWithParams`)
//   - `bind_expr.cpp`      (expression dispatch, column refs, casts, `CASE`,
//                           `COALESCE`, subqueries, and coercion helpers)
//   - `bind_expr_ops.cpp`  (unary, binary, boolean & syntactic row operators)
//   - `bind_functions.cpp` (scalar, aggregate, window & table function binding)
//   - `bind_select.cpp`    (`SELECT` phases, projection/`*`, grouping, window,
//                           `ORDER BY`, `LIMIT`, and `UNION`/set-op binding)
//   - `bind_from_join.cpp` (`FROM` relations, views, table funcs & joins)
//   - `bind_cte.cpp`       (`WITH` / `WITH RECURSIVE` CTEs & `FOR UPDATE/SHARE`)
//   - `bind_dml.cpp`       (`INSERT`, `UPDATE`, `DELETE` & `RETURNING`)
//   - `bind_ddl.cpp`       (`CREATE/DROP TABLE/SEQUENCE/SCHEMA/VIEW/STATS/TYPE`,
//                           `TRUNCATE`)
//   - `bind_ddl_index.cpp` (`CREATE/DROP INDEX` across B-Tree/HNSW/BM25/Trigram)
//   - `bind_ddl_alter.cpp` (`ALTER SEQUENCE/SCHEMA/VIEW`, `ALTER TABLE` FK,
//                           default, CHECK, COPY WHERE, USING & storage options)
//
// Visibility Invariant:
//   This header MUST NEVER be included by `src/binder/binder.hpp` or any file
//   outside `src/binder/`. External consumers depend solely on `binder/binder.hpp`.
// =============================================================================

#include <cstdint>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "binder/binder.hpp"
#include "binder/bound_expr.hpp"
#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "parser/ast.hpp"

namespace rocksql::binder_detail {

// -----------------------------------------------------------------------------
// Positional Parameter Binding State ($1..$n)
// -----------------------------------------------------------------------------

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

  void InferOrWiden(uint32_t param_idx, const LogicalType& target,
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

// -----------------------------------------------------------------------------
// Relation Scope, CTE Lexical Scope & Clause Context
// -----------------------------------------------------------------------------

struct BoundRelationColumn {
  std::string name;
  LogicalType type;
};

// Single relation entry within a `FROM` / `UPDATE` / `DELETE` binding scope
// (either a catalog base table, virtual table, table function, or bound
// derived table / CTE).
// Each relation owns a globally unique `table_index` so every bound column
// carries a stable `ColumnBinding{table_index, i}` independent of join layout.
struct TableBinding {
  std::string schema_name;
  std::string table_name;
  std::string alias;
  std::vector<BoundRelationColumn> columns;
  uint64_t table_index = ColumnBinding::kInvalidTableIndex;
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

// Lexical CTE binding capturing the defining AST node, its pre-bound
// `BoundCteDef` producer (for shared DAG / recursive execution), and the
// snapshot of `CteScope` visible at definition time (for explicit `NOT
// MATERIALIZED` fresh inlining without leaking forward references).
//
// Invariants:
//   - `defined_subquery_depth` tracks the `parent_ctx` nesting depth at which
//     the CTE was defined; any reference at a strictly deeper depth marks
//     `bound_cte->referenced_in_subquery = true` so `LogicalPlanner` forces
//     materialization at the enclosing `CTE_ANCHOR`.
//   - While binding the recursive term of a `WITH RECURSIVE` CTE, the self
//     entry has `is_work_table = true`. Descending into a subquery, local
//     `WITH`, or nullable side of an outer join copies the scope and populates
//     `work_table_forbid_msg` so any illegal self-reference fails immediately
//     with SQLSTATE `42P19`.
struct CteBindingEntry {
  const ast::CteDef* def = nullptr;
  BoundCteDef* bound_cte = nullptr;
  std::shared_ptr<const CteScope> visible_scope;
  uint32_t defined_subquery_depth = 0;
  bool is_work_table = false;
  std::string work_table_forbid_msg;
};

struct CteScope {
  std::unordered_map<std::string, CteBindingEntry> entries;
};

// Returns a copy of `scope` where every active `is_work_table` entry is marked
// forbidden with `reason` (e.g. when entering a subquery, derived table, local
// `WITH`, or nullable side of an outer join inside a recursive CTE term).
[[nodiscard]] CteScope ForbidWorkTablesInScope(const CteScope& scope,
                                               std::string_view reason);

struct BindContext;

// Counts the expression-subquery nesting depth (`parent_ctx` chain length).
[[nodiscard]] uint32_t SubqueryNestingDepth(
    const BindContext* parent_ctx) noexcept;

// Active binding scope holding 0, 1, or N joined relation bindings plus
// aggregation rules for the current SQL clause:
//   - `allow_aggregates`: true only in `SELECT` target list, `HAVING`, and
//     `ORDER BY`; false in `JOIN ON`, `WHERE`, `GROUP BY`, `LIMIT`, `OFFSET`,
//     and DML clauses (`42803` on violation).
//   - `inside_aggregate`: prevents nested aggregates like `SUM(COUNT(*))`
//     (`42803`).
//   - `collected_aggs`: optional sink deduplicating every `BoundAggExpr` seen
//     across `SELECT`, `HAVING`, and `ORDER BY` into `BoundSelect::aggregates`.
//   - `parent`: optional enclosing `BindContext` for correlated subqueries.
//   - `cte_scope` / `catalog`: lexical CTE and catalog context inherited by
//     expression subqueries (`EXISTS`, `IN`, scalar).
// Flattened non-owning view of a resolved named `WINDOW` definition from
// `SelectStmt::window_clause`. All pointers borrow directly from the parsed
// `ast::SelectStmt` (which outlives `BindSelectNode`), avoiding AST cloning.
struct ResolvedWindowSpec {
  const std::vector<std::unique_ptr<ast::Expr>>* partition_by = nullptr;
  const std::vector<ast::OrderByItem>* order_by = nullptr;
  const ast::WindowFrame* frame = nullptr;
};

struct ViewExpandState;

struct BindContext {
  std::vector<TableBinding> tables;
  std::vector<OutputColumnBinding> columns;
  bool allow_aggregates = false;
  bool inside_aggregate = false;
  bool allow_windows = false;
  bool inside_window = false;
  bool binding_window_agg = false;
  bool allow_gapfill = false;
  bool allow_gapfill_funcs = false;
  bool inside_gapfill = false;
  std::vector<std::unique_ptr<BoundAggExpr>>* collected_aggs = nullptr;
  std::vector<std::unique_ptr<BoundWindowExpr>>* collected_windows = nullptr;
  std::optional<BoundGapfillSpec>* collected_gapfill = nullptr;
  const std::unordered_map<std::string, ResolvedWindowSpec>* named_windows =
      nullptr;
  ParamBindState* params = nullptr;
  const BindContext* parent = nullptr;
  const CteScope* cte_scope = nullptr;
  CatalogView catalog;
  // Non-owning pointer to the enclosing bind pass's `ViewExpandState`
  // (for recursive view depth/cycle tracking and `CREATE VIEW` dependency
  // collection), threaded explicitly instead of via `thread_local`.
  ViewExpandState* view_expand_state = nullptr;
};

// Tracks inline `VIEW` expansion depth, active cycle-detection set, and
// (during `CREATE [OR REPLACE] VIEW`) direct depth-0 dependencies so
// `BindCreateView` extracts exact `dep_table_ids`, `dep_view_ids`, and
// `dep_table_cols` without duplicating transitive nested-view base columns.
struct ViewExpandState {
  static constexpr int kMaxDepth = 32;

  int depth = 0;
  std::unordered_set<uint32_t> active_view_ids;

  bool collect_deps = false;
  std::unordered_map<uint64_t, std::shared_ptr<const TableCatalogEntry>>
      direct_base_tables;
  std::vector<uint32_t> direct_dep_table_ids;
  std::vector<uint32_t> direct_dep_view_ids;
  std::vector<uint32_t> direct_dep_matview_ids;
  std::vector<uint32_t> dep_type_ids;
  std::unordered_set<uint64_t> nested_view_table_indices;
  // Direct base-table `(table_id, col_id)` references collected from `WITH`
  // CTE definitions during `BuildLocalCteScope` (ensuring unreferenced CTEs
  // inside a `CREATE VIEW` query still record exact column dependencies).
  std::vector<std::pair<uint32_t, uint32_t>> cte_dep_table_cols;

  // Permits internal engine SQL (e.g., `ContinuousAggManager` chunked refresh
  // and `realtime = on/off` expansion) to access hidden `pg_rocksql_internal`
  // backing tables; always `false` for user SQL statements (`42501` guard).
  bool allow_internal_backing_access = false;
};

// -----------------------------------------------------------------------------
// Relation Scope & Catalog Helpers (`src/binder/binder.cpp`)
// -----------------------------------------------------------------------------

// Returns the count of user-visible columns in `table` (excluding hidden
// `_rowid` when `table.has_hidden_rowid` is true).
[[nodiscard]] uint32_t UserColumnCount(const TableCatalogEntry& table) noexcept;

// Normalizes an empty AST schema qualifier to `Catalog::kDefaultSchema`.
[[nodiscard]] std::string NormalizeSchemaName(std::string_view schema);

// Returns the effective unqualified name of `binding` (`alias` if non-empty,
// otherwise `table_name`).
[[nodiscard]] std::string_view EffectiveBindingName(
    const TableBinding& binding) noexcept;

// Builds the user-visible `BoundRelationColumn` vector for a persistent table.
[[nodiscard]] std::vector<BoundRelationColumn> MakeBaseTableColumns(
    const TableCatalogEntry& table);

// Rejects DML and DDL mutations targeting `pg_catalog.*` (or unqualified
// virtual system tables not shadowed by a user table in `public`).
[[nodiscard]] Status RejectVirtualCatalogWrite(const CatalogView& catalog,
                                               std::string_view schema,
                                               std::string_view table_name,
                                               std::string_view action);

// Registers a `TableBinding` into `ctx->tables`, rejecting duplicate effective
// table names/aliases with SQLSTATE `42712`.
[[nodiscard]] Status AddTableBinding(BindContext* ctx, TableBinding binding);

// Registers a relation binding into `ctx->tables` and appends its columns to
// `ctx->columns` for unqualified lookup and `SELECT *` expansion.
[[nodiscard]] Status AddRelationBinding(BindContext* ctx, TableBinding binding);

// Resolves a `[schema_qual.]table_qual` qualifier against `ctx.tables`
// following PostgreSQL alias shadowing rules (`42P01` if missing, `42712` if
// ambiguous).
[[nodiscard]] Result<const TableBinding*> ResolveTableBinding(
    std::string_view schema_qual, std::string_view table_qual,
    const BindContext& ctx);

// -----------------------------------------------------------------------------
// Expression Binding & Type Coercion Entry Points (`src/binder/bind_expr.cpp`)
// -----------------------------------------------------------------------------

// True when `ast_expr` is a non-null SQL text literal (`'...'`), which acts
// like PostgreSQL `unknown` in implicit comparison and assignment coercion.
[[nodiscard]] bool IsStringLiteral(const ast::Expr& ast_expr) noexcept;

// Checks whether an explicit `CAST(src AS dst)` / `src::dst` conversion is
// implemented by `Value::CastTo`.
[[nodiscard]] bool IsExplicitCastSupported(const LogicalType& src,
                                           const LogicalType& dst) noexcept;

// Re-exported from `common/types/type.hpp` so binder callers keep unqualified
// `binder_detail::IsAssignmentCoercible(...)` access.
using rocksql::IsAssignmentCoercible;

// Builds a bound `__struct_field(base, field_idx)` scalar function call for
// extracting field `field_idx` of type `field_type` from a `STRUCT` expression.
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> MakeStructFieldExpr(
    std::unique_ptr<BoundExpr> base, uint32_t field_idx,
    LogicalType field_type);

// Shared `*`, `table.*`, `col.*`, `t.col.*`, and `(expr).*` target expansion
// used by BOTH `BindSelectTargets` and `BindReturningClause`. Returns `true`
// if `target` was a star/struct-star expansion (appending expanded items to
// `*out_items`), or `false` if `target` is a normal expression.
[[nodiscard]] Result<bool> TryExpandStarTarget(
    const ast::TargetEntry& target, const BindContext& ctx,
    bool allow_no_tables, std::vector<BoundSelectItem>* out_items,
    std::vector<bool>* out_explicit_aliases = nullptr);

// Wraps `expr` in a `BoundCastExpr` if its `return_type` differs from
// `target_type` (and `target_type` is not `SQL_NULL`).
[[nodiscard]] std::unique_ptr<BoundExpr> EnsureCast(
    std::unique_ptr<BoundExpr> expr, const LogicalType& target_type);

// Propagates a contextual or peer `target` type down into an unresolved
// (`SQL_NULL`) or unhinted `BoundParamExpr` (or numeric unary wrapping one).
void PropagateParamType(BoundExpr* expr, const LogicalType& target,
                        ParamBindState* params, bool allow_widen);

// Resolves a qualified (`t.col` / `s.t.col`) or unqualified (`col`) column
// reference across `ctx` and enclosing `ctx.parent` scopes.
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> ResolveColumnRef(
    const ast::ColumnRefExpr& col_ref, const BindContext& ctx);

// Binds a comparison pair (`=`, `<>`, `<`, `<=`, `>`, `>=`, `IS [NOT] DISTINCT
// FROM`, simple `CASE x WHEN v`, `JOIN ... USING`, or `NULLIF(a, b)`).
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindComparisonPair(
    BinaryOp bound_op, std::string_view op_symbol,
    std::unique_ptr<BoundExpr> lhs, std::unique_ptr<BoundExpr> rhs,
    const ast::Expr* ast_lhs, const ast::Expr* ast_rhs, ParamBindState* params);

// Binds a positional parameter `$n` against `ctx.params`, optionally inferring
// its type from `expected_type`.
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindParamExpr(
    const ast::ParamExpr& param, const BindContext& ctx,
    const LogicalType& expected_type);

// -----------------------------------------------------------------------------
// Operator Expression Binders (`src/binder/bind_expr_ops.cpp`)
// -----------------------------------------------------------------------------

// Binds unary `+` / `-` expressions over numeric and interval operands.
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindUnaryOpExpr(
    const ast::UnaryOpExpr& unary, const BindContext& ctx,
    const LogicalType& expected_type);

// Binds binary arithmetic, string, JSONB, temporal, comparison, and row-value
// operator expressions with PostgreSQL coercion rules.
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindBinaryOpExpr(
    const ast::BinaryOpExpr& bin, const BindContext& ctx);

// Binds boolean connectives (`AND`, `OR`, `NOT`).
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindBoolOpExpr(
    const ast::BoolOpExpr& bool_expr, const BindContext& ctx);

// Resolves the unified result `LogicalType` across sibling branches (`CASE`
// arms, `COALESCE` args, or `VALUES` column cells) and inserts casts.
[[nodiscard]] Result<LogicalType> ResolveCommonBranchType(
    std::vector<std::unique_ptr<BoundExpr>>* bound_exprs,
    const std::vector<const ast::Expr*>& ast_exprs,
    std::string_view construct_name, ParamBindState* params,
    const LogicalType& fallback_expected);

// Applies PostgreSQL assignment coercion when storing `expr` into `target_type`.
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> CoerceForAssignment(
    std::unique_ptr<BoundExpr> expr, const ast::Expr& ast_expr,
    const LogicalType& target_type);

// Binds an optional boolean predicate (`WHERE`, `JOIN ON`, or `HAVING`) in
// `ctx`, enforcing `BOOLEAN` or untyped `SQL_NULL` (cast to `BOOLEAN`).
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindBooleanPredicate(
    const ast::Expr* pred_ast, const BindContext& ctx,
    std::string_view clause_name);

// Recursively binds an unbound AST expression in `ctx` using optional
// `expected_type` for immediate contextual `$n` parameter type inference.
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindExpr(
    const ast::Expr& expr, const BindContext& ctx,
    const LogicalType& expected_type = LogicalType{TypeId::SQL_NULL});

// -----------------------------------------------------------------------------
// Function & Aggregate Binding Entry Point (`src/binder/bind_functions.cpp`)
// -----------------------------------------------------------------------------

// Binds a scalar built-in, aggregate, internal array operator, or `pg_catalog`
// metadata function call via the declarative function-binding registry.
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindFuncCall(
    const ast::FuncCallExpr& fc, const BindContext& ctx,
    const LogicalType& expected_type);

// -----------------------------------------------------------------------------
// Relational SELECT & Table-Expr Entry Points (`src/binder/bind_select.cpp`)
// -----------------------------------------------------------------------------

// Recursively binds a `FROM`-clause `ast::TableExpr` tree into `BoundTableRef`
// and populates `out_ctx` with contiguous column offsets.
//   - `lateral_ctx`: preceding sibling `FROM` relations visible to `LATERAL`
//     derived tables and (implicitly `LATERAL`) table functions.
//   - `forbidden_lateral_ctx`: preceding `LEFT` sibling relations across a
//     `RIGHT` / `FULL` join boundary that MUST fail with `42P01` if referenced.
[[nodiscard]] Result<std::unique_ptr<BoundTableRef>> BindTableExpr(
    const ast::TableExpr& node, const CatalogView& catalog,
    ParamBindState* params, const CteScope* cte_scope,
    const BindContext* parent_ctx, BindContext* out_ctx,
    const BindContext* lateral_ctx = nullptr,
    const BindContext* forbidden_lateral_ctx = nullptr,
    ViewExpandState* view_state = nullptr);

// Builds lexical CTE scope and populates `out_ctes` in topological dependency
// order (rejecting duplicates with `42712`, mutual recursion with `0A000`, and
// illegal recursive references with `42P19`).
[[nodiscard]] Status BuildLocalCteScope(
    const std::vector<ast::CteDef>& ctes, bool with_recursive,
    const CatalogView& catalog, ParamBindState* params,
    const CteScope* outer_cte_scope, const BindContext* parent_ctx,
    CteScope* out_scope, std::vector<std::unique_ptr<BoundCteDef>>* out_ctes,
    ViewExpandState* view_state = nullptr);

// Binds a `SelectStmt` (CTE, `UNION`, `VALUES`, derived subquery, expression
// subquery, or top-level query) against `catalog` and optional lexical parent.
// Optional `fallback_col_types` provides target column hints (e.g. from
// `INSERT ... SELECT` / `VALUES ... LIMIT` / `UNION`) for untyped `$n`
// parameters and `SQL_NULL` branches before defaulting to `TEXT`.
[[nodiscard]] Result<std::unique_ptr<BoundSelect>> BindSelectNode(
    const ast::SelectStmt& stmt, const CatalogView& catalog,
    ParamBindState* params, const CteScope* outer_cte_scope,
    const BindContext* parent_ctx,
    std::span<const LogicalType> fallback_col_types = {},
    ViewExpandState* view_state = nullptr);

// Top-level entry point for binding a standalone `ast::SelectStmt`.
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindSelect(
    const ast::SelectStmt& stmt, const CatalogView& catalog,
    ParamBindState* params, ViewExpandState* view_state = nullptr);

// Returns true iff `sel` transitively contains a VOLATILE function call.
[[nodiscard]] bool ContainsVolatileSelect(const BoundSelect& sel);

// Binds output-column `ORDER BY` items and `LIMIT` / `OFFSET` for `UNION`,
// standalone `VALUES`, and recursive CTE outer clauses.
[[nodiscard]] Status BindSetOrderAndLimit(const ast::SelectStmt& stmt,
                                          const BindContext& ctx,
                                          BoundSelect* bound);

// Resolves named `WINDOW` clause definitions with cycle/override validation.
[[nodiscard]] Result<std::unordered_map<std::string, ResolvedWindowSpec>>
ResolveNamedWindows(const std::vector<ast::WindowDef>& raw_windows);

// Validates and binds `FOR UPDATE` / `FOR SHARE` row-locking clauses.
[[nodiscard]] Status BindLockingClauses(
    const std::vector<ast::LockingClause>& clauses, const BoundSelect& bound,
    bool has_window_clause, std::vector<BoundRowLockTarget>* out_targets);

// Builds output column descriptors and names for a derived subquery or CTE.
[[nodiscard]] Result<
    std::pair<std::vector<BoundRelationColumn>, std::vector<std::string>>>
BuildSubqueryOutputColumns(const BoundSelect& sub,
                           const std::vector<std::string>& col_aliases,
                           std::string_view rel_label, bool is_cte);

// Binds a CTE reference in `FROM`, handling both non-recursive and recursive
// WorkTable bindings.
[[nodiscard]] Result<std::unique_ptr<BoundTableRef>> BindCteReference(
    const CteBindingEntry& entry, const std::string& raw_table_name,
    const std::string& raw_alias, const CatalogView& catalog,
    ParamBindState* params, const BindContext* parent_ctx, BindContext* out_ctx,
    ViewExpandState* view_state);

// Binds a persistent catalog table, view, or virtual `pg_catalog` table in `FROM`.
[[nodiscard]] Result<std::unique_ptr<BoundTableRef>> BindCatalogOrVirtualTable(
    const ast::TableRef& tr, const CatalogView& catalog, BindContext* out_ctx,
    std::shared_ptr<const TableCatalogEntry>* out_base_tbl,
    ViewExpandState* view_state);

// Infers PostgreSQL's default output column name for a `SELECT` or `RETURNING`
// target expression when no explicit `AS alias` is specified.
[[nodiscard]] std::string InferOutputColumnName(const ast::TargetEntry& target);

// Collects direct depth-0 `(table_id, col_id)` column dependencies (and
// optional user composite `type_id`s) from `sel` (stopping at expanded child
// views in `view_state.nested_view_table_indices`).
void CollectTypeOidsFromType(const LogicalType& t,
                             std::vector<uint32_t>* out_type_ids);
void CollectViewSelectDeps(const BoundSelect& sel,
                           const ViewExpandState& view_state,
                           std::vector<std::pair<uint32_t, uint32_t>>* out_cols,
                           std::vector<uint32_t>* out_type_ids = nullptr);

// -----------------------------------------------------------------------------
// Shared Relation/Constraint Helpers (defined in `binder.cpp`)
// -----------------------------------------------------------------------------

[[nodiscard]] std::string NormalizeSchemaName(std::string_view schema);
[[nodiscard]] std::vector<BoundRelationColumn> MakeBaseTableColumns(
    const TableCatalogEntry& table);
[[nodiscard]] Status RejectVirtualCatalogWrite(const CatalogView& catalog,
                                               std::string_view schema,
                                               std::string_view table_name,
                                               std::string_view action);
[[nodiscard]] bool ExprContainsSubquery(const BoundExpr& expr) noexcept;
[[nodiscard]] bool ExprContainsParam(const BoundExpr& expr) noexcept;
[[nodiscard]] Result<std::shared_ptr<const TableCatalogEntry>>
ResolveDmlTargetTable(const CatalogView& catalog, std::string_view schema,
                      std::string_view table_name, std::string_view action,
                      bool allow_internal_backing = false);
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindColumnDefaultExprInternal(
    const ColumnDef& col, const CatalogView& catalog);
[[nodiscard]] Result<std::vector<BoundCheckConstraint>>
BindTableCheckConstraints(const TableCatalogEntry& table, uint64_t table_index,
                          const CatalogView& catalog,
                          bool include_child_local = false);

// -----------------------------------------------------------------------------
// DDL Statement Binders (`bind_ddl.cpp`, `bind_ddl_index.cpp`, `bind_ddl_alter.cpp`)
// -----------------------------------------------------------------------------

[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindCreateTable(
    const ast::CreateTableStmt& stmt, const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>>
BindCreatePartitionChildTable(const ast::CreateTableStmt& stmt,
                              const CatalogView& catalog);
[[nodiscard]] Status BindPartitionSpecForCreateTable(
    const ast::PartitionSpecAst& spec_ast, CreateTableRequest* req);
[[nodiscard]] Status ValidateCreateTableAccessMethodAndOptions(
    std::string_view access_method, const ast::TableStorageOptions& raw_options,
    const TableCatalogEntry* parent_defaults, CreateTableRequest* req);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindDropTable(
    const ast::DropTableStmt& stmt, const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindTruncate(
    const ast::TruncateStmt& stmt, const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindCreateSequence(
    const ast::CreateSequenceStmt& stmt, const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindAlterSequence(
    const ast::AlterSequenceStmt& stmt, const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindDropSequence(
    const ast::DropSequenceStmt& stmt, const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindCreateIndex(
    const ast::CreateIndexStmt& stmt, const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindDropIndex(
    const ast::DropIndexStmt& stmt, const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindCreateSchema(
    const ast::CreateSchemaStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindDropSchema(
    const ast::DropSchemaStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindAlterSchema(
    const ast::AlterSchemaStmt& stmt);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindCreateView(
    const ast::CreateViewStmt& stmt, const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindDropView(
    const ast::DropViewStmt& stmt, const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindCreateStatistics(
    const ast::CreateStatisticsStmt& stmt, const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindDropStatistics(
    const ast::DropStatisticsStmt& stmt, const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindAlterView(
    const ast::AlterViewStmt& stmt, const CatalogView& catalog);

// Materialized View / Continuous Aggregate DDL Binders (`bind_ddl_matview.cpp`)
[[nodiscard]] Result<std::unique_ptr<BoundStatement>>
BindCreateMaterializedView(const ast::CreateMaterializedViewStmt& stmt,
                           const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>>
BindRefreshMaterializedView(const ast::RefreshMaterializedViewStmt& stmt,
                            const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>>
BindAlterMaterializedView(const ast::AlterMaterializedViewStmt& stmt,
                          const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>>
BindRenameMaterializedView(const ast::RenameMaterializedViewStmt& stmt,
                           const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>>
BindDropMaterializedView(const ast::DropMaterializedViewStmt& stmt,
                         const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindCreateType(
    const ast::CreateTypeStmt& stmt, const CatalogView& catalog);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindDropType(
    const ast::DropTypeStmt& stmt, const CatalogView& catalog);

// Builds an AST-free `BoundArgInfo` descriptor from a bound expression and its
// source AST node (used uniformly across scalar, aggregate, and TVF binding).
[[nodiscard]] BoundArgInfo BuildBoundArgInfo(const ast::Expr& ast_arg,
                                             const BoundExpr& bound,
                                             std::string_view arg_name = {});

// Applies per-argument coercion, `$n` parameter propagation, and constant
// replacement directives returned by a function's `resolve` callback.
[[nodiscard]] Status ApplyBoundArgActions(
    std::vector<std::unique_ptr<BoundExpr>>* bound_args,
    const std::vector<BoundArgAction>& actions, ParamBindState* params);

// Binds per-aggregate `ORDER BY` sort keys, enforcing orderability (`42883`)
// and PostgreSQL's `DISTINCT` + `ORDER BY` argument-inclusion rule (`42P10`).
[[nodiscard]] Result<std::vector<BoundOrderByItem>> BindAggOrderBy(
    const std::vector<ast::OrderByItem>& order_ast,
    const std::vector<std::unique_ptr<BoundExpr>>& agg_args, bool is_distinct,
    const BindContext& ctx);

// Records an aggregate into `ctx.collected_aggs` when not already present.
void RecordUniqueAggregate(const BoundAggExpr& agg,
                           std::vector<std::unique_ptr<BoundAggExpr>>* out);

// -----------------------------------------------------------------------------
// Standard SQL/JSON Expression & Table Binders (`bind_json.cpp`,
// `bind_json_table.cpp`)
// -----------------------------------------------------------------------------

[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindJsonContextExpr(
    const ast::Expr& context_ast, JsonFormatKind context_format,
    std::string_view fn_label, const BindContext& ctx);
[[nodiscard]] Result<std::vector<BoundJsonPassingArg>> BindJsonPassingArgs(
    const std::vector<ast::JsonPassingArg>& passing_ast,
    std::string_view fn_label, const BindContext& ctx);
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindJsonDefaultExpr(
    const ast::JsonBehaviorClause& clause, const LogicalType& target_type,
    const BindContext& ctx);
[[nodiscard]] Status ValidateJsonQueryEmptyBehavior(
    JsonBehaviorKind beh, const LogicalType& target_type);

// Shared `LATERAL` scoping helpers defined in `bind_from_join.cpp` and reused
// by `bind_json_table.cpp`.
void DecrementOuterDepthsInExpr(BoundExpr* expr, uint32_t min_depth);
void CollectExprOuterBindingsAtDepth(const BoundExpr* expr,
                                     uint32_t target_depth,
                                     std::set<ColumnBinding>* out_bindings);
[[nodiscard]] bool IsLateralScopeMissingError(const Status& err) noexcept;
[[nodiscard]] Status MakeForbiddenLateralJoinError();
void AppendLateralScopeBindings(const BindContext& src, BindContext* dst);

[[nodiscard]] Result<std::unique_ptr<BoundTableRef>> BindJsonTableExpr(
    const ast::JsonTableExpr& jt, const CatalogView& catalog,
    ParamBindState* params, const CteScope* cte_scope,
    const BindContext* parent_ctx, BindContext* out_ctx,
    const BindContext* lateral_ctx = nullptr,
    const BindContext* forbidden_lateral_ctx = nullptr,
    ViewExpandState* view_state = nullptr);

[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindJsonQueryExpr(
    const ast::JsonQueryExpr& expr, const BindContext& ctx,
    const LogicalType& expected_type);
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindJsonArrayAggExpr(
    const ast::JsonArrayAggExpr& expr, const BindContext& ctx,
    const LogicalType& expected_type);
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindJsonObjectAggExpr(
    const ast::JsonObjectAggExpr& expr, const BindContext& ctx,
    const LogicalType& expected_type);
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindJsonIsPredicate(
    const ast::JsonIsPredicateExpr& pred, const BindContext& ctx,
    const LogicalType& expected_type);
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindJsonObjectExpr(
    const ast::JsonObjectExpr& expr, const BindContext& ctx,
    const LogicalType& expected_type);
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindJsonArrayExpr(
    const ast::JsonArrayExpr& expr, const BindContext& ctx,
    const LogicalType& expected_type);
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindJsonParseExpr(
    const ast::JsonParseExpr& expr, const BindContext& ctx,
    const LogicalType& expected_type);
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindJsonScalarExpr(
    const ast::JsonScalarExpr& expr, const BindContext& ctx,
    const LogicalType& expected_type);
[[nodiscard]] Result<std::unique_ptr<BoundExpr>> BindJsonSerializeExpr(
    const ast::JsonSerializeExpr& expr, const BindContext& ctx,
    const LogicalType& expected_type);
[[nodiscard]] Result<LogicalType> ResolveJsonConstructorReturningType(
    const std::optional<ast::TypeRef>& ret_type,
    const LogicalType& default_type, bool allow_jsonb,
    std::string_view context_name, const BindContext& ctx);

// -----------------------------------------------------------------------------
// DML Statement Binders (`src/binder/bind_dml.cpp`)
// -----------------------------------------------------------------------------

[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindInsert(
    const ast::InsertStmt& stmt, const CatalogView& catalog,
    ParamBindState* params, ViewExpandState* view_state = nullptr);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindUpdate(
    const ast::UpdateStmt& stmt, const CatalogView& catalog,
    ParamBindState* params, ViewExpandState* view_state = nullptr);
[[nodiscard]] Result<std::unique_ptr<BoundStatement>> BindDelete(
    const ast::DeleteStmt& stmt, const CatalogView& catalog,
    ParamBindState* params, ViewExpandState* view_state = nullptr);

}  // namespace rocksql::binder_detail
