#pragma once

// =============================================================================
// binder/binder.hpp — SQL Semantic Analyzer & Type Coercion Pass
// =============================================================================
//
// Resolves table/alias/column references against `Catalog`, expands `*` /
// `table.*` projections (excluding hidden `_rowid`), validates operator and
// predicate types, and inserts explicit `BoundCastExpr` coercions following
// PostgreSQL rules.
// =============================================================================

#include <memory>
#include <span>
#include <vector>

#include "binder/bound_stmt.hpp"
#include "catalog/catalog.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "parser/ast.hpp"

namespace rocksql {

class Binder {
 public:
  // Binds an unbound `ast::Statement` against `catalog` (Simple Query mode).
  // Rejects any `$n` positional parameters with SQLSTATE `42P18`
  // (`INDETERMINATE_DATATYPE`) alongside all standard semantic checks:
  //   - `42P01` (`UNDEFINED_TABLE`): unknown table or FROM/UPDATE/DELETE alias
  //   - `42702` (`AMBIGUOUS_COLUMN`): ambiguous unqualified column or ORDER BY alias
  //   - `42703` (`UNDEFINED_COLUMN`): unknown column, hidden `_rowid`, or no FROM
  //   - `42712` (`DUPLICATE_ALIAS`): duplicate effective table name/alias in FROM
  //   - `42803` (`GROUPING_ERROR`): ungrouped column, nested aggregate, or
  //     aggregate in WHERE/JOIN ON/GROUP BY/LIMIT/DML
  //   - `42883` (`UNDEFINED_FUNCTION`): operator/WHERE/boolean/SET/agg type mismatch
  //   - `42601` (`SYNTAX_ERROR`): `SELECT *` without FROM, dup column in
  //     INSERT/UPDATE/CREATE INDEX, INSERT arity mismatch, bad ORDER BY ordinal
  //   - `22003` (`NUMERIC_OUT_OF_RANGE`): negative LIMIT or OFFSET
  //   - `0A000` (`FEATURE_NOT_SUPPORTED`): unsupported cast, EXPLAIN target, or
  //     non-constant LIMIT/OFFSET
  [[nodiscard]] static Result<std::unique_ptr<BoundStatement>> Bind(
      const ast::Statement& stmt, const CatalogView& catalog,
      bool allow_internal_backing = false);

  // Binds `stmt` with positional parameter type resolution (`$1..$n`).
  //   - `param_type_hints` provides 0-indexed caller hints (`SQL_NULL` means
  //     unspecified OID 0, allowing Binder to infer the type from SQL context).
  //   - Resolves every parameter slot `1..N` (`N = max(hints.size(), max_ref)`)
  //     via contextual inference and `CommonSuperType` unification, rejecting
  //     unresolved parameters or index gaps with `42P18`
  //     (`INDETERMINATE_DATATYPE`) and type conflicts with `42883`.
  //   - Populates `*out_param_types` (when non-null) with the final resolved
  //     `LogicalType` per parameter slot.
  [[nodiscard]] static Result<std::unique_ptr<BoundStatement>> BindWithParams(
      const ast::Statement& stmt, const CatalogView& catalog,
      const std::vector<LogicalType>& param_type_hints,
      std::vector<LogicalType>* out_param_types,
      bool allow_internal_backing = false);

  // Resolves an unbound `ast::TypeRef` (built-in scalar/array or user-defined
  // composite type via `Catalog::ResolveCompositeType`), enforcing
  // `LogicalType::kMaxNestingDepth`.
  [[nodiscard]] static Result<LogicalType> ResolveTypeRef(
      const ast::TypeRef& ref, const CatalogView& catalog);

  // Strictly validates parsed PostgreSQL table storage options (`WITH (...)`,
  // `SET (...)`, or `RESET (...)`), enforcing supported keys
  // (`columnar_replica`, `columnar_compression`, `columnar_row_group_rows`),
  // value types, bounds `[1024, 1048576]`, and duplicate-key rejection with
  // `SqlState::INVALID_PARAMETER_VALUE` (`22023`).
  [[nodiscard]] static Result<BoundTableStorageOptions> BindTableStorageOptions(
      const ast::TableStorageOptions& options, bool is_reset);

  // Parses and validates a `columnar_order_by = '<col> [ASC|DESC], ...'`
  // specification against `columns`, enforcing identifier quoting, duplicate
  // rejection (`22023`), `<= 32` column cap (`22023`), orderable scalar type
  // checks (`22023`), and column existence (`42703`). Returns parallel
  // `(order_by_col_ids, order_by_desc)` vectors.
  [[nodiscard]] static Result<
      std::pair<std::vector<uint32_t>, std::vector<bool>>>
  ResolveColumnarOrderBySpec(std::string_view raw_spec,
                             std::span<const ColumnDef> columns);

  // Validates an unbound `ast::ForeignKeySpec` against an existing child table
  // `child_table` (used by `ALTER TABLE ADD FOREIGN KEY`) and returns a ready-
  // to-persist `ForeignKeyConstraintDef` with resolved `col_ids`,
  // `ref_table_id`, `ref_col_ids`, and collision-free constraint name.
  [[nodiscard]] static Result<ForeignKeyConstraintDef>
  ValidateAndBuildAlterForeignKey(const TableCatalogEntry& child_table,
                                  const ast::ForeignKeySpec& spec,
                                  const CatalogView& catalog);

  // Binds a column `DEFAULT <expr>` for `ALTER TABLE ADD COLUMN` / `SET
  // DEFAULT` / `ALTER COLUMN TYPE`, rejecting column refs, aggregates,
  // subqueries, and parameters, and coercing to `target_type`.
  [[nodiscard]] static Result<std::unique_ptr<BoundExpr>> BindColumnDefaultExpr(
      const ast::Expr& expr, const LogicalType& target_type,
      const CatalogView& catalog);

  // Binds the effective default expression for a catalog `ColumnDef` (handling
  // both `GENERATED ALWAYS / BY DEFAULT AS IDENTITY` sequences and persisted
  // `default_expr_sql`, or typed SQL `NULL` when neither is defined). Shared
  // by `INSERT` and `COPY FROM`.
  [[nodiscard]] static Result<std::unique_ptr<BoundExpr>>
  BindTableColumnDefault(const ColumnDef& col, const CatalogView& catalog);

  // Extracts static sequence references (`nextval('s')`, `currval('s')`,
  // `setval('s', ...)`, including `'s'::regclass`) from a column `DEFAULT`
  // expression AST and resolves each against `catalog` when present. Stored
  // directly on `ColumnDef::default_seq_refs` so runtime DML MDL acquisition
  // never needs to re-parse SQL text.
  [[nodiscard]] static std::vector<DefaultSequenceRef>
  ExtractDefaultSequenceRefs(const ast::Expr& expr, const CatalogView& catalog);

  // Binds a `CHECK (<expr>)` against `table`'s user columns with physical
  // `slot_idx = 0..user_cols-1` already resolved for direct `ExpressionExecutor`
  // evaluation on 1-row `DataChunk`s.
  [[nodiscard]] static Result<std::unique_ptr<BoundExpr>> BindTableCheckExpr(
      const TableCatalogEntry& table, const ast::Expr& expr,
      const CatalogView& catalog);

  // Binds a `GENERATED ALWAYS AS (<expr>) STORED` column expression against
  // `table`'s user columns, coerces to `target_type`, and validates strict
  // `IMMUTABLE` + non-chaining rules (`42P17` / `0A000`). When `table_index ==
  // ColumnBinding::kInvalidTableIndex`, resolves physical `col_idx =
  // binding.column_index` for direct 1-row evaluation (`COPY`, `FK`, `ALTER`).
  [[nodiscard]] static Result<std::unique_ptr<BoundExpr>>
  BindTableGeneratedExpr(const TableCatalogEntry& table, uint64_t table_index,
                         const LogicalType& target_type, const ast::Expr& expr,
                         const CatalogView& catalog,
                         std::vector<uint32_t>* out_ref_col_ids = nullptr);

  // Binds all `GENERATED ALWAYS AS (...) STORED` columns persisted on `table`.
  // When `table_index == ColumnBinding::kInvalidTableIndex`, resolves physical
  // `col_idx = binding.column_index` directly.
  [[nodiscard]] static Result<std::vector<BoundGeneratedCol>>
  BindTableGeneratedCols(const TableCatalogEntry& table, uint64_t table_index,
                         const CatalogView& catalog);

  // Binds an index key expression or partial-index predicate AST against
  // `table`, validating immutability (`ValidateImmutableTableExpr`). When
  // `require_boolean` is true, enforces boolean predicate typing; when
  // `table_index == ColumnBinding::kInvalidTableIndex`, resolves physical
  // `col_idx = binding.column_index` directly.
  [[nodiscard]] static Result<std::unique_ptr<BoundExpr>> BindTableIndexExpr(
      const TableCatalogEntry& table, uint64_t table_index,
      const ast::Expr& expr, const CatalogView& catalog, bool require_boolean,
      std::vector<uint32_t>* out_ref_col_ids = nullptr);

  // Parses (via `ParsedExprCache`) and binds a persisted index key or
  // partial-index predicate SQL string against `table`.
  [[nodiscard]] static Result<std::unique_ptr<BoundExpr>> BindTableIndexExprSql(
      const TableCatalogEntry& table, uint64_t table_index,
      std::string_view expr_sql, const CatalogView& catalog,
      bool require_boolean, std::vector<uint32_t>* out_ref_col_ids = nullptr);

  // Binds a single synchronous inline index (`idx` at `index_pos`) against
  // `table`, producing a `BoundInlineIndex` ready for physical lowering.
  [[nodiscard]] static Result<BoundInlineIndex> BindSingleInlineIndex(
      const TableCatalogEntry& table, size_t index_pos,
      const IndexCatalogEntry& idx, uint64_t table_index,
      const CatalogView& catalog);

  // Binds every synchronous inline index (`idx.IsInlineIndex()`) on `table`.
  [[nodiscard]] static Result<std::vector<BoundInlineIndex>>
  BindTableInlineIndexes(const TableCatalogEntry& table, uint64_t table_index,
                         const CatalogView& catalog);

  // Binds a `COPY tbl FROM ... WHERE <expr>` row filter predicate against
  // `table`'s user columns with physical `col_idx = 0..user_cols-1` resolved.
  [[nodiscard]] static Result<std::unique_ptr<BoundExpr>> BindCopyWhereExpr(
      const TableCatalogEntry& table, const ast::Expr& expr,
      const CatalogView& catalog);

  // Binds the per-row conversion expression for `ALTER TABLE ALTER COLUMN TYPE
  // <new_type> [USING <expr>]` against `table`'s old user columns with
  // physical `slot_idx = 0..user_cols-1` resolved.
  [[nodiscard]] static Result<std::unique_ptr<BoundExpr>>
  BindAlterColumnUsingExpr(const TableCatalogEntry& table,
                           uint32_t target_col_idx, const LogicalType& new_type,
                           const ast::Expr* using_expr,
                           const CatalogView& catalog);

  // Walks the transitive referencing-FK graph reachable from `target_table`
  // under the requested root mutation kind (`DELETE` and/or `UPDATE`),
  // pre-binding all `CHECK` constraints and `SET DEFAULT` column defaults for
  // every reachable child table that may be mutated by a referential action.
  // Returns `nullptr` when no cascading child updates exist.
  [[nodiscard]] static Result<std::shared_ptr<const FkCascadeExprMap>>
  BindFkCascadeExprs(const TableCatalogEntry& target_table,
                     const CatalogView& catalog, bool root_triggers_delete,
                     bool root_triggers_update);

  // Constant-evaluates, casts, encodes (`KeyCodec::EncodeValueAsc`), and
  // validates a declarative partition bound (`FOR VALUES ...` / `DEFAULT`)
  // against `parent`'s `PartitionSpec` and (when `check_existing_overlap` is
  // true) its current `PartitionDirectory`.
  [[nodiscard]] static Result<PartitionBoundSpec> BindPartitionBound(
      const TableCatalogEntry& parent, const ast::PartitionBoundAst& ast_bound,
      const CatalogView& catalog, bool check_existing_overlap = true);

  // Validates `ALTER TABLE parent ATTACH PARTITION child FOR VALUES ...`:
  // enforces same-schema (`0A000`), strict ordinal `(name, type)` parity
  // (allowing shifted `col_id`s), exact PK/`has_hidden_rowid` parity, no child
  // `IDENTITY`, child `NOT NULL` >= parent `NOT NULL`, homogeneous storage
  // mode family, and non-overlapping partition bound.
  [[nodiscard]] static Result<PartitionBoundSpec> ValidateAttachPartition(
      const TableCatalogEntry& parent, const TableCatalogEntry& child,
      const ast::PartitionBoundAst& ast_bound, const CatalogView& catalog);

  // Validates `ALTER TABLE parent DETACH PARTITION child`.
  [[nodiscard]] static Status ValidateDetachPartition(
      const TableCatalogEntry& parent, const TableCatalogEntry& child);

  // Enforces Stage 1A partitioned-parent (`ADD/DROP PK` `0A000`, `ADD UNIQUE`
  // partition-key containment) and child-partition structural / inherited
  // constraint guards (`42809` / `2BP01`) for an `ALTER TABLE` action.
  [[nodiscard]] static Status ValidateAlterPartitionedTableAction(
      const TableCatalogEntry& table, const ast::AlterTableAction& action,
      const CatalogView& catalog);

  // Validates and applies `partition_interval`, `retention`,
  // `partition_precreate`, and `columnar_tier_after` from `opts` onto `*policy`
  // for a table with `(is_partitioned, partition_spec, columns,
  // effective_columnar_mode)`. Rejects non-parents, non-RANGE, multi-column
  // RANGE, incompatible key types, `columnar_tier_after` on non-`TIERED`
  // tables, or `retention < columnar_tier_after` with `22023`.
  [[nodiscard]] static Status ApplyPartitionPolicyOptions(
      bool is_partitioned, const std::optional<PartitionSpec>& partition_spec,
      std::span<const ColumnDef> columns,
      ColumnarStorageMode effective_columnar_mode,
      const BoundTableStorageOptions& opts, bool is_reset,
      std::optional<PartitionLifecyclePolicy>* policy);
};

}  // namespace rocksql
