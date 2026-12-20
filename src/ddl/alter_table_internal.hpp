// =============================================================================
// ddl/alter_table_internal.hpp — Private Shared Helpers for ALTER TABLE Engine
// =============================================================================
//
// Strictly private to `src/ddl/alter_table_{helpers,rewrite,columns,executor}.cpp`
// (enforced by `scripts/check_layer_deps.py` Rule 2ac). Never included by
// `alter_table_executor.hpp`, upper layers, tests, or benchmarks.
//
// Declares the shared schema-guard, AST-rewriting, 1-row validation, streaming
// rewrite, and column-mutation handlers used across the ALTER TABLE subsystem.
// =============================================================================

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {

struct BoundExpr;
class Catalog;
class CatalogView;
struct ExecContext;
struct PhysicalExpr;
class Transaction;

namespace ast {
struct AlterTableAction;
struct Expr;
}  // namespace ast

namespace ddl::alter_detail {

// Aggregate execution telemetry accumulated across streaming rewrite actions
// within a single `ALTER TABLE` statement.
struct AlterTableExecStats {
  bool full_rewrite = false;
  uint64_t rows_rewritten = 0;
  bool spilled = false;
};

// Returns the number of user-visible columns (excluding trailing `_rowid`).
[[nodiscard]] size_t UserColCount(const TableCatalogEntry& tbl) noexcept;

// Builds full physical column types/indices and optional user-visible types.
void BuildTableTypes(const TableCatalogEntry& tbl,
                     std::vector<LogicalType>* full_types,
                     std::vector<uint32_t>* full_indices,
                     std::vector<LogicalType>* user_types);

// Guards against concurrent post-snapshot writes in REPEATABLE READ / SERIALIZABLE.
[[nodiscard]] Status GuardPostSnapshotWrites(const Catalog& catalog,
                                             uint32_t table_id,
                                             const Transaction& txn,
                                             std::string_view op_desc);

// Returns true iff a table, view, or sequence already uses `(schema, name)`.
[[nodiscard]] bool RelationNameExists(const CatalogView& catalog,
                                      std::string_view schema,
                                      std::string_view name);

// Collects all existing PK, UNIQUE, CHECK, and FK constraint names on `tbl`.
[[nodiscard]] std::unordered_set<std::string> CollectTableConstraintNames(
    const TableCatalogEntry& tbl);

// Generates a PostgreSQL-compatible unique constraint or index name.
[[nodiscard]] std::string PickAutoName(
    const std::unordered_set<std::string>& used_names, const std::string& base,
    bool check_relation_ns, const CatalogView& catalog,
    std::string_view schema);

// Formats `nextval('"schema"."seq_name"'::regclass)` for SERIAL columns.
[[nodiscard]] std::string FormatSerialNextvalSql(std::string_view schema,
                                                 std::string_view seq_name);

// Returns true iff `expr` references `col_name` on `table_name`.
[[nodiscard]] bool ExprReferencesColumn(const ast::Expr& expr,
                                        std::string_view table_name,
                                        std::string_view col_name);

// Rewrites column references from `old_col` to `new_col` in CHECK ASTs.
void RenameColumnInExpr(ast::Expr* expr, std::string_view table_name,
                        std::string_view old_col, std::string_view new_col);

// Rewrites qualified table references from `old_tbl` to `new_tbl` in CHECK ASTs.
void RenameTableInExpr(ast::Expr* expr, std::string_view schema_name,
                       std::string_view old_tbl, std::string_view new_tbl);

// Evaluates a single physical expression against one row slice.
[[nodiscard]] Result<Value> EvalSingleRowExpr(
    const PhysicalExpr& expr, std::span<const LogicalType> schema_types,
    std::span<const Value> row_vals, const ExecContext* exec_ctx);

// Binds and lowers all CHECK constraints on `tbl` for row validation.
[[nodiscard]] Result<std::vector<std::unique_ptr<PhysicalExpr>>>
BindAllTableChecks(const TableCatalogEntry& tbl, const CatalogView& catalog);

// Evaluates every bound CHECK constraint on `row_vals` (returning `23514` on fail).
[[nodiscard]] Status ValidateRowChecks(
    const TableCatalogEntry& tbl,
    const std::vector<std::unique_ptr<PhysicalExpr>>& checks,
    std::span<const LogicalType> user_types, std::span<const Value> row_vals,
    const ExecContext* exec_ctx);

// Verifies that `child_row` satisfies foreign key `fk` against `parent`.
[[nodiscard]] Status VerifyChildRowMatchesParentFk(
    const TableCatalogEntry& child, const ForeignKeyConstraintDef& fk,
    const TableCatalogEntry& parent, std::span<const Value> child_row,
    const Transaction& txn, const ExecContext* exec_ctx);

// Returns true iff `expr` contains a VOLATILE function call (disqualifying O(1) ADD).
[[nodiscard]] bool ContainsVolatileExpr(const BoundExpr* expr) noexcept;

// Returns true iff `expr` references at most `target_col_idx` (no outer/subquery).
[[nodiscard]] bool CheckExprReferencesOnlyColumn(
    const BoundExpr* expr, uint32_t target_col_idx) noexcept;

// Computes the next `schema_version` for a full-table rewrite, wrapping
// `RowCodec::kMaxSchemaVersion (0x7FFF) -> 1` cleanly (bit 15 is reserved for
// `RowCodec::kRowFlagHasToastMeta`).
[[nodiscard]] constexpr uint16_t NextRewriteSchemaVersion(
    uint16_t old_version) noexcept {
  return (old_version >= RowCodec::kMaxSchemaVersion)
             ? uint16_t{1}
             : static_cast<uint16_t>(old_version + 1u);
}

// Appends `cur`'s physical layout to `updated->schema_history` and bumps version.
void AppendCurrentVersionToHistory(const TableCatalogEntry& cur,
                                   TableCatalogEntry* updated);

// Marks newly introduced constraints/indexes on `new_tbl` for commit-ts stamping.
void PopulateNewConstraintFlags(const TableCatalogEntry& old_tbl,
                                TableCatalogEntry* new_tbl,
                                TableOverlayMutationFlags* flags);

// Appends hidden `_rowid` metadata when dropping a table's explicit primary key.
void AppendHiddenRowIdMetadata(TableCatalogEntry* updated);

// Audits or cascades incoming foreign keys referencing `parent`.
[[nodiscard]] Status AuditOrCascadeIncomingFks(
    const TableCatalogEntry& parent,
    const std::function<bool(const ForeignKeyConstraintDef&)>& depends_pred,
    bool cascade, std::string_view dropped_desc, Catalog* catalog,
    Transaction* txn, TableCatalogEntry* self_updated_out);

// Rejects row-rewriting `ALTER TABLE` operations (`ALTER COLUMN TYPE`,
// non-instant `ADD COLUMN`, `ADD/DROP PRIMARY KEY`) with `0A000` whenever
// `cur` is a `COLD` tiered partition, a `TIERED` parent owning any `COLD`
// child partition, or an `APPEND_ONLY` (`USING pax`) table.
[[nodiscard]] Status CheckNoAuthoritativePaxForRowRewrite(
    const TableCatalogEntry& cur, const CatalogView& cat_view,
    std::string_view action_desc);

// -----------------------------------------------------------------------------
// Bounded Streaming Validation & Rewrite Engine (`alter_table_rewrite.cpp`)
// -----------------------------------------------------------------------------

[[nodiscard]] Result<bool> HasAnyLiveRow(const TableCatalogEntry& tbl,
                                         const Transaction& txn,
                                         const ExecContext* exec_ctx = nullptr);

[[nodiscard]] Status StreamValidateTableRows(
    const TableCatalogEntry& tbl, const Transaction& txn,
    const ExecContext* exec_ctx,
    const std::function<Status(std::span<const Value>)>& validator);

[[nodiscard]] Status StreamRewriteNonPkTable(
    const TableCatalogEntry& old_tbl, TableCatalogEntry new_tbl,
    const std::function<Result<std::vector<Value>>(std::span<const Value>)>&
        transform_row,
    Catalog* catalog, Transaction* txn, const ExecContext* exec_ctx,
    AlterTableExecStats* stats = nullptr);

[[nodiscard]] Status StreamRewritePkChangingTable(
    const TableCatalogEntry& old_tbl, TableCatalogEntry new_tbl,
    const std::function<Result<std::vector<Value>>(std::span<const Value>)>&
        transform_row,
    Catalog* catalog, Transaction* txn, const ExecContext* exec_ctx,
    AlterTableExecStats* stats = nullptr);

// -----------------------------------------------------------------------------
// Column-Evolution Action Handlers (`alter_table_columns.cpp`)
// -----------------------------------------------------------------------------

// Optional overrides supplied when cascading `ALTER TABLE parent ADD COLUMN`
// onto concrete child partitions so PostgreSQL-exact parent-only `IDENTITY`
// ownership, shared `SERIAL` sequences, and `is_inherited = true` inline
// constraints are enforced without cloning move-only AST subtrees.
struct ChildAddColumnOverrides {
  bool is_inherited_child = false;
  uint32_t inherited_identity_seq_id = 0;
  std::string inherited_serial_default_sql;
  std::vector<std::string> inherited_check_names;
  std::vector<std::string> inherited_fk_names;
};

[[nodiscard]] Status HandleAddColumn(
    const TableCatalogEntry& cur, const ast::AlterTableAction& act,
    Catalog* catalog, Transaction* txn, const ExecContext* exec_ctx,
    AlterTableExecStats* stats,
    const ChildAddColumnOverrides* child_overrides = nullptr);

[[nodiscard]] Status HandleDropColumn(const TableCatalogEntry& cur,
                                      const ast::AlterTableAction& act,
                                      Catalog* catalog, Transaction* txn,
                                      const ExecContext* exec_ctx,
                                      AlterTableExecStats* stats);

[[nodiscard]] Status HandleAlterColumnType(const TableCatalogEntry& cur,
                                           const ast::AlterTableAction& act,
                                           Catalog* catalog, Transaction* txn,
                                           const ExecContext* exec_ctx,
                                           AlterTableExecStats* stats);

}  // namespace ddl::alter_detail
}  // namespace rocksql
