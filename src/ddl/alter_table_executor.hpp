#pragma once

// =============================================================================
// ddl/alter_table_executor.hpp — Transactional `ALTER TABLE` Execution Engine
// =============================================================================
//
// Implements all 14 `AlterTableActionKind` operations inside a single active
// `Transaction` + `DdlContext::catalog_view()`:
//   - O(1) metadata-only `ADD COLUMN` (NULL, constant, or STABLE default) and
//     `DROP COLUMN` (non-PK) backed by persisted `TableCatalogEntry::schema_history`
//     and `RowCodec` v2 schema-evolution decoding.
//   - Bounded, cooperatively cancellable streaming validation and rewrites
//     (`StreamValidateTableRows`, `StreamRewriteNonPkTable`, and spill-backed
//     two-stage `StreamRewritePkChangingTable`) for all remaining actions.
// =============================================================================

#include "common/base/status.hpp"
#include "ddl/ddl_context.hpp"

namespace rocksql {

namespace ast {
struct AlterTableStmt;
}  // namespace ast

namespace ddl {

// Executes `stmt` inside `ctx.txn`, running all chained actions in order
// against the transaction's RYOW catalog view.
[[nodiscard]] Result<DdlResult> ExecuteAlterTableStatement(
    const ast::AlterTableStmt& stmt, const DdlContext& ctx);

}  // namespace ddl
}  // namespace rocksql
