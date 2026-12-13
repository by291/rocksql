#pragma once

// =============================================================================
// ddl/ddl_executor.hpp — Standalone Transactional DDL Execution Entry Point
// =============================================================================
//
// Executes all transactional SQL DDL statements (`CREATE/DROP TABLE`,
// `CREATE/DROP INDEX`, `CREATE/ALTER/DROP SCHEMA`, `CREATE/ALTER/DROP VIEW`,
// `CREATE/DROP TYPE`, `CREATE/ALTER/DROP SEQUENCE`, `CREATE/DROP STATISTICS`,
// `CREATE TABLE AS`, `TRUNCATE`, and `ALTER TABLE`) inside a caller-managed
// `Transaction` with MDL locks and `DdlContext::catalog_view()` active.
// =============================================================================

#include "common/base/status.hpp"
#include "ddl/ddl_context.hpp"

namespace rocksql {

namespace ast {
struct Statement;
}  // namespace ast

namespace ddl {

// Executes a single parsed DDL statement `stmt` inside `ctx.txn`.
[[nodiscard]] Result<DdlResult> ExecuteDdlStatement(const ast::Statement& stmt,
                                                    const DdlContext& ctx);

}  // namespace ddl
}  // namespace rocksql
