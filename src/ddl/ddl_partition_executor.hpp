#pragma once

// =============================================================================
// ddl/ddl_partition_executor.hpp — Transactional Declarative Partitioning DDL
// =============================================================================
//
// Coordinates all multi-table transactional DDL for declarative partitioning
// strictly inside one `Transaction` through narrow `ddl::DdlContext` handles:
//   - `CREATE TABLE child PARTITION OF parent ...` (RYOW bound verification,
//     `DEFAULT` conflict scan, parent index cloning, `topology_epoch` bump)
//   - `ALTER TABLE parent ATTACH PARTITION child ...` (single-pass bound +
//     parent CHECK + parent FK validation, index linking/backfill, `topology_epoch`)
//   - `ALTER TABLE parent DETACH PARTITION child` (unlinking metadata,
//     `topology_epoch` bump)
//   - Cascading `CREATE INDEX ON parent` / `DROP INDEX parent_idx`
//   - Parent template reloption propagation (`ALTER TABLE parent SET/RESET (...)`)
// =============================================================================

#include <functional>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "ddl/ddl_context.hpp"
#include "parser/ast.hpp"

namespace rocksql::ddl {

// Executes `CREATE TABLE child PARTITION OF parent ...` inside `ctx.txn`.
[[nodiscard]] Result<DdlResult> ExecuteCreatePartitionChildInTxn(
    const CreateTableRequest& req, const DdlContext& ctx);

// Executes `ALTER TABLE parent ATTACH PARTITION child FOR VALUES ...` inside
// `ctx.txn`, appending any online sidecar index prebuilds to `*out_prebuilts`.
[[nodiscard]] Status ExecuteAttachPartitionInTxn(
    const TableCatalogEntry& parent, const ast::AlterTableAction& act,
    const DdlContext& ctx, std::vector<PrebuiltSidecarBackfill>* out_prebuilts);

// Executes `ALTER TABLE parent DETACH PARTITION child` inside `ctx.txn`.
[[nodiscard]] Status ExecuteDetachPartitionInTxn(
    const TableCatalogEntry& parent, const ast::AlterTableAction& act,
    const DdlContext& ctx);

// Executes cascading `CREATE [UNIQUE] INDEX ON parent` inside `ctx.txn`
// (logical template on parent with zero storage + concrete linked child
// indexes across all existing partitions).
[[nodiscard]] Result<DdlResult> ExecuteCreateIndexOnPartitionedParentInTxn(
    const CreateIndexRequest& req, const TableCatalogEntry& parent,
    const DdlContext& ctx);

// Executes cascading `DROP INDEX parent_idx` inside `ctx.txn`, dropping all
// linked child partition indexes (`parent_index_id == parent_idx.index_id`)
// before removing the logical parent index.
[[nodiscard]] Status ExecuteDropIndexOnPartitionedParentInTxn(
    const IndexCatalogEntry& parent_idx, const TableCatalogEntry& parent,
    const DdlContext& ctx);

// Executes `ALTER TABLE parent SET/RESET (...)` reloption update on a
// partitioned parent (preserving parent `replica_id = 0` and filtering out
// parent-only lifecycle policy options before child propagation) and invokes
// `apply_to_child` for every existing child partition when child-applicable
// options remain.
[[nodiscard]] Status ExecuteAlterParentRelOptionsInTxn(
    const TableCatalogEntry& parent, const ast::AlterTableAction& act,
    const DdlContext& ctx, bool pure_reloptions_stmt,
    const std::function<Status(const TableCatalogEntry&,
                               const ast::AlterTableAction&)>& apply_to_child);

}  // namespace rocksql::ddl
