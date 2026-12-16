#pragma once

// =============================================================================
// ddl/index_backfill.hpp — Expression & Partial Inline Index Backfill
// =============================================================================
//
// Executes bounded-RAM streaming `cf_index` backfill for non-plain synchronous
// inline indexes (expression keys, partial `WHERE` predicates, and future `GIN`
// indexes) strictly outside `src/catalog/` so `src/catalog/` preserves its
// zero-upward-dependency firewall (Rule 2f).
//
// Atomicity:
//   1. `Catalog::AllocateIndexIdForBackfill` validates preconditions and
//      allocates `index_id` without touching `cf_meta`.
//   2. Backfill scans live table rows under `txn->BeginStatement()`, evaluates
//      the compiled inline index via `EvalBtreeIndexRecord`, validates unique
//      keys with spill-backed `SortedSpillFile` + `SpillMergeCursor`, and
//      commits the statement buffer on success (or rolls it back on `23505` /
//      cancellation without ever touching `cf_meta`).
//   3. `Catalog::CommitIndexMetadataInTxn` persists the new `IndexCatalogEntry`
//      into `cf_meta` strictly after backfill completes.
// =============================================================================

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "ddl/ddl_context.hpp"

namespace rocksql {

class Transaction;

namespace ddl {

[[nodiscard]] Result<IndexCatalogEntry> BackfillInlineIndexInTxn(
    const CreateIndexRequest& req, Transaction* txn, const DdlContext& ctx);

}  // namespace ddl
}  // namespace rocksql
