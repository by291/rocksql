#pragma once

// =============================================================================
// server/mdl_extractor.hpp — Pre-Bind AST Metadata Lock (MDL) Target Extractor
// =============================================================================
//
// Walks parsed `ast::Statement` trees strictly BEFORE `Binder::Bind()` and
// extracts a deduplicated, mode-merged (`EXCLUSIVE > SHARE`), canonically sorted
// list of table (`RELATION`) and index-name (`OBJECT`) MDL targets.
//
// Why extract and canonically sort BEFORE binding?
//   1. `Session` acquires all required table/index MDL locks before opening
//      `Catalog` or snapshots so bound schemas and `read_ts_` always observe
//      finalized committed DDL.
//   2. Sorting targets canonically by `(kind, schema, name)` guarantees that
//      multi-table statements (`a JOIN b` vs `b JOIN a`) and `CREATE/DROP INDEX`
//      (`RELATION` before `OBJECT`) always acquire MDL in the identical lock
//      order, preventing single-statement and cross-statement order inversions.
// =============================================================================

#include <string>
#include <vector>

#include "txn/lock_manager.hpp"

namespace rocksql {

class Catalog;

namespace ast {
struct Statement;
}  // namespace ast

// One metadata lock target extracted from an unbound SQL AST.
struct MdlLockTarget {
  LockResourceKind kind = LockResourceKind::RELATION;
  std::string schema;  // Normalized: empty -> "public"
  std::string name;
  RowLockMode mode = RowLockMode::SHARE;

  bool operator==(const MdlLockTarget&) const = default;
};

// Deduplicates `(kind, schema, name)` entries in `*targets` (normalizing empty
// schemas to `"public"`), merges conflicting modes with `EXCLUSIVE > SHARE`,
// and sorts canonically by `(kind, schema, name)`.
void CanonicalizeMdlTargets(std::vector<MdlLockTarget>* targets);

// Recursively walks `stmt` and returns deduplicated, mode-merged (`EXCLUSIVE >
// SHARE`), canonically sorted `(kind, schema, name)` MDL targets.
//
// Virtual `pg_catalog` bypass rules:
//   - Explicit `pg_catalog.<name>` is always skipped.
//   - Unqualified virtual `pg_catalog` relation names (via
//     `LookupVirtualCatalogTable`) are skipped for query/DML/index-on-table/
//     `ANALYZE` references when NOT shadowed by a persistent user table in
//     `"public"` (`catalog != nullptr && catalog->GetTable("public", name).ok()`),
//     so admin queries (`pg_stat_activity`, `pg_locks`, `pg_class`) never
//     acquire user-table MDL.
//   - `information_schema` is intentionally NOT skipped because `Binder`
//     permits ordinary persistent user tables in `information_schema`.
[[nodiscard]] std::vector<MdlLockTarget> ExtractMdlTargets(
    const ast::Statement& stmt, const Catalog* catalog = nullptr);

}  // namespace rocksql
