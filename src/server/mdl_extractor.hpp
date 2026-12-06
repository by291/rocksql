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

#include "catalog/catalog.hpp"
#include "txn/lock_mode.hpp"

namespace rocksql {

namespace ast {
struct Statement;
}  // namespace ast

// Canonical MDL object domain ordered strictly as
// `SCHEMA < TABLE < INDEX < SEQUENCE` so multi-object DDL (`CREATE/DROP/ALTER
// SCHEMA`, `CREATE/DROP/ALTER TABLE`, `CREATE/DROP/ALTER VIEW`, `CREATE/DROP
// INDEX`, `CREATE/ALTER/DROP SEQUENCE`) and queries acquire locks in one
// globally consistent order without AB-BA deadlocks.
//
// Tables and views deliberately share `MdlObjectDomain::TABLE` (`RELATION`
// resource kind, `EncodeTableMdlKey`) to eliminate `CREATE TABLE s.x` vs
// `CREATE VIEW s.x` races and `TABLE <-> VIEW` AB-BA cycles.
enum class MdlObjectDomain : uint8_t {
  SCHEMA = 0,
  TABLE = 1,
  INDEX = 2,
  SEQUENCE = 3,
  TYPE = 4,
  STATISTIC = 5,
};

// One metadata lock target extracted from an unbound SQL AST.
struct MdlLockTarget {
  LockResourceKind kind = LockResourceKind::RELATION;
  std::string schema;  // Normalized: empty -> "public"
  std::string name;
  RowLockMode mode = RowLockMode::SHARE;
  MdlObjectDomain domain = MdlObjectDomain::TABLE;

  MdlLockTarget() = default;
  MdlLockTarget(LockResourceKind res_kind, std::string obj_schema,
                std::string obj_name, RowLockMode lock_mode)
      : kind(res_kind),
        schema(std::move(obj_schema)),
        name(std::move(obj_name)),
        mode(lock_mode),
        domain(res_kind == LockResourceKind::RELATION
                   ? MdlObjectDomain::TABLE
                   : MdlObjectDomain::INDEX) {}
  MdlLockTarget(LockResourceKind res_kind, std::string obj_schema,
                std::string obj_name, RowLockMode lock_mode,
                MdlObjectDomain obj_domain)
      : kind(res_kind),
        schema(std::move(obj_schema)),
        name(std::move(obj_name)),
        mode(lock_mode),
        domain(obj_domain) {}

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
    const ast::Statement& stmt, const CatalogView& catalog = {});

}  // namespace rocksql
