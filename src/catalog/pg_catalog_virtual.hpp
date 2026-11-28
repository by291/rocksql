#pragma once

// =============================================================================
// catalog/pg_catalog_virtual.hpp — Virtual PostgreSQL System Catalog Registry
// =============================================================================
//
// Declares RockSQL's dynamic, non-persisted `pg_catalog.*` metadata relations,
// deterministic PostgreSQL OID mapping helpers, typmod encoding utilities, and
// catalog formatting entry points consumed by `Binder`, `Planner`,
// `PhysicalVirtualScan`, and `ExpressionExecutor`.
//
// Virtual `pg_catalog` tables NEVER occupy RocksDB KV keyspace or table IDs:
//   - Table schemas and static catalog data (`pg_namespace`, `pg_type`, `pg_am`,
//     `pg_collation`, `pg_roles`, and empty compatibility views such as
//     `pg_attrdef`, `pg_constraint`, `pg_inherits`, `pg_tablespace`, etc.) are
//     registered in a single declarative `VirtualTableSpec` table inside
//     `src/catalog/pg_catalog_virtual.cpp`.
//   - Live tables (`pg_class`, `pg_attribute`, `pg_index`) are synthesized on
//     demand from `Catalog::ListTables()` and `Catalog::GetTableStats()`,
//     reflecting every `CREATE/DROP TABLE` and `CREATE/DROP INDEX` immediately.
// =============================================================================

#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_types.hpp"
#include "common/type.hpp"
#include "common/value.hpp"

namespace rocksql {

class Catalog;

// Fixed PostgreSQL-compatible OID constants for static catalog objects.
inline constexpr int64_t kPgCatalogNsOid = 11;
inline constexpr int64_t kPublicNsOid = 2200;
inline constexpr int64_t kDefaultOwnerOid = 10;
inline constexpr int64_t kHeapAmOid = 2;
inline constexpr int64_t kBtreeAmOid = 403;
inline constexpr int64_t kDefaultCollationOid = 100;

// Maps internal RockSQL `table_id` and `index_id` sequences into widely
// separated, non-overlapping PostgreSQL user OID ranges (`>= 16384`) that avoid
// collisions even past millions of objects while fitting in 32-bit PG OIDs and
// `INT8`.
[[nodiscard]] constexpr int64_t PgTableOid(uint32_t table_id) noexcept {
  return 16384 + static_cast<int64_t>(table_id);
}

[[nodiscard]] constexpr int64_t PgPkIndexOid(uint32_t table_id) noexcept {
  return 100'000'000LL + static_cast<int64_t>(table_id);
}

[[nodiscard]] constexpr int64_t PgIndexOid(uint32_t index_id) noexcept {
  return 1'000'000'000LL + static_cast<int64_t>(index_id);
}

// Encodes `NUMERIC(precision, scale)` into PostgreSQL's `pg_attribute.atttypmod`
// packing formula: `((precision << 16) | scale) + VARHDRSZ (4)`.
[[nodiscard]] constexpr int32_t EncodeNumericTypmod(uint8_t precision,
                                                    uint8_t scale) noexcept {
  return ((static_cast<int32_t>(precision) << 16) |
          static_cast<int32_t>(scale)) +
         4;
}

// Returns true when `table` has a user-declared PRIMARY KEY (excluding internal
// auto-generated `_rowid` tables whose hidden PK should not appear in
// `pg_class` / `pg_index`).
[[nodiscard]] inline bool HasExplicitPrimaryKey(
    const TableCatalogEntry& table) noexcept {
  return !table.has_hidden_rowid && !table.pk_col_indices.empty();
}

// Returns the number of user-visible columns in `table` (excluding hidden
// trailing `_rowid` when `has_hidden_rowid` is true).
[[nodiscard]] inline uint32_t VirtualUserColumnCount(
    const TableCatalogEntry& table) noexcept {
  const size_t total = table.columns.size();
  if (table.has_hidden_rowid && total > 0) {
    return static_cast<uint32_t>(total - 1);
  }
  return static_cast<uint32_t>(total);
}

// Supported virtual `pg_catalog` relations.
enum class VirtualTableKind {
  PG_CLASS,
  PG_NAMESPACE,
  PG_ATTRIBUTE,
  PG_TYPE,
  PG_INDEX,
  PG_AM,
  PG_ATTRDEF,
  PG_COLLATION,
  PG_CONSTRAINT,
  PG_INHERITS,
  PG_TABLESPACE,
  PG_STATISTIC_EXT,
  PG_PUBLICATION,
  PG_PUBLICATION_NAMESPACE,
  PG_PUBLICATION_REL,
  PG_POLICY,
  PG_REWRITE,
  PG_TRIGGER,
  PG_RULES,
  PG_ROLES,

  // Sentinel enumerator used to size compile-time catalog registries (must stay
  // last; not a valid runtime virtual table kind).
  kCount
};

struct VirtualColumnDef {
  std::string_view name;
  LogicalType type;
};

struct VirtualTableInfo {
  VirtualTableKind kind;
  std::string_view name;
  std::vector<VirtualColumnDef> columns;
};

// Looks up a virtual `pg_catalog` relation by exact table name.
[[nodiscard]] std::optional<VirtualTableKind> LookupVirtualCatalogTable(
    std::string_view name) noexcept;

// Returns the canonical relation name for `kind`.
[[nodiscard]] std::string_view VirtualTableName(VirtualTableKind kind) noexcept;

// Returns the static column schema span for `kind`.
[[nodiscard]] std::span<const VirtualColumnDef> VirtualTableSchema(
    VirtualTableKind kind) noexcept;

// Returns full static schema metadata (`kind`, `name`, `columns`) for `kind`.
[[nodiscard]] const VirtualTableInfo& GetVirtualTableInfo(
    VirtualTableKind kind);

// Materializes live rows for virtual table `kind` using `catalog`, retaining
// only the columns listed in `projected_col_indices` (which may be empty for
// 0-column pruning such as `SELECT COUNT(*) FROM pg_catalog.pg_class`).
[[nodiscard]] std::vector<std::vector<Value>> MaterializeVirtualTableRows(
    VirtualTableKind kind, const Catalog* catalog,
    std::span<const uint32_t> projected_col_indices);

// Formats PostgreSQL's `format_type(type_oid, typmod)` string representation.
[[nodiscard]] std::string FormatPgTypeName(int64_t type_oid, int32_t typmod);

// Maps PostgreSQL type name strings (with optional `pg_catalog.` prefix) into
// `pg_type.oid` values for `'name'::regtype` literal casts.
[[nodiscard]] std::optional<int64_t> LookupPgTypeOidByName(
    std::string_view raw_name);

// Reconstructs a PostgreSQL index DDL definition (when `colno == 0`) or single
// key column expression (when `colno > 0`) for `pg_get_indexdef(oid, col, ...)`.
[[nodiscard]] std::optional<std::string> FormatPgIndexDef(
    const Catalog& catalog, int64_t indexrelid, int32_t colno);

// Returns true when `rel_oid` corresponds to a publishable user table.
[[nodiscard]] bool IsPgRelationPublishable(const Catalog& catalog,
                                           int64_t rel_oid);

namespace detail {
using rocksql::IsPgRelationPublishable;
}  // namespace detail

}  // namespace rocksql
