#pragma once

// =============================================================================
// catalog/pg_catalog_virtual.hpp — Virtual PostgreSQL System Catalog Registry
// =============================================================================
//
// Declares RockSQL's dynamic, non-persisted `pg_catalog.*` metadata relations,
// deterministic PostgreSQL OID mapping helpers, typmod encoding utilities, and
// catalog formatting entry points consumed by `Binder`, `Planner`, `CostModel`,
// `PhysicalVirtualScan`, and `pg_catalog` scalar functions.
//
// Architecture:
//   - Virtual `pg_catalog` tables NEVER occupy RocksDB KV keyspace or table IDs.
//   - Every virtual table is described by one self-contained `VirtualTable`
//     descriptor (`name`, direct `std::span<const VirtualColumnDef> columns`,
//     row-count estimator, and optional row materializer) registered in
//     `VirtualCatalogRegistry::Instance()`.
//   - Implementation files under `src/catalog/pg_catalog/` co-locate each
//     relation's schema, row estimator, and row synthesizer side-by-side:
//       * `registry.cpp`      — singleton registry, atomic validation & helpers
//       * `pg_live_catalog_tables.cpp` — live `pg_namespace`, `pg_type`,
//                                        `pg_class`, `pg_attribute`, `pg_index`,
//                                        `pg_attrdef`, `pg_constraint`,
//                                        `pg_views`, `pg_sequence`, `pg_depend`
//       * `rocksql_telemetry_views.cpp` — live `pg_stat_activity`, `pg_locks`,
//                                         `pg_statistic_ext`, `pg_stats_ext`,
//                                         and `rocksql_*` telemetry views
//       * `static_tables.cpp` — `pg_am`, `pg_collation`, `pg_roles`
//       * `empty_views.cpp`   — 9 schema-only PostgreSQL compatibility views
//       * `pg_formatters.cpp` — `FormatPgTypeName`, `LookupPgTypeOidByName`,
//                               `FormatPgIndexDef`, `IsPgRelationPublishable`
// =============================================================================

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"
#include "common/types/type.hpp"
#include "common/types/value.hpp"

namespace rocksql {

// -----------------------------------------------------------------------------
// PostgreSQL-Compatible OID Constants & Packing Helpers
// -----------------------------------------------------------------------------

// Fixed PostgreSQL-compatible OID constants for static catalog objects.
// Pinned against `catalog/index_am.hpp` via `static_assert` in
// `src/catalog/pg_catalog/static_tables.cpp` so this header avoids exposing
// concrete AM spec types transitively.
inline constexpr int64_t kPgCatalogNsOid = 11;
inline constexpr int64_t kPublicNsOid = 2200;
inline constexpr int64_t kDefaultOwnerOid = 10;
inline constexpr int64_t kHeapAmOid = 2;
inline constexpr int64_t kBtreeAmOid = 403;
inline constexpr int64_t kHnswAmOid = 600;
inline constexpr int64_t kBm25AmOid = 601;
inline constexpr int64_t kTrigramAmOid = 602;
inline constexpr int64_t kGraphAmOid = 603;
inline constexpr int64_t kGinAmOid = 2742;
inline constexpr int64_t kGistAmOid = 783;
inline constexpr int64_t kDefaultCollationOid = 100;
inline constexpr int64_t kPgClassRelOid = 1259;

// Maps internal RockSQL `table_id` and `index_id` sequences into widely
// separated, non-overlapping PostgreSQL user OID ranges (`>= 16384`) that avoid
// collisions even past millions of objects while fitting in 32-bit PG OIDs and
// `INT8`.
[[nodiscard]] constexpr int64_t PgTableOid(uint32_t table_id) noexcept {
  return 16384 + static_cast<int64_t>(table_id);
}

[[nodiscard]] constexpr std::optional<uint32_t> DecodePgTableOid(
    int64_t oid) noexcept {
  constexpr int64_t kTableBase = 16384;
  constexpr int64_t kTableMax = 99'999'999LL;
  if (oid <= kTableBase || oid > kTableMax) {
    return std::nullopt;
  }
  return static_cast<uint32_t>(oid - kTableBase);
}

[[nodiscard]] constexpr int64_t PgPkIndexOid(uint32_t table_id) noexcept {
  return 100'000'000LL + static_cast<int64_t>(table_id);
}

[[nodiscard]] constexpr int64_t PgViewOid(uint32_t view_id) noexcept {
  return 200'000'000LL + static_cast<int64_t>(view_id);
}

[[nodiscard]] constexpr std::optional<uint32_t> DecodePgViewOid(
    int64_t oid) noexcept {
  constexpr int64_t kViewBase = 200'000'000LL;
  constexpr int64_t kViewMax = 299'999'999LL;
  if (oid <= kViewBase || oid > kViewMax) {
    return std::nullopt;
  }
  return static_cast<uint32_t>(oid - kViewBase);
}

[[nodiscard]] constexpr int64_t PgSchemaOid(uint32_t schema_id) noexcept {
  if (schema_id == 1) {
    return kPublicNsOid;
  }
  return 300'000'000LL + static_cast<int64_t>(schema_id);
}

[[nodiscard]] constexpr int64_t PgMatviewOid(uint32_t matview_id) noexcept {
  return 400'000'000LL + static_cast<int64_t>(matview_id);
}

[[nodiscard]] constexpr std::optional<uint32_t> DecodePgMatviewOid(
    int64_t oid) noexcept {
  constexpr int64_t kMatviewBase = 400'000'000LL;
  constexpr int64_t kMatviewMax = 499'999'999LL;
  if (oid <= kMatviewBase || oid > kMatviewMax) {
    return std::nullopt;
  }
  return static_cast<uint32_t>(oid - kMatviewBase);
}

[[nodiscard]] constexpr int64_t PgSequenceOid(uint32_t seq_id) noexcept {
  return 500'000'000LL + static_cast<int64_t>(seq_id);
}

[[nodiscard]] constexpr std::optional<uint32_t> DecodePgSequenceOid(
    int64_t oid) noexcept {
  constexpr int64_t kSeqBase = 500'000'000LL;
  constexpr int64_t kSeqMax = 999'999'999LL;
  if (oid <= kSeqBase || oid > kSeqMax) {
    return std::nullopt;
  }
  return static_cast<uint32_t>(oid - kSeqBase);
}

[[nodiscard]] constexpr int64_t PgIndexOid(uint32_t index_id) noexcept {
  return 1'000'000'000LL + static_cast<int64_t>(index_id);
}

[[nodiscard]] constexpr int64_t PgStatisticExtOid(uint32_t stat_id) noexcept {
  return 1'500'000'000LL + static_cast<int64_t>(stat_id);
}

// Non-overlapping 64-bit virtual OID ranges for `pg_attrdef` and
// `pg_constraint` (`p`/`u`/`c`) using wide disjoint bit prefixes so `table_id`
// values can grow past millions without ever colliding across ranges.
[[nodiscard]] constexpr int64_t PgAttrdefOid(uint32_t table_id,
                                             uint32_t attnum) noexcept {
  return (int64_t{1} << 40) + (static_cast<int64_t>(table_id) << 16) +
         static_cast<int64_t>(attnum);
}

[[nodiscard]] constexpr int64_t PgPkConstraintOid(uint32_t table_id) noexcept {
  return (int64_t{2} << 40) + static_cast<int64_t>(table_id);
}

[[nodiscard]] constexpr int64_t PgUniqueConstraintOid(
    uint32_t index_id) noexcept {
  return (int64_t{3} << 40) + static_cast<int64_t>(index_id);
}

[[nodiscard]] constexpr int64_t PgCheckConstraintOid(
    uint32_t table_id, uint32_t check_idx) noexcept {
  return (int64_t{4} << 40) + (static_cast<int64_t>(table_id) << 16) +
         static_cast<int64_t>(check_idx) + 1LL;
}

[[nodiscard]] constexpr int64_t PgFkConstraintOid(uint32_t table_id,
                                                  uint32_t fk_id) noexcept {
  return (int64_t{5} << 40) + (static_cast<int64_t>(table_id) << 16) +
         static_cast<int64_t>(fk_id);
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

// -----------------------------------------------------------------------------
// Self-Contained Virtual Table Descriptor & Registry
// -----------------------------------------------------------------------------

struct VirtualColumnDef {
  std::string_view name;
  LogicalType type;
};

// Estimates cardinality of a virtual table scan for cost-based join ordering.
using VirtualRowEstimateFn = double (*)(const CatalogView& catalog) noexcept;

// Materializes live or static rows for a virtual relation, projecting only the
// column indices listed in `projected_col_indices`.
using VirtualMaterializeFn = std::vector<std::vector<Value>> (*)(
    const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices);

// Immutable descriptor pairing a virtual `pg_catalog` relation's canonical
// name, static column schema span, row-count estimator, and row synthesizer.
struct VirtualTable {
  std::string_view name;
  std::span<const VirtualColumnDef> columns;
  VirtualRowEstimateFn estimate_rows = nullptr;  // nullptr => 0.0 (empty view)
  VirtualMaterializeFn materialize = nullptr;    // nullptr => empty view
};

// Process-wide immutable registry of built-in virtual `pg_catalog` relations.
// Descriptors are owned via `std::unique_ptr<VirtualTable>` so every returned
// `const VirtualTable*` stays pointer-stable for the entire process lifetime.
class VirtualCatalogRegistry {
 public:
  // Constructs an empty registry (used internally by `Instance()` and by unit
  // tests verifying registration validation invariants in isolation).
  VirtualCatalogRegistry() = default;

  // Returns the process-wide singleton populated deterministically on first use.
  [[nodiscard]] static const VirtualCatalogRegistry& Instance();

  VirtualCatalogRegistry(const VirtualCatalogRegistry&) = delete;
  VirtualCatalogRegistry& operator=(const VirtualCatalogRegistry&) = delete;
  VirtualCatalogRegistry(VirtualCatalogRegistry&&) = delete;
  VirtualCatalogRegistry& operator=(VirtualCatalogRegistry&&) = delete;

  // Validates all descriptor invariants (non-empty unique table name, non-empty
  // column span, non-empty unique column names) BEFORE mutating internal state.
  // Runs unconditionally in every build mode (including `-DNDEBUG`).
  [[nodiscard]] Status TryRegisterTable(VirtualTable table);

  // Registers a built-in virtual table via `TryRegisterTable`, aborting with a
  // stderr diagnostic if any invariant fails so broken built-ins fail fast.
  void RegisterTable(VirtualTable table);

  // Looks up a virtual `pg_catalog` relation by exact lowercase name, returning
  // `nullptr` when not found.
  [[nodiscard]] const VirtualTable* Lookup(
      std::string_view name) const noexcept;

  // Returns all registered virtual tables in deterministic registration order.
  [[nodiscard]] const std::vector<std::unique_ptr<VirtualTable>>& AllTables()
      const noexcept {
    return tables_;
  }

 private:
  std::vector<std::unique_ptr<VirtualTable>> tables_;
  std::unordered_map<std::string_view, const VirtualTable*> table_by_name_;
};

// -----------------------------------------------------------------------------
// Virtual Catalog Lookup, Row Estimation & Materialization Helpers
// -----------------------------------------------------------------------------

// Convenience lookup against `VirtualCatalogRegistry::Instance()`.
[[nodiscard]] const VirtualTable* LookupVirtualCatalogTable(
    std::string_view name) noexcept;

// Estimates row count for `table` using `catalog` (returns `0.0` for `nullptr`
// or empty compatibility views whose `estimate_rows == nullptr`).
[[nodiscard]] double EstimateVirtualTableRows(
    const VirtualTable* table, const CatalogView& catalog) noexcept;

// Materializes rows for `table` using `catalog`, retaining only columns in
// `projected_col_indices` (supports 0-column pruning for `SELECT COUNT(*)`).
[[nodiscard]] std::vector<std::vector<Value>> MaterializeVirtualTableRows(
    const VirtualTable* table, const CatalogView& catalog,
    std::span<const uint32_t> projected_col_indices);

// Projects a full synthesized virtual table row down to `projected_col_indices`.
[[nodiscard]] std::vector<Value> ProjectVirtualRow(
    std::span<const Value> full_row,
    std::span<const uint32_t> projected_col_indices);

// -----------------------------------------------------------------------------
// PostgreSQL Metadata & DDL Formatting Helpers (`pg_formatters.cpp`)
// -----------------------------------------------------------------------------

// Formats PostgreSQL's `format_type(type_oid, typmod)` string representation
// (consulting `catalog` for user-defined composite OIDs when provided).
[[nodiscard]] std::string FormatPgTypeName(int64_t type_oid, int32_t typmod,
                                           const CatalogView& catalog = {});

// Maps PostgreSQL type name strings (with optional `pg_catalog.` prefix or
// `[]` array suffix) into `pg_type.oid` values for `'name'::regtype` casts.
[[nodiscard]] std::optional<int64_t> LookupPgTypeOidByName(
    std::string_view raw_name, const CatalogView& catalog = {});

// Reconstructs a PostgreSQL index DDL definition (when `colno == 0`) or single
// key column expression (when `colno > 0`) for `pg_get_indexdef(oid, col, ...)`.
[[nodiscard]] std::optional<std::string> FormatPgIndexDef(
    const CatalogView& catalog, int64_t indexrelid, int32_t colno);

// Reconstructs a PostgreSQL constraint definition (`PRIMARY KEY (...)`,
// `UNIQUE (...)`, or `CHECK (...)`) for `pg_get_constraintdef(con_oid [, ...])`.
[[nodiscard]] std::optional<std::string> FormatPgConstraintDef(
    const CatalogView& catalog, int64_t con_oid);

// Returns the persisted canonical SELECT query definition for a view OID
// (`PgViewOid(view_id)`), or `std::nullopt` if `view_oid` does not name a view.
[[nodiscard]] std::optional<std::string> FormatPgViewDef(
    const CatalogView& catalog, int64_t view_oid);

// Reconstructs the PostgreSQL partition key specification (`RANGE (col, ...)`,
// `LIST (col)`, or `HASH (col)`) for `pg_get_partkeydef(rel_oid)`.
[[nodiscard]] std::optional<std::string> FormatPgPartKeyDef(
    const CatalogView& catalog, int64_t rel_oid);

// Reconstructs the PostgreSQL partition constraint predicate string for
// `pg_get_partition_constraintdef(rel_oid)` (`std::nullopt` for non-partitions
// or a lone `DEFAULT` partition with no non-default siblings).
[[nodiscard]] std::optional<std::string> FormatPgPartitionConstraintDef(
    const CatalogView& catalog, int64_t rel_oid);

// Evaluates PostgreSQL `pg_table_is_visible(oid)` against `catalog`'s explicit
// `search_path`: returns true iff `rel_oid` names an existing table, view,
// sequence, or index whose schema appears in the effective search path without
// being shadowed by a same-named relation in an earlier search-path schema.
[[nodiscard]] bool IsPgRelationVisible(const CatalogView& catalog,
                                       int64_t rel_oid);

// Returns true when `rel_oid` corresponds to a publishable user table.
[[nodiscard]] bool IsPgRelationPublishable(const CatalogView& catalog,
                                           int64_t rel_oid);

namespace detail {
using rocksql::IsPgRelationPublishable;
}  // namespace detail

// -----------------------------------------------------------------------------
// Category Registrars (Called Explicitly by `VirtualCatalogRegistry::Instance`)
// -----------------------------------------------------------------------------

namespace pg_catalog_detail {

void RegisterLivePgCatalogTables(VirtualCatalogRegistry& registry);
void RegisterRocksqlTelemetryViews(VirtualCatalogRegistry& registry);
void RegisterStaticPgCatalogTables(VirtualCatalogRegistry& registry);
void RegisterEmptyPgCatalogViews(VirtualCatalogRegistry& registry);

}  // namespace pg_catalog_detail

}  // namespace rocksql
