#pragma once

// =============================================================================
// catalog/pg_catalog/pg_catalog_live_internal.hpp — Private Live Catalog Utils
// =============================================================================
//
// Declares shared cardinality-estimation and namespace-OID lookup helpers used
// strictly across the two live virtual-catalog translation units:
//   - `src/catalog/pg_catalog/pg_live_catalog_tables.cpp`
//   - `src/catalog/pg_catalog/rocksql_telemetry_views.cpp`
//
// Visibility Invariant (enforced by Rule 2ac in `scripts/check_layer_deps.py`):
//   This header MUST NEVER be included outside those two sibling TUs.
// =============================================================================

#include <cstdint>
#include <string_view>

#include "catalog/pg_catalog_virtual.hpp"

namespace rocksql::pg_catalog_detail {

// Shared cardinality estimate for live catalog-proportional relations
// (`pg_class`, `pg_attribute`, `pg_index`, `pg_attrdef`, `pg_constraint`).
[[nodiscard]] double EstimateLiveCatalogRows(
    const CatalogView& catalog) noexcept;

// Resolves a schema name to its live PostgreSQL `pg_namespace.oid` (`11` for
// `pg_catalog`, `2200` for `public`, `300'000'000 + schema_id` for user
// schemas, falling back to `kPublicNsOid` if absent).
[[nodiscard]] int64_t ResolveNamespaceOid(const CatalogView& catalog,
                                          std::string_view schema_name);

}  // namespace rocksql::pg_catalog_detail
