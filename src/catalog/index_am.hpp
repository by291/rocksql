#pragma once

// =============================================================================
// catalog/index_am.hpp — Secondary Index Access Method Descriptor Registry
// =============================================================================
//
// Centralizes per-access-method metadata, capability flags, PG catalog OIDs,
// and SQL / `pg_class.reloptions` formatting callbacks for all RockSQL
// secondary index access methods (`BTREE`, `HNSW`, `BM25`, `TRIGRAM`):
//   - `IndexAmDescriptor`: static descriptor table entry indexed by
//     `IndexAccessMethod` (single source of truth for `pg_catalog.pg_am`,
//     `pg_catalog.pg_class`, `pg_get_indexdef`, and `BindCreateIndex`).
//   - `GetIndexAmDescriptor(IndexAccessMethod)`: O(1) lookup by enum value.
//   - `ParseIndexAccessMethod(std::string_view)`: case-insensitive SQL `USING`
//     clause parser (`""` defaults to `BTREE`).
//   - `AllIndexAmDescriptors()`: immutable span over all registered index AMs
//     in deterministic `pg_am` OID order (`403`, `600`, `601`, `602`).
//
// Layer Boundary Invariant:
//   Lives strictly inside `src/catalog/` (`rocksql_storage`): depends ONLY on
//   `common/base/index_enums.hpp` and standard C++20 headers (zero `text/`,
//   `vector_index/`, `text_index/`, `storage/`, or Protobuf `.pb.h` includes).
// =============================================================================

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/base/index_enums.hpp"

namespace rocksql {

struct IndexCatalogEntry;

// Canonical PostgreSQL-compatible `pg_am.oid` constants for RockSQL's
// secondary index access methods (matching `pg_catalog_virtual.hpp`).
inline constexpr int64_t kIndexAmOidBtree = 403;
inline constexpr int64_t kIndexAmOidHnsw = 600;
inline constexpr int64_t kIndexAmOidBm25 = 601;
inline constexpr int64_t kIndexAmOidTrigram = 602;

// Static metadata and formatting contract for one secondary index access
// method. Hot optimizer candidate generators and physical execution operators
// remain explicitly typed per AM so zero virtual dispatch occurs per row.
struct IndexAmDescriptor {
  IndexAccessMethod method = IndexAccessMethod::BTREE;

  // Canonical lowercase SQL name surfaced in `pg_am.amname` and
  // `CREATE INDEX ... USING <sql_name>`.
  std::string_view sql_name;

  // Human-readable name used in diagnostic messages (e.g., `"B-Tree"`,
  // `"HNSW"`, `"BM25"`, `"trigram"`).
  std::string_view display_name;

  // Deterministic `pg_am.oid` (`403`, `600`, `601`, `602`).
  int64_t pg_am_oid = 0;

  // Asynchronous sidecar subsystem owning persistent index artifacts, or
  // `std::nullopt` for inline RocksDB `cf_index` B-Tree indexes.
  std::optional<SidecarKind> sidecar_kind;

  // DDL capability matrix validated uniformly by `BindCreateIndex`.
  bool supports_unique = false;
  bool supports_ordering = false;
  bool supports_with_options = false;
  bool supports_opclass = false;
  uint32_t min_key_columns = 1;
  uint32_t max_key_columns = 1;

  // Returns the optional per-column trailing modifier rendered in
  // `pg_get_indexdef` (e.g., `"DESC"` for descending B-Tree keys or
  // `"vector_cosine_ops"` for HNSW keys; empty string if none).
  std::string (*format_key_column_suffix)(const IndexCatalogEntry& idx,
                                          size_t col_pos) = nullptr;

  // Returns the inner body of the `WITH (...)` clause rendered by
  // `pg_get_indexdef` (without surrounding `WITH (` / `)`), or empty string if
  // this AM emits no `WITH` clause.
  std::string (*format_with_clause)(const IndexCatalogEntry& idx) = nullptr;

  // Returns the `key=value` entries exposed in `pg_catalog.pg_class.reloptions`
  // (`TEXT[]`), or an empty vector when `reloptions` should be SQL `NULL`.
  std::vector<std::string> (*format_reloptions)(const IndexCatalogEntry& idx) =
      nullptr;
};

// Returns the immutable descriptor for `am`. Falls back to `BTREE` if passed
// an out-of-range enum value.
[[nodiscard]] const IndexAmDescriptor& GetIndexAmDescriptor(
    IndexAccessMethod am) noexcept;

// Parses a SQL `USING <am>` clause case-insensitively (`""` defaults to
// `IndexAccessMethod::BTREE`). Returns `std::nullopt` for unknown AM names.
[[nodiscard]] std::optional<IndexAccessMethod> ParseIndexAccessMethod(
    std::string_view raw) noexcept;

// Returns all registered secondary index access method descriptors in
// canonical `pg_am.oid` order.
[[nodiscard]] std::span<const IndexAmDescriptor>
AllIndexAmDescriptors() noexcept;

}  // namespace rocksql
