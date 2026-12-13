// =============================================================================
// catalog/catalog_store_internal.hpp — Private Shared Helpers for CatalogStore
// =============================================================================
//
// Strictly private to `src/catalog/catalog_*.cpp` (enforced by
// `scripts/check_layer_deps.py`). Never included by `catalog_store.hpp`,
// upper layers, or tests.
//
// Holds cross-TU helper functions shared across `catalog_snapshot.cpp`,
// `catalog_store.cpp`, `catalog_ddl_table.cpp`, `catalog_ddl_index_seq.cpp`,
// `catalog_ddl_schema_view_type.cpp`, and `catalog_ddl_commit.cpp`.
// =============================================================================

#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "catalog/catalog_store.hpp"

namespace rocksql::catalog_detail {

// Normalizes an empty schema identifier to `CatalogStore::kDefaultSchema`.
[[nodiscard]] inline std::string_view NormalizeSchema(
    std::string_view schema) noexcept {
  return schema.empty() ? std::string_view{CatalogStore::kDefaultSchema}
                        : schema;
}

// Returns true iff `schema_name` uses a PostgreSQL-reserved `pg_` prefix.
[[nodiscard]] inline bool IsReservedSchemaName(
    std::string_view schema_name) noexcept {
  return schema_name.starts_with("pg_");
}

// Computes an exclusive RocksDB prefix upper bound, returning an internal error
// annotated with `context` if the prefix cannot be incremented.
[[nodiscard]] Result<std::string> ComputePrefixUpper(std::string_view prefix,
                                                     std::string_view context);

// Sorts and deduplicates `vec` in place.
template <typename T>
inline void DeduplicateAndSort(std::vector<T>& vec) {
  std::sort(vec.begin(), vec.end());
  vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
}

// Returns true iff `type` is a valid persisted table/composite column type.
[[nodiscard]] bool IsValidColumnStorageType(const LogicalType& type) noexcept;

// Returns true iff `t` (recursively across ARRAY/STRUCT) references `target_oid`.
[[nodiscard]] bool LogicalTypeReferencesOid(const LogicalType& t,
                                            uint32_t target_oid) noexcept;

// Applies a single decoded `cf_meta` entry directly onto `target` during
// full startup scan or snapshot reconstruction.
[[nodiscard]] Status ApplyDecodedMetaEntry(
    CatalogSnapshot* target, char kind, uint32_t obj_id, bool is_delete,
    std::string_view raw_bytes, uint64_t stamp_commit_ts = 0,
    std::string* restamped_bytes_out = nullptr);

// Decodes a single `cf_meta` write/delete into an incremental `ObjectDelta`
// (optionally stamping transient `pending_*_commit_ts_stamp` fields).
[[nodiscard]] Status DecodeMetaWriteToDelta(
    char kind, uint32_t obj_id, bool is_delete, std::string_view raw_bytes,
    CatalogSnapshot::ObjectDelta* out_delta, uint64_t stamp_commit_ts = 0,
    std::string* restamped_bytes_out = nullptr);

}  // namespace rocksql::catalog_detail
