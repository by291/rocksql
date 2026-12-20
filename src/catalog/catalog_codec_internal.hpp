#pragma once

// =============================================================================
// catalog/catalog_codec_internal.hpp — Private Protobuf Codec Split Helpers
// =============================================================================
//
// Strictly private to `src/catalog/catalog_codec.cpp`,
// `src/catalog/catalog_codec_partition.cpp`, and
// `src/catalog/catalog_codec_matview.cpp` (enforced by Rule 2ac in
// `scripts/check_layer_deps.py`).
//
// Forward-declares generated Protobuf classes so NO `.pb.h` header is ever
// included from any `.hpp` file across the repository (Rule 2g).
// =============================================================================

#include <string_view>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"

namespace rocksql::catalog::pb {
class LogicalTypePb;
class StatValuePb;
class TableCatalogEntryPb;
}  // namespace rocksql::catalog::pb

namespace rocksql::catalog_detail {

// Shared LogicalType / StatValue Protobuf conversion helpers implemented in
// `catalog_codec.cpp` and consumed by `catalog_codec_partition.cpp`.
void WriteLogicalTypePbShared(const LogicalType& type,
                              catalog::pb::LogicalTypePb* out);

[[nodiscard]] Result<LogicalType> ReadLogicalTypePbShared(
    const catalog::pb::LogicalTypePb& in);

void WriteStatValuePbShared(const Value& val, catalog::pb::StatValuePb* out);

[[nodiscard]] Result<Value> ReadStatValuePbWithType(
    const catalog::pb::StatValuePb& in, const LogicalType& type,
    std::string_view field_name, bool allow_null);

// Serializes declarative partitioning, lifecycle policy, and three-mode
// columnar storage fields (TableCatalogEntryPb tags 23..31 and
// ColumnarReplicaSpecPb tags 6..8) onto `doc`.
[[nodiscard]] Status WritePartitionMetadataToPb(
    const TableCatalogEntry& entry, catalog::pb::TableCatalogEntryPb* doc);

// Deserializes and structurally validates declarative partitioning, lifecycle
// policy, and three-mode columnar storage fields from `doc` onto `entry`
// (including legacy `columnar_replica` -> `ColumnarStorageMode::REPLICA`
// normalization).
[[nodiscard]] Status ReadPartitionMetadataFromPb(
    const catalog::pb::TableCatalogEntryPb& doc, TableCatalogEntry* entry);

}  // namespace rocksql::catalog_detail
