#pragma once

// =============================================================================
// catalog/catalog_codec_internal.hpp — Private Protobuf Codec Split Helpers
// =============================================================================
//
// Strictly private to `src/catalog/catalog_codec*.cpp` (`catalog_codec.cpp`,
// `catalog_codec_stats.cpp`, `catalog_codec_objects.cpp`,
// `catalog_codec_partition.cpp`, and `catalog_codec_matview.cpp`), enforced by
// convention-based `*_internal.hpp` privacy in `scripts/check_layer_deps.py`.
//
// Forward-declares generated Protobuf classes and keeps `ParseProtoStrict` /
// `SerializeProtoStrict` dependent templates so NO `.pb.h` or
// `<google/protobuf/...>` header is ever exposed from any `.hpp` file.
// =============================================================================

#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <string_view>

#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"

namespace rocksql::catalog::pb {
class LogicalTypePb;
class StatValuePb;
class TableCatalogEntryPb;
}  // namespace rocksql::catalog::pb

namespace rocksql::catalog_detail {

// Parses a Protobuf message strictly from `raw_bytes`, rejecting oversized,
// truncated, or malformed wire bytes without throwing exceptions.
template <typename MsgT>
[[nodiscard]] Status ParseProtoStrict(std::string_view raw_bytes,
                                      const char* kind_name, MsgT* out) {
  if (raw_bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: oversized Protobuf payload for ") + kind_name);
  }

  if (!out->ParseFromArray(raw_bytes.data(),
                           static_cast<int>(raw_bytes.size()))) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: corrupt Protobuf payload for ") + kind_name);
  }

  return Status::Ok();
}

// Serializes a Protobuf message to binary wire bytes or returns an internal
// error status on failure.
template <typename MsgT>
[[nodiscard]] Result<std::string> SerializeProtoStrict(const MsgT& msg,
                                                       const char* kind_name) {
  std::string out;
  if (!msg.SerializeToString(&out)) {
    return Status::Error(
        SqlState::INTERNAL_ERROR,
        std::string("Catalog: Protobuf serialization failed for ") + kind_name);
  }
  return out;
}

// Shared LogicalType / StatValue Protobuf conversion helpers implemented in
// `catalog_codec.cpp` and consumed by sibling `catalog_codec_*.cpp` TUs.
void WriteLogicalTypePbShared(const LogicalType& type,
                              catalog::pb::LogicalTypePb* out);

[[nodiscard]] Result<LogicalType> ReadLogicalTypePbShared(
    const catalog::pb::LogicalTypePb& in);

void WriteStatValuePbShared(const Value& val, catalog::pb::StatValuePb* out);

[[nodiscard]] Result<Value> ReadStatValuePbShared(
    const catalog::pb::StatValuePb& in, const ColumnDef& col,
    std::string_view field_name, bool allow_null);

[[nodiscard]] Result<Value> ReadStatValuePbWithType(
    const catalog::pb::StatValuePb& in, const LogicalType& type,
    std::string_view field_name, bool allow_null);

// Shared StatValue validation helpers implemented in `catalog_codec_stats.cpp`.
[[nodiscard]] Status ValidateStatNonNullValueTypeShared(
    const ColumnDef& col, std::string_view field_name, const Value& val);

[[nodiscard]] Status ValidateStatBoundaryValueShared(
    const ColumnDef& col, std::string_view field_name,
    std::optional<Value>* val);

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
