#pragma once

// =============================================================================
// catalog/catalog_codec.hpp — Protobuf Binary Catalog Serialization & Validation
// =============================================================================
//
// Internal codec helpers used by `Catalog` to serialize, deserialize, and
// structurally validate persistent catalog metadata (`cf_meta`) and runtime
// catalog state (`cf_sys`: binary `TableStats`, raw-bytes `DeferredDropEntry`,
// and `SequenceValueState`).
//
// Layer Boundary Invariant:
//   All generated Protobuf headers (`catalog/proto/catalog.pb.h`) and
//   `protobuf::libprotobuf` types remain strictly `PRIVATE` inside
//   `src/catalog/catalog_codec.cpp`.
// =============================================================================

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "common/base/status.hpp"

namespace rocksql::catalog_detail {

// Returns true iff `col_idx` refers to the synthesized hidden `_rowid` column.
[[nodiscard]] inline bool IsHiddenRowIdColumn(const TableCatalogEntry& table,
                                              uint32_t col_idx) noexcept {
  return table.has_hidden_rowid && col_idx < table.columns.size() &&
         table.columns[col_idx].name == Catalog::kHiddenRowIdColumnName;
}

// Serializes `entry` (including attached `indexes`, `check_constraints`,
// `foreign_keys`, `extended_stats`, and `default_seq_refs`) to Protobuf bytes.
[[nodiscard]] Result<std::string> SerializeTableProto(
    const TableCatalogEntry& entry);

// Parses and validates a Protobuf `TableCatalogEntry`, verifying
// `table_id == expected_table_id` and all internal column/index/FK invariants.
[[nodiscard]] Result<TableCatalogEntry> DeserializeTableProto(
    std::string_view raw_bytes, uint32_t expected_table_id);

// Validates `stats` against `table`'s column definitions and normalizes any
// SQL-NULL `Value` wrappers inside `min_val`/`max_val` to `std::nullopt`.
[[nodiscard]] Status ValidateAndNormalizeTableStats(
    const TableStats& stats, const TableCatalogEntry& table,
    TableStats* out_normalized);

// Serializes `stats` to timezone-independent binary Protobuf bytes.
[[nodiscard]] Result<std::string> SerializeTableStatsProto(
    const TableStats& stats);

// Parses and validates a binary Protobuf `TableStats` payload after `table`
// (including parameterized `NUMERIC` / `ARRAY` / `STRUCT` types) is loaded.
[[nodiscard]] Result<TableStats> DeserializeTableStatsProto(
    std::string_view raw_bytes, const TableCatalogEntry& table);

// Serializes `entry` to Protobuf bytes with raw binary `[start, end)` ranges.
[[nodiscard]] Result<std::string> SerializeDeferredDropProto(
    const DeferredDropEntry& entry);

// Parses and validates a Protobuf `DeferredDropEntry`, verifying
// `drop_id == *expected_drop_id` when provided.
[[nodiscard]] Result<DeferredDropEntry> DeserializeDeferredDropProto(
    std::string_view raw_bytes,
    std::optional<uint64_t> expected_drop_id = std::nullopt);

// Serializes `entry` to Protobuf bytes.
[[nodiscard]] Result<std::string> SerializeSequenceProto(
    const SequenceCatalogEntry& entry);

// Parses and validates a Protobuf `SequenceCatalogEntry`, verifying
// `seq_id == expected_seq_id`.
[[nodiscard]] Result<SequenceCatalogEntry> DeserializeSequenceProto(
    std::string_view raw_bytes, uint32_t expected_seq_id);

// Serializes runtime sequence state (`last_val`, `is_called`) to Protobuf.
[[nodiscard]] Result<std::string> SerializeSequenceValueProto(int64_t last_val,
                                                              bool is_called);

// Parses a Protobuf runtime sequence state payload.
[[nodiscard]] Result<std::pair<int64_t, bool>> DeserializeSequenceValueProto(
    std::string_view raw_bytes);

// Serializes `entry` to Protobuf bytes.
[[nodiscard]] Result<std::string> SerializeSchemaProto(
    const SchemaCatalogEntry& entry);

// Parses and validates a Protobuf `SchemaCatalogEntry`, verifying
// `schema_id == expected_schema_id`.
[[nodiscard]] Result<SchemaCatalogEntry> DeserializeSchemaProto(
    std::string_view raw_bytes, uint32_t expected_schema_id);

// Serializes `entry` to Protobuf bytes.
[[nodiscard]] Result<std::string> SerializeViewProto(
    const ViewCatalogEntry& entry);

// Parses and validates a Protobuf `ViewCatalogEntry`, verifying
// `view_id == expected_view_id`.
[[nodiscard]] Result<ViewCatalogEntry> DeserializeViewProto(
    std::string_view raw_bytes, uint32_t expected_view_id);

// Serializes `entry` (`MaterializedViewCatalogEntry`) to Protobuf bytes.
[[nodiscard]] Result<std::string> SerializeMatviewProto(
    const MaterializedViewCatalogEntry& entry);

// Parses and validates a Protobuf `MaterializedViewCatalogEntry`, verifying
// `matview_id == expected_matview_id`.
[[nodiscard]] Result<MaterializedViewCatalogEntry> DeserializeMatviewProto(
    std::string_view raw_bytes, uint32_t expected_matview_id);

// Serializes `entry` to Protobuf bytes.
[[nodiscard]] Result<std::string> SerializeCompositeTypeProto(
    const CompositeTypeEntry& entry);

// Parses and validates a Protobuf `CompositeTypeEntry`, verifying
// `type_id == expected_type_id`.
[[nodiscard]] Result<CompositeTypeEntry> DeserializeCompositeTypeProto(
    std::string_view raw_bytes, uint32_t expected_type_id);

// Serializes an authoritative `PaxLedgerEntry` to `PaxLedgerEntryPb` bytes.
[[nodiscard]] Result<std::string> SerializePaxLedgerEntryProto(
    const PaxLedgerEntry& entry);

// Parses and structurally validates a `PaxLedgerEntryPb` payload, verifying
// `(artifact_id, segment_id)` matches `(expected_artifact_id,
// expected_segment_id)` when provided.
[[nodiscard]] Result<PaxLedgerEntry> DeserializePaxLedgerEntryProto(
    std::string_view raw_bytes,
    std::optional<uint64_t> expected_artifact_id = std::nullopt,
    std::optional<uint64_t> expected_segment_id = std::nullopt);

}  // namespace rocksql::catalog_detail
