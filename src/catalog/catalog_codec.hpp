#pragma once

// =============================================================================
// catalog/catalog_codec.hpp — Private `cf_meta` JSON Serialization & Validation
// =============================================================================
//
// Internal codec helpers used by `Catalog` to persist and validate table/index
// schemas (`cf_meta["table:<table_id>"]`) and optimizer column statistics
// (`cf_meta["stats:<table_id>"]`).
//
// Invariants:
//   - All `nlohmann::json` exceptions are caught internally and converted to
//     `Status::Error(SqlState::INTERNAL_ERROR, ...)`; raw exceptions never
//     escape this module.
//   - Backward-compatible with Milestone 1/2 payloads (optional `"indexes"` and
//     optional `NUMERIC` `"precision"`/`"scale"` fields).
// =============================================================================

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "catalog/catalog.hpp"
#include "catalog/catalog_types.hpp"
#include "common/status.hpp"
#include "common/type.hpp"

namespace rocksql::catalog_detail {

// Returns the persistent catalog string token for scalar `TypeId`.
[[nodiscard]] std::string_view TypeToCatalogString(TypeId id) noexcept;

// Parses a persisted catalog type token into `LogicalType`.
[[nodiscard]] Result<LogicalType> TypeFromCatalogString(std::string_view s);

// Returns true iff `col_idx` refers to the synthesized hidden `_rowid` column.
[[nodiscard]] inline bool IsHiddenRowIdColumn(const TableCatalogEntry& table,
                                              uint32_t col_idx) noexcept {
  return table.has_hidden_rowid && col_idx < table.columns.size() &&
         table.columns[col_idx].name == Catalog::kHiddenRowIdColumnName;
}

// Serializes `entry` (including attached `indexes`) to compact JSON for
// `cf_meta["table:<table_id>"]`.
[[nodiscard]] Result<std::string> SerializeTableJson(
    const TableCatalogEntry& entry);

// Parses and validates a `TableCatalogEntry` JSON document loaded from
// `cf_meta`, verifying `table_id == expected_table_id`.
[[nodiscard]] Result<TableCatalogEntry> DeserializeTableJson(
    std::string_view raw_json, uint32_t expected_table_id);

// Validates `stats` against `table`'s column definitions and normalizes any
// SQL-NULL `Value` wrappers inside `min_val`/`max_val` to `std::nullopt`.
[[nodiscard]] Status ValidateAndNormalizeTableStats(
    const TableStats& stats, const TableCatalogEntry& table,
    TableStats* out_normalized);

// Serializes `stats` to compact JSON for `cf_meta["stats:<table_id>"]`.
[[nodiscard]] Result<std::string> SerializeTableStatsJson(
    const TableStats& stats);

// Parses and validates a `TableStats` JSON payload loaded from `cf_meta` after
// `table` (including column `LogicalType`s) has already been loaded.
[[nodiscard]] Result<TableStats> DeserializeTableStatsJson(
    std::string_view raw_json, const TableCatalogEntry& table);

// Serializes `entry` to compact JSON for `cf_meta["gc_drop:<20-digit-id>"]`,
// hex-encoding binary `cf_data` `[start, end)` key ranges cleanly.
[[nodiscard]] Result<std::string> SerializeDeferredDropJson(
    const DeferredDropEntry& entry);

// Parses and validates a `DeferredDropEntry` JSON payload loaded from
// `cf_meta`, verifying `drop_id == *expected_drop_id` when provided.
[[nodiscard]] Result<DeferredDropEntry> DeserializeDeferredDropJson(
    std::string_view raw_json,
    std::optional<uint64_t> expected_drop_id = std::nullopt);

// Serializes `entry` to compact JSON for `cf_meta["seq_def:<seq_id>"]`.
[[nodiscard]] Result<std::string> SerializeSequenceJson(
    const SequenceCatalogEntry& entry);

// Parses and validates a `SequenceCatalogEntry` JSON document loaded from
// `cf_meta`, verifying `seq_id == expected_seq_id`.
[[nodiscard]] Result<SequenceCatalogEntry> DeserializeSequenceJson(
    std::string_view raw_json, uint32_t expected_seq_id);

// Serializes persisted runtime sequence state (`last_val`, `is_called`) to
// compact JSON for `cf_meta["seq_val:<seq_id>"]`.
[[nodiscard]] Result<std::string> SerializeSequenceValueJson(int64_t last_val,
                                                             bool is_called);

// Parses a persisted runtime sequence state JSON document from
// `cf_meta["seq_val:<seq_id>"]`.
[[nodiscard]] Result<std::pair<int64_t, bool>> DeserializeSequenceValueJson(
    std::string_view raw_json);

// Serializes `entry` to compact JSON for `cf_meta["schema:<schema_id>"]`.
[[nodiscard]] Result<std::string> SerializeSchemaJson(
    const SchemaCatalogEntry& entry);

// Parses and validates a `SchemaCatalogEntry` JSON document loaded from
// `cf_meta`, verifying `schema_id == expected_schema_id`.
[[nodiscard]] Result<SchemaCatalogEntry> DeserializeSchemaJson(
    std::string_view raw_json, uint32_t expected_schema_id);

// Serializes `entry` to compact JSON for `cf_meta["view:<view_id>"]`.
[[nodiscard]] Result<std::string> SerializeViewJson(
    const ViewCatalogEntry& entry);

// Parses and validates a `ViewCatalogEntry` JSON document loaded from
// `cf_meta`, verifying `view_id == expected_view_id`.
[[nodiscard]] Result<ViewCatalogEntry> DeserializeViewJson(
    std::string_view raw_json, uint32_t expected_view_id);

// Serializes `entry` to compact JSON for `cf_meta["type:<type_id>"]`.
[[nodiscard]] Result<std::string> SerializeCompositeTypeJson(
    const CompositeTypeEntry& entry);

// Parses and validates a `CompositeTypeEntry` JSON document loaded from
// `cf_meta`, verifying `type_id == expected_type_id`.
[[nodiscard]] Result<CompositeTypeEntry> DeserializeCompositeTypeJson(
    std::string_view raw_json, uint32_t expected_type_id);

}  // namespace rocksql::catalog_detail
