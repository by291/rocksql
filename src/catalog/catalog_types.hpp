#pragma once

// =============================================================================
// catalog/catalog_types.hpp — Persistent Table & Column Catalog Data Types
// =============================================================================
//
// Defines the immutable-friendly metadata records managed by `Catalog`:
//   - `ColumnDef`: Per-column identifier, name, logical SQL type, and
//     nullability constraint.
//   - `TableCatalogEntry`: Persistent table schema (including explicit primary
//     key column indices or synthesized hidden `_rowid` INT8 column).
//   - `CreateTableRequest`: Validated DDL input passed to `Catalog::CreateTable`.
//
// Aggregate initialization (e.g., `ColumnDef{0, "id", {TypeId::INT4}, false}`)
// is intentionally preserved across all structs by avoiding user-declared
// constructors.
// =============================================================================

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/type.hpp"

namespace rocksql {

// Describes a single column in a table's ordered column list.
struct ColumnDef {
  uint32_t col_id = 0;
  std::string name;
  LogicalType type;
  bool nullable = true;

  bool operator==(const ColumnDef&) const = default;
};

// Immutable catalog snapshot for one table, shared via `std::shared_ptr<const>`
// so concurrent readers (`Binder`, `Planner`, `SeqScan`) can hold references
// safely across statements without copying column metadata.
struct TableCatalogEntry {
  uint32_t table_id = 0;
  std::string schema_name;
  std::string table_name;
  uint16_t schema_version = 1;
  std::vector<ColumnDef> columns;
  // Ordered 0-based indices into `columns` forming the table's primary key.
  // When the table has no user-declared PRIMARY KEY, `has_hidden_rowid` is true
  // and `pk_col_indices` contains the single index of the appended `_rowid`
  // (`INT8 NOT NULL`) column.
  std::vector<uint32_t> pk_col_indices;
  bool has_hidden_rowid = false;

  bool operator==(const TableCatalogEntry&) const = default;

  // Looks up the 0-based column index for `col_name` (exact case-sensitive
  // PostgreSQL-normalized identifier match), or `std::nullopt` if absent.
  [[nodiscard]] std::optional<uint32_t> FindColumnIndex(
      std::string_view col_name) const noexcept {
    for (uint32_t i = 0; i < static_cast<uint32_t>(columns.size()); ++i) {
      if (columns[i].name == col_name) {
        return i;
      }
    }
    return std::nullopt;
  }
};

// Input parameters for `Catalog::CreateTable`.
struct CreateTableRequest {
  std::string schema_name = "public";
  std::string table_name;
  std::vector<ColumnDef> columns;
  std::vector<std::string> pk_column_names;
  bool if_not_exists = false;
};

}  // namespace rocksql
